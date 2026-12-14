"""Load a paired raw generator LoRA and spatial upsampler inference export."""
from dataclasses import dataclass
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open

from digitalhuman_h3.distributed import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
    tp_all_reduce,
)


def generator_targets():
    blocks = [f'token_refiner.blocks.{i}' for i in range(2)] + [f'blocks.{i}' for i in range(50)]
    return [f'{block}.{proj}' for block in blocks for proj in ('attn.qkv_proj', 'attn.out_proj', 'mlp.fc1', 'mlp.fc2')]


def _shard_lora_pair(base, a, b):
    if isinstance(base, RowParallelLinear):
        a = a.chunk(base.tp_size, dim=1)[base.tp_rank]
    elif isinstance(base, MergedColumnParallelLinear):
        groups = b.split(base.output_sizes, dim=0)
        b = torch.cat([group.chunk(base.tp_size, dim=0)[base.tp_rank] for group in groups])
    elif isinstance(base, ColumnParallelLinear):
        b = b.chunk(base.tp_size, dim=0)[base.tp_rank]
    else:
        raise TypeError(f'Unsupported H3 projection {type(base).__name__}')
    if a.shape[1] != base.weight.shape[1] or b.shape[0] != base.weight.shape[0]:
        raise ValueError('LoRA and local H3 projection dimensions differ')
    return a, b


def merge_lora_into_linear(base, a, b, *, compute_device: torch.device | None = None):
    """Fuse a raw FP32 LoRA pair into a BF16/FP32 base linear weight in FP32."""
    a, b = _shard_lora_pair(base, a, b)
    with torch.no_grad():
        target_device = base.weight.device
        if compute_device is None and target_device.type == 'cpu' and torch.cuda.is_available():
            # Per-layer GPU FP32 merge (~200 MiB transient) cuts 50-block CPU merge from ~35s to <1s.
            compute_device = torch.device('cuda', torch.cuda.current_device())
        dev = target_device if compute_device is None else compute_device
        delta = torch.matmul(
            b.to(device=dev, dtype=torch.float32),
            a.to(device=dev, dtype=torch.float32),
        )
        if dev != target_device:
            merged = (
                base.weight.detach().to(device=dev, dtype=torch.float32) + delta
            ).to(dtype=base.weight.dtype)
            base.weight.copy_(merged.to(device=target_device))
            del merged
        else:
            merged = (base.weight.detach().to(torch.float32) + delta).to(base.weight.dtype)
            base.weight.copy_(merged)
            del merged
        del delta
    return base


class _InferenceLoRA(nn.Module):
    """Add the native per-shard low-rank update after the base projection."""

    def __init__(self, base, a, b):
        super().__init__()
        self.base = base
        self.row_parallel = isinstance(base, RowParallelLinear)
        a, b = _shard_lora_pair(base, a, b)
        self.register_buffer('lora_a', a.contiguous().to(base.weight), persistent=False)
        self.register_buffer('lora_b', b.contiguous().to(base.weight), persistent=False)

    def forward(self, inputs):
        base_output = self.base(inputs)
        if self.row_parallel and self.base.tp_size > 1:
            delta = F.linear(F.linear(inputs.to(self.lora_a.dtype), self.lora_a), self.lora_b)
            delta = tp_all_reduce(delta, context=self.base.parallel_context)
            return base_output + delta

        # Chunk along the token dimension and accumulate in-place to avoid allocating
        # two extra full-sequence (N, out_features) activation tensors on 24 GB GPUs.
        flat_in = inputs.reshape(-1, inputs.shape[-1])
        # The native linear returns contiguous storage. A reshape that copied
        # here would silently discard the in-place update.
        flat_out = base_output.view(-1, base_output.shape[-1])
        chunk_tokens = 16384
        for start in range(0, flat_in.shape[0], chunk_tokens):
            rows = slice(start, start + chunk_tokens)
            x = flat_in[rows].to(self.lora_a.dtype)
            flat_out[rows].add_(F.linear(F.linear(x, self.lora_a), self.lora_b))
        return base_output


@dataclass
class InferenceWeights:
    generator_state: dict
    upscaler_state: dict
    metadata: dict

    def apply_generator(self, transformer, *, merge: bool | None = None):
        """Attach or FP32-merge the raw adapter into the 208 projections of a native DiT."""
        already_merged = getattr(transformer, '_merged_lora_targets', frozenset())
        merged_any = False
        for name in generator_targets():
            if name in already_merged:
                continue
            parent_name, leaf = name.rsplit('.', 1)
            parent = transformer.get_submodule(parent_name)
            projection = getattr(parent, leaf)
            a = self.generator_state[name + '.lora_a']
            b = self.generator_state[name + '.lora_b']
            can_merge = (
                isinstance(projection, (ColumnParallelLinear, MergedColumnParallelLinear, RowParallelLinear))
                and getattr(projection, 'tp_size', 1) == 1
                and projection.weight.dtype != torch.int8
            )
            do_merge = can_merge if merge is None else bool(merge)
            if do_merge:
                merge_lora_into_linear(projection, a, b)
                merged_any = True
            else:
                setattr(parent, leaf, _InferenceLoRA(projection, a, b).eval())
        if merged_any and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return transformer


def load_weights(checkpoint):
    """Read the public adapter and matching upsampler on CPU."""
    path = Path(checkpoint).expanduser()
    metadata = json.loads((path / 'config.json').read_text(encoding='utf-8'))
    generator, upscaler = {}, {}
    adapter_files = metadata.get('adapter_files', [metadata.get('adapter_file', 'adapter.safetensors')])
    for name in adapter_files:
        with safe_open(path / name, framework='pt', device='cpu') as f:
            for key in f.keys():
                generator[key] = f.get_tensor(key)
    with safe_open(path / 'upsampler.safetensors', framework='pt', device='cpu') as f:
        for key in f.keys():
            upscaler[key] = f.get_tensor(key)
    expected = {name + suffix for name in generator_targets() for suffix in ('.lora_a', '.lora_b')}
    if set(generator) != expected or len(upscaler) != 326:
        raise ValueError('Expected all 416 raw generator tensors and their 326 matching upscaler tensors')
    if metadata.get('generator_weights', 'raw') != 'raw':
        raise ValueError('The selected checkpoint contains a different generator weight variant')
    if any(v.ndim != 2 or (v.shape[0] if k.endswith('.lora_a') else v.shape[1]) != 128 for k, v in generator.items()):
        raise ValueError('The released generator expects a rank-128 LoRA')
    for group in (generator, upscaler):
        if any(t.dtype != torch.float32 for t in group.values()):
            raise ValueError('The inference checkpoint must store raw float32 parameters')
    return InferenceWeights(generator, upscaler, metadata)
