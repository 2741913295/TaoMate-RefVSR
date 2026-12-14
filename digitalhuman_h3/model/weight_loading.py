# Modified for the TaoMate H3-VSR inference release.
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import importlib
import json
import os
from pathlib import Path
import threading
from typing import Any, Mapping

import torch

from digitalhuman_h3.distributed import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)

from .dit import (
    MINIMAX_H3_FP32_BUFFER_NAMES,
    MINIMAX_H3_FP32_PARAM_NAMES,
    MiniMaxH3DiT,
)


class H3NativeWeightError(RuntimeError):
    pass


@dataclass(frozen=True)
class H3NativeWeightReceipt:
    transformer_root: str
    shard_count: int
    tensor_count: int
    tp_world_size: int
    tp_rank: int
    parameter_count: int
    buffer_count: int
    streamed_w8a8_linear_count: int = 0

    def to_dict(self) -> dict[str, int | str]:
        return asdict(self)


def reorder_grouped_qkv_to_qkv(
    weight: torch.Tensor,
    *,
    num_query_groups: int,
    heads_per_group: int,
    head_dim: int,
) -> torch.Tensor:
    per_group = (heads_per_group + 2) * head_dim
    expected_out = num_query_groups * per_group
    if int(weight.shape[0]) != expected_out:
        raise H3NativeWeightError(
            "qkv checkpoint rows differ from grouped MiniMax H3 layout"
        )
    rest_shape = weight.shape[1:]
    grouped = weight.reshape(num_query_groups, per_group, *rest_shape)
    q, k, v = torch.split(
        grouped,
        [heads_per_group * head_dim, head_dim, head_dim],
        dim=1,
    )
    return torch.cat(
        (
            q.reshape(num_query_groups * heads_per_group * head_dim, *rest_shape),
            k.reshape(num_query_groups * head_dim, *rest_shape),
            v.reshape(num_query_groups * head_dim, *rest_shape),
        ),
        dim=0,
    )


def _safe_regular_root(path: Path) -> Path:
    try:
        root = path.expanduser().resolve(strict=True)
    except OSError as exc:
        raise H3NativeWeightError(f"cannot resolve H3 transformer root: {exc}") from exc
    if not root.is_dir():
        raise H3NativeWeightError("H3 transformer root must be a real directory")
    return root


def _index_weight_map(root: Path) -> Mapping[str, str] | None:
    candidates = (
        root / "diffusion_pytorch_model.safetensors.index.json",
        root / "model.safetensors.index.json",
    )
    existing = [path for path in candidates if path.is_file()]
    if len(existing) > 1:
        raise H3NativeWeightError("multiple H3 safetensors index files are present")
    if not existing:
        return None
    try:
        payload = json.loads(existing[0].read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise H3NativeWeightError(f"cannot read H3 safetensors index: {exc}") from exc
    weight_map = payload.get("weight_map") if isinstance(payload, Mapping) else None
    if not isinstance(weight_map, Mapping) or not weight_map:
        raise H3NativeWeightError("H3 safetensors index weight_map is absent")
    if any(not isinstance(key, str) or not isinstance(value, str) for key, value in weight_map.items()):
        raise H3NativeWeightError("H3 safetensors index contains non-string entries")
    return dict(weight_map)


def _resolve_shards(root: Path) -> tuple[dict[str, Path], tuple[Path, ...]]:
    weight_map = _index_weight_map(root)
    if weight_map is None:
        shards = tuple(sorted(root.glob("*.safetensors")))
        if not shards:
            raise H3NativeWeightError("H3 transformer safetensors are absent")
        safe_open = importlib.import_module("safetensors").safe_open
        resolved: dict[str, Path] = {}
        for shard in shards:
            if not shard.is_file():
                raise H3NativeWeightError("H3 safetensors shard must be a regular file")
            with safe_open(str(shard), framework="pt", device="cpu") as handle:
                for key in handle.keys():
                    if key in resolved:
                        raise H3NativeWeightError(f"duplicate H3 tensor key: {key}")
                    resolved[key] = shard
        return resolved, shards

    filenames = tuple(sorted(set(weight_map.values())))
    shards: list[Path] = []
    for filename in filenames:
        candidate = root / filename
        if candidate.parent != root or candidate.name != filename:
            raise H3NativeWeightError("H3 safetensors index escapes transformer root")
        if not candidate.is_file():
            raise H3NativeWeightError(f"H3 safetensors shard is absent: {filename}")
        shards.append(candidate)
    return {key: root / value for key, value in weight_map.items()}, tuple(shards)


def _local_tensor(
    name: str,
    value: torch.Tensor,
    *,
    owner: torch.nn.Module,
    leaf: str,
    model: MiniMaxH3DiT,
) -> torch.Tensor:
    if isinstance(owner, MergedColumnParallelLinear):
        if leaf not in {"weight", "bias"}:
            return value
        if name.endswith("attn.qkv_proj.weight"):
            value = reorder_grouped_qkv_to_qkv(
                value,
                num_query_groups=model.arch.num_attention_heads,
                heads_per_group=1,
                head_dim=model.arch.attention_head_dim,
            )
        return (
            owner.full_weight_slice(value)
            if leaf == "weight"
            else owner.full_bias_slice(value)
        )
    if isinstance(owner, ColumnParallelLinear):
        if leaf == "weight":
            return owner.full_weight_slice(value)
        if leaf == "bias":
            return owner.full_bias_slice(value)
    if isinstance(owner, RowParallelLinear) and leaf == "weight":
        return owner.full_weight_slice(value)
    return value


def load_minimax_h3_dit_weights(
    model: MiniMaxH3DiT,
    transformer_root: str | Path,
    *,
    on_shard_progress: Any | None = None,
    lora_state: Mapping[str, torch.Tensor] | None = None,
    num_workers: int | None = None,
) -> H3NativeWeightReceipt:
    """Stream official safetensors into TP-local parameters, optionally overlapping LoRA merge."""

    if not isinstance(model, MiniMaxH3DiT):
        raise TypeError("model must be MiniMaxH3DiT")
    root = _safe_regular_root(Path(transformer_root))
    key_to_shard, shards = _resolve_shards(root)
    safe_open = importlib.import_module("safetensors").safe_open
    state = model.state_dict(keep_vars=True)
    expected = set(state)
    present = set(key_to_shard)
    missing = sorted(expected - present)
    unexpected = sorted(present - expected)
    if missing or unexpected:
        raise H3NativeWeightError(
            "H3 transformer tensor inventory differs: "
            f"missing={missing[:8]}, unexpected={unexpected[:8]}"
        )
    modules = dict(model.named_modules())
    by_shard: dict[Path, list[str]] = {path: [] for path in shards}
    for name, path in key_to_shard.items():
        by_shard[path].append(name)
    streamed_w8a8_linear_count = 0
    total_shards = len(shards)
    sample_param = next(iter(state.values()), None)
    is_cpu_target = sample_param is not None and sample_param.device.type == "cpu"
    can_merge_lora = (
        lora_state is not None
        and model.parallel_context.tp_world_size == 1
    )
    use_cuda_merge = can_merge_lora and is_cpu_target and torch.cuda.is_available()
    merge_dev = (
        torch.device("cuda", torch.cuda.current_device())
        if use_cuda_merge
        else (sample_param.device if sample_param is not None else torch.device("cpu"))
    )
    gpu_merge_lock = threading.Lock()
    progress_lock = threading.Lock()
    merged_targets: set[str] = set()
    completed_shards = 0

    def _load_one_shard(shard: Path) -> None:
        nonlocal completed_shards
        with torch.no_grad():
            with safe_open(str(shard), framework="pt", device="cpu") as handle:
                for name in sorted(by_shard[shard]):
                    destination = state[name]
                    owner_name, separator, leaf = name.rpartition(".")
                    if not separator:
                        owner_name, leaf = "", name
                    owner = modules.get(owner_name)
                    if owner is None:
                        raise H3NativeWeightError(f"H3 state owner is absent: {name}")
                    value = _local_tensor(
                        name,
                        handle.get_tensor(name),
                        owner=owner,
                        leaf=leaf,
                        model=model,
                    )
                    if tuple(value.shape) != tuple(destination.shape):
                        raise H3NativeWeightError(
                            f"H3 local tensor shape differs for {name}: "
                            f"{tuple(value.shape)} != {tuple(destination.shape)}"
                        )
                    if value.dtype != destination.dtype:
                        raise H3NativeWeightError(
                            f"H3 tensor dtype differs for {name}: "
                            f"{value.dtype} != {destination.dtype}"
                        )
                    lora_a_key = f"{owner_name}.lora_a"
                    lora_b_key = f"{owner_name}.lora_b"
                    if (
                        can_merge_lora
                        and leaf == "weight"
                        and destination.dtype != torch.int8
                        and lora_state is not None
                        and lora_a_key in lora_state
                        and lora_b_key in lora_state
                    ):
                        a = lora_state[lora_a_key]
                        b = lora_state[lora_b_key]
                        if a.shape[1] != destination.shape[1] or b.shape[0] != destination.shape[0]:
                            raise H3NativeWeightError(f"LoRA dimensions differ for {owner_name}")
                        if use_cuda_merge:
                            with gpu_merge_lock:
                                delta = torch.matmul(
                                    b.to(device=merge_dev, dtype=torch.float32),
                                    a.to(device=merge_dev, dtype=torch.float32),
                                )
                                merged_gpu = (
                                    value.to(device=merge_dev, dtype=torch.float32) + delta
                                ).to(dtype=destination.dtype)
                                merged_cpu = merged_gpu.to(device="cpu")
                                del delta, merged_gpu
                            destination.copy_(merged_cpu)
                            del merged_cpu
                        else:
                            delta = torch.matmul(
                                b.to(device=destination.device, dtype=torch.float32),
                                a.to(device=destination.device, dtype=torch.float32),
                            )
                            merged = (
                                value.to(device=destination.device, dtype=torch.float32) + delta
                            ).to(dtype=destination.dtype)
                            destination.copy_(merged)
                            del delta, merged
                        with progress_lock:
                            merged_targets.add(owner_name)
                    else:
                        # Let copy_ perform the CPU-to-CUDA transfer directly.  An
                        # explicit value.to(cuda) creates a second full-size CUDA
                        # tensor while the destination parameter is already live.
                        destination.copy_(value)
                    del value
        if on_shard_progress is not None:
            with progress_lock:
                completed_shards += 1
                idx_now = completed_shards
            on_shard_progress(idx_now, total_shards, shard.name)

    # Windows PyTorch 2.9 torch_cpu.dll can intermittently segfault (0xc0000005)
    # when multiple threads concurrently call split/cat/copy_ during CPU shard load.
    workers = (
        int(num_workers)
        if num_workers is not None
        else (
            1
            if os.name == "nt"
            else (min(4, total_shards) if (is_cpu_target and total_shards > 1) else 1)
        )
    )
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_load_one_shard, shard) for shard in shards]
            for future in futures:
                future.result()
    else:
        for shard in shards:
            _load_one_shard(shard)

    if use_cuda_merge:
        torch.cuda.empty_cache()
    if merged_targets:
        model._merged_lora_targets = frozenset(merged_targets)
    pending_w8a8 = [
        name
        for name, module in model.named_modules()
        if getattr(module, "_cutlass_w8a8_stream_load_pending", None) is True
    ]
    if pending_w8a8:
        raise H3NativeWeightError(
            "H3 streamed CUTLASS W8A8 weights were not loaded: "
            f"{pending_w8a8[:8]}"
        )
    for name in MINIMAX_H3_FP32_PARAM_NAMES:
        if model.get_parameter(name).dtype != torch.float32:
            raise H3NativeWeightError(f"H3 parameter must stay fp32: {name}")
    for name in MINIMAX_H3_FP32_BUFFER_NAMES:
        if model.get_buffer(name).dtype != torch.float32:
            raise H3NativeWeightError(f"H3 buffer must stay fp32: {name}")
    return H3NativeWeightReceipt(
        transformer_root=str(root),
        shard_count=len(shards),
        tensor_count=len(state),
        tp_world_size=model.parallel_context.tp_world_size,
        tp_rank=model.parallel_context.tp_rank,
        parameter_count=sum(1 for _ in model.parameters()),
        buffer_count=sum(1 for _ in model.buffers()),
        streamed_w8a8_linear_count=streamed_w8a8_linear_count,
    )


__all__ = [
    "H3NativeWeightError",
    "H3NativeWeightReceipt",
    "load_minimax_h3_dit_weights",
    "reorder_grouped_qkv_to_qkv",
]
