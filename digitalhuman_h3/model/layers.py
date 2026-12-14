# SPDX-License-Identifier: Apache-2.0
# Modified for the TaoMate H3-VSR inference release.
"""Native PyTorch MiniMax H3 DiT layers."""

from __future__ import annotations

import math
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from digitalhuman_h3.distributed import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ParallelContext,
    RowParallelLinear,
    current_parallel_context,
    heads_to_sequence,
    merged_qkv_sequence_to_heads,
    packed_qkv_sequence_to_heads,
    tp_all_gather,
)
from digitalhuman_h3.inference.profiling import h3_nvtx_range

from .architecture import MINIMAX_H3_ADALN_MODALITY_NUM, MiniMaxH3Architecture


BF16 = torch.bfloat16
FP32 = torch.float32
_INFERENCE_ROWS = 32768

_NATIVE_STREAM_HOOK: Any | None = None
_NATIVE_STREAM_METADATA: ContextVar[tuple[Any, Any] | None] = ContextVar(
    "digitalhuman_h3_native_stream_metadata", default=None
)
_NATIVE_STREAM_LIVE_DOCUMENTS_HINT: ContextVar[tuple[int, ...] | None] = (
    ContextVar("digitalhuman_h3_native_stream_live_documents_hint", default=None)
)
_NATIVE_STREAM_MLP_VIDEO_STRIDE: ContextVar[int | None] = ContextVar(
    "digitalhuman_h3_native_stream_mlp_video_stride", default=None
)
_NATIVE_STREAM_METADATA_FALLBACK: tuple[Any, Any] | None = None
_NATIVE_STREAM_MLP_VIDEO_STRIDE_FALLBACK: int | None = None


def active_native_stream_attention_metadata() -> tuple[Any, Any] | None:
    """Return metadata visible to ordinary and checkpoint-recompute forwards."""

    # Non-reentrant checkpoint recomputation may run in an autograd worker
    # context that does not inherit Python ContextVar state.  Streaming
    # metadata scopes forbid nesting, so their bounded process fallback keeps
    # recomputation on the same attention route as the original forward.
    metadata = _NATIVE_STREAM_METADATA.get()
    if metadata is not None:
        return metadata
    return _NATIVE_STREAM_METADATA_FALLBACK


def active_native_stream_mlp_video_stride() -> int:
    """Return the MLP stride bound to the active streaming metadata."""

    stride = _NATIVE_STREAM_MLP_VIDEO_STRIDE.get()
    if stride is not None:
        return stride
    fallback = _NATIVE_STREAM_MLP_VIDEO_STRIDE_FALLBACK
    return 1 if fallback is None else fallback
_INFERENCE_PACKED_DENSE_FLASH_ATTN3 = None
_CUDNN_SDPA_UNSUPPORTED: set[tuple[int, torch.dtype, int]] = set()


def _sdpa_scaled_dot_product(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float,
) -> torch.Tensor:
    """Prefer cuDNN SDPA on CUDA (lossless BF16/FP16) with safe automatic fallback."""
    if q.is_cuda and q.dtype in (BF16, torch.float16):
        dev_idx = 0 if q.device.index is None else int(q.device.index)
        key = (dev_idx, q.dtype, int(q.shape[-1]))
        if key not in _CUDNN_SDPA_UNSUPPORTED:
            try:
                from torch.nn.attention import SDPBackend, sdpa_kernel

                with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                    return F.scaled_dot_product_attention(
                        q,
                        k,
                        v,
                        dropout_p=0.0,
                        is_causal=False,
                        scale=scale,
                    )
            except RuntimeError:
                _CUDNN_SDPA_UNSUPPORTED.add(key)
    return F.scaled_dot_product_attention(
        q,
        k,
        v,
        dropout_p=0.0,
        is_causal=False,
        scale=scale,
    )


def set_inference_packed_dense_flash_attn3(enabled: bool) -> None:
    """Select dense FA3 or SDPA for packed attention outside stream hooks."""

    global _INFERENCE_PACKED_DENSE_FLASH_ATTN3
    if not enabled:
        _INFERENCE_PACKED_DENSE_FLASH_ATTN3 = None
        return
    from flash_attn_interface import flash_attn_func

    _INFERENCE_PACKED_DENSE_FLASH_ATTN3 = flash_attn_func


def set_native_stream_attention_hook(hook: Any | None) -> None:
    global _NATIVE_STREAM_HOOK
    if hook is not None and not callable(hook):
        raise TypeError("native H3 streaming hook must be callable")
    if hook is not None and _NATIVE_STREAM_HOOK is not None:
        raise RuntimeError("a native H3 streaming hook is already installed")
    _NATIVE_STREAM_HOOK = hook


@contextmanager
def native_stream_attention_metadata(
    token_tags: torch.Tensor,
    commit_mask: torch.Tensor,
    *,
    live_documents_hint: tuple[int, ...] | None = None,
    mlp_video_stride: int = 1,
) -> Iterator[None]:
    global _NATIVE_STREAM_METADATA_FALLBACK
    global _NATIVE_STREAM_MLP_VIDEO_STRIDE_FALLBACK

    if mlp_video_stride < 1:
        raise ValueError("native stream MLP video stride must be positive")
    if active_native_stream_attention_metadata() is not None:
        raise RuntimeError("native H3 streaming attention metadata is nested")
    metadata = (token_tags, commit_mask)
    stride = int(mlp_video_stride)
    token = _NATIVE_STREAM_METADATA.set(metadata)
    live_documents_token = _NATIVE_STREAM_LIVE_DOCUMENTS_HINT.set(
        live_documents_hint
    )
    stride_token = _NATIVE_STREAM_MLP_VIDEO_STRIDE.set(stride)
    _NATIVE_STREAM_METADATA_FALLBACK = metadata
    _NATIVE_STREAM_MLP_VIDEO_STRIDE_FALLBACK = stride
    try:
        yield
    finally:
        _NATIVE_STREAM_MLP_VIDEO_STRIDE.reset(stride_token)
        _NATIVE_STREAM_LIVE_DOCUMENTS_HINT.reset(live_documents_token)
        _NATIVE_STREAM_METADATA.reset(token)
        _NATIVE_STREAM_MLP_VIDEO_STRIDE_FALLBACK = None
        _NATIVE_STREAM_METADATA_FALLBACK = None


class MiniMaxH3RMSNorm(nn.RMSNorm):
    def forward(self, value: torch.Tensor) -> torch.Tensor:

        return super().forward(value)


def _norm(size: int, *, eps: float, dtype: torch.dtype = BF16) -> nn.RMSNorm:
    return MiniMaxH3RMSNorm(size, eps=eps, dtype=dtype)


def _rotate_half(value: torch.Tensor) -> torch.Tensor:
    first, second = torch.chunk(value, 2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def compute_modulation_runs(
    indices: torch.Tensor,
    *,
    max_runs: int = 32,
) -> tuple[tuple[int, int, int], ...] | None:
    """Compress piecewise-constant AdaLN indices into (index, start, stop) host spans."""
    if indices.ndim != 1 or indices.numel() == 0:
        return None
    values, counts = torch.unique_consecutive(indices, return_counts=True)
    if int(values.numel()) > max_runs:
        return None
    val_list = values.tolist()
    cnt_list = counts.tolist()
    runs: list[tuple[int, int, int]] = []
    offset = 0
    for val, cnt in zip(val_list, cnt_list):
        length = int(cnt)
        if length > 0:
            runs.append((int(val), offset, offset + length))
            offset += length
    return tuple(runs)


def _modulation_slices(value):
    # A 32768 x 5376 FP32 gather alone is 672 MiB. Subdivide wide
    # chunks to keep even three simultaneous temporaries below 1 GiB.
    step = max(1, (300 << 20) // (4 * max(1, value.shape[-1])))
    for start in range(0, len(value), _INFERENCE_ROWS):
        stop = min(start + _INFERENCE_ROWS, len(value))
        for row in range(start, stop, step):
            yield slice(row, min(row + step, stop))


def modulate_scale_shift(
    value: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    *,
    dtype: torch.dtype,
    inplace: bool = False,
    modulation_runs: tuple[tuple[int, int, int], ...] | None = None,
) -> torch.Tensor:
    if (
        modulation_runs is not None
        and value.ndim == 2
        and not torch.is_grad_enabled()
    ):
        same_dtype = (
            value.dtype == dtype
            and scale.dtype == dtype
            and shift.dtype == dtype
        )
        out = (
            value
            if (inplace and value.dtype == dtype)
            else torch.empty(value.shape, device=value.device, dtype=dtype)
        )
        if same_dtype:
            for idx_val, start, stop in modulation_runs:
                s = 1.0 + scale[idx_val]
                b = shift[idx_val]
                if out is value:
                    out[start:stop].mul_(s).add_(b)
                else:
                    torch.mul(value[start:stop], s, out=out[start:stop])
                    out[start:stop].add_(b)
            return out
        step = max(1, (300 << 20) // (4 * max(1, value.shape[-1])))
        for idx_val, start, stop in modulation_runs:
            s = 1.0 + scale[idx_val]
            b = shift[idx_val]
            for row in range(start, stop, step):
                rows = slice(row, min(row + step, stop))
                out[rows].copy_(value[rows] * s + b)
        return out

    if value.ndim == 2 and len(value) > _INFERENCE_ROWS and not torch.is_grad_enabled():
        out = (
            value
            if (inplace and value.dtype == dtype)
            else torch.empty(value.shape, device=value.device, dtype=dtype)
        )
        for rows in _modulation_slices(value):
            idx = indices[rows]
            out[rows].copy_(value[rows] * (1.0 + scale.index_select(0, idx)) + shift.index_select(0, idx))
        return out

    return (
        value * (1.0 + scale.index_select(0, indices))
        + shift.index_select(0, indices)
    ).to(dtype)


def modulate_gate(
    value: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    indices: torch.Tensor,
    *,
    dtype: torch.dtype,
    inplace: bool = False,
    modulation_runs: tuple[tuple[int, int, int], ...] | None = None,
) -> torch.Tensor:
    if (
        modulation_runs is not None
        and value.ndim == 2
        and not torch.is_grad_enabled()
    ):
        same_dtype = (
            value.dtype == dtype
            and gate.dtype == dtype
            and other.dtype == dtype
        )
        out = (
            value
            if (inplace and value.dtype == dtype)
            else torch.empty(value.shape, device=value.device, dtype=dtype)
        )
        if same_dtype:
            for idx_val, start, stop in modulation_runs:
                g = gate[idx_val]
                torch.addcmul(value[start:stop], other[start:stop], g, out=out[start:stop])
            return out
        step = max(1, (300 << 20) // (4 * max(1, value.shape[-1])))
        for idx_val, start, stop in modulation_runs:
            g = gate[idx_val]
            for row in range(start, stop, step):
                rows = slice(row, min(row + step, stop))
                out[rows].copy_(value[rows] + g * other[rows])
        return out

    if value.ndim == 2 and len(value) > _INFERENCE_ROWS and not torch.is_grad_enabled():
        out = (
            value
            if (inplace and value.dtype == dtype)
            else torch.empty(value.shape, device=value.device, dtype=dtype)
        )
        for rows in _modulation_slices(value):
            idx = indices[rows]
            out[rows].copy_(value[rows] + gate.index_select(0, idx) * other[rows])
        return out

    return (value + gate.index_select(0, indices) * other).to(dtype)


def _slice_modulation_runs(
    modulation_runs: tuple[tuple[int, int, int], ...] | None,
    start: int,
    stop: int,
) -> tuple[tuple[int, int, int], ...] | None:
    if modulation_runs is None:
        return None
    return tuple(
        (idx_val, max(start, r_start) - start, min(stop, r_stop) - start)
        for idx_val, r_start, r_stop in modulation_runs
        if max(start, r_start) < min(stop, r_stop)
    )


def _accumulate_gated_residual_chunk(
    residual: torch.Tensor,
    chunk_out: torch.Tensor,
    *,
    start: int,
    stop: int,
    gate: torch.Tensor,
    indices: torch.Tensor,
    dtype: torch.dtype,
    modulation_runs: tuple[tuple[int, int, int], ...] | None = None,
) -> None:
    same_dtype = (
        residual.dtype == dtype
        and gate.dtype == dtype
        and chunk_out.dtype == dtype
    )
    if modulation_runs is not None and same_dtype:
        for idx_val, r_start, r_stop in modulation_runs:
            lo = max(start, r_start)
            hi = min(stop, r_stop)
            if lo < hi:
                torch.addcmul(
                    residual[lo:hi],
                    chunk_out[lo - start : hi - start],
                    gate[idx_val],
                    out=residual[lo:hi],
                )
        return
    rows = slice(start, stop)
    modulate_gate(
        residual[rows],
        gate,
        chunk_out,
        indices[rows],
        dtype=dtype,
        inplace=True,
        modulation_runs=_slice_modulation_runs(modulation_runs, start, stop),
    )


class MiniMaxH3Rope(nn.Module):
    def __init__(self, inv_freq_len: int) -> None:
        super().__init__()
        self.register_buffer(
            "inv_freq",
            torch.empty(inv_freq_len, dtype=FP32),
            persistent=True,
        )

    def forward(self, img_position_ids: torch.Tensor) -> torch.Tensor:
        if img_position_ids.dim() != 3 or img_position_ids.shape[0] != 1:
            raise ValueError(
                "img_position_ids must be [1, S, 3], got "
                f"{list(img_position_ids.shape)}"
            )
        position = img_position_ids[0].to(FP32)
        per_axis = position.unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
        temporal, height, width = per_axis.unbind(dim=1)
        half = torch.cat((temporal, height, width), dim=-1)
        return torch.cat((half, half), dim=-1)


def rope_cos_sin_cache(freqs: torch.Tensor, *, dtype: torch.dtype) -> torch.Tensor:
    half = freqs.shape[-1] // 2
    return torch.cat(
        (torch.cos(freqs[:, :half]), torch.sin(freqs[:, :half])), dim=-1
    ).to(dtype=dtype, copy=False).contiguous()


def apply_rope_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if len(q) > _INFERENCE_ROWS and not torch.is_grad_enabled():
        q_out = torch.empty_like(q, dtype=torch.promote_types(q.dtype, cos_sin_cache.dtype))
        k_out = torch.empty_like(k, dtype=torch.promote_types(k.dtype, cos_sin_cache.dtype))
        for start in range(0, len(q), _INFERENCE_ROWS):
            rows = slice(start, start + _INFERENCE_ROWS)
            q_out[rows], k_out[rows] = apply_rope_qk(
                q[rows], k[rows], cos_sin_cache, positions[rows]
            )
        return q_out, k_out

    selected = cos_sin_cache.index_select(0, positions.to(torch.long))
    half = selected.shape[-1] // 2
    cos_half, sin_half = selected.split(half, dim=-1)
    cos = torch.cat((cos_half, cos_half), dim=-1).unsqueeze(1)
    sin = torch.cat((sin_half, sin_half), dim=-1).unsqueeze(1)

    def apply(value: torch.Tensor) -> torch.Tensor:
        rotating = value[..., : selected.shape[-1]]
        passthrough = value[..., selected.shape[-1] :]
        return torch.cat(
            (rotating * cos + _rotate_half(rotating) * sin, passthrough), dim=-1
        )

    return apply(q), apply(k)


def _apply_rope_qk_inplace(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact in-place RoPE for inference chunks without cat/passthrough copies."""
    selected = cos_sin_cache.index_select(0, positions.to(torch.long))
    rot_dim = selected.shape[-1]
    half = rot_dim // 2
    cos_half = selected[:, :half].unsqueeze(1)
    sin_half = selected[:, half:].unsqueeze(1)
    for tensor in (q, k):
        r1 = tensor[..., :half]
        r2 = tensor[..., half:rot_dim]
        new_r1 = r1 * cos_half - r2 * sin_half
        new_r2 = r2 * cos_half + r1 * sin_half
        r1.copy_(new_r1)
        r2.copy_(new_r2)
    return q, k


def _packed_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor,
    cu_seqlens_host: tuple[int, ...] | None,
    max_seqlen: int,
    scale: float,
    reuse_query: bool = False,
    layout_bhsd: bool = False,
    return_segments: bool = False,
) -> torch.Tensor | list[torch.Tensor]:
    # The packed layout already carries its canonical host boundaries.  Do not
    # copy the identical device tensor back to CPU for every attention block:
    # that operation synchronizes all preceding CUDA/FSDP/Ulysses work and can
    # turn an otherwise asynchronous forward into a cross-process stall.
    bounds = (
        tuple(int(item) for item in cu_seqlens_host)
        if cu_seqlens_host is not None
        else tuple(int(item) for item in cu_seqlens.detach().cpu().tolist())
    )
    seq_dim = 1 if layout_bhsd else 0
    lengths = tuple(stop - start for start, stop in zip(bounds[:-1], bounds[1:]))
    if (
        len(bounds) < 2
        or bounds[0] != 0
        or bounds[-1] != int(q.shape[seq_dim])
        or any(length < 0 for length in lengths)
        or max_seqlen != max(lengths, default=0)
    ):
        raise ValueError("packed-attention cumulative lengths are invalid")
    segments: list[torch.Tensor] = []
    flash_attn_func = _INFERENCE_PACKED_DENSE_FLASH_ATTN3

    for start, stop in zip(bounds[:-1], bounds[1:]):
        if start == stop:
            continue
        if flash_attn_func is None:
            if layout_bhsd:
                output = _sdpa_scaled_dot_product(
                    q[:, start:stop, :].unsqueeze(0),
                    k[:, start:stop, :].unsqueeze(0),
                    v[:, start:stop, :].unsqueeze(0),
                    scale=scale,
                )
                segments.append(output[0])
            else:
                output = _sdpa_scaled_dot_product(
                    q[start:stop].transpose(0, 1).unsqueeze(0),
                    k[start:stop].transpose(0, 1).unsqueeze(0),
                    v[start:stop].transpose(0, 1).unsqueeze(0),
                    scale=scale,
                )
                segments.append(output[0].transpose(0, 1))
            continue
        q_seg = q[:, start:stop, :].transpose(0, 1) if layout_bhsd else q[start:stop]
        k_seg = k[:, start:stop, :].transpose(0, 1) if layout_bhsd else k[start:stop]
        v_seg = v[:, start:stop, :].transpose(0, 1) if layout_bhsd else v[start:stop]
        output = flash_attn_func(
            q_seg.unsqueeze(0),
            k_seg.unsqueeze(0),
            v_seg.unsqueeze(0),
            softmax_scale=scale,
            causal=False,
            num_splits=1,
        )
        if isinstance(output, tuple):
            output = output[0]
        seg_out = output.squeeze(0)
        segments.append(seg_out.transpose(0, 1) if layout_bhsd else seg_out)
    if not segments:
        raise ValueError("packed attention has no live segment")
    if return_segments:
        return segments
    if len(segments) == 1:
        return segments[0]
    if reuse_query and not torch.is_grad_enabled():
        # A padding segment of even one token would make cat allocate another
        # full attention result. The caller owns this scratch Q and all reads
        # have been enqueued on the same stream. Preserve each segment verbatim.
        offset = 0
        for segment in segments:
            seg_len = int(segment.shape[seq_dim])
            if layout_bhsd:
                q[:, offset:offset + seg_len, :].copy_(segment)
            else:
                q[offset:offset + seg_len].copy_(segment)
            offset += seg_len
        return q
    return torch.cat(segments, dim=seq_dim)


class MiniMaxH3TimeEmbedder(nn.Module):
    def __init__(
        self,
        arch: MiniMaxH3Architecture,
        *,
        context: ParallelContext,
    ) -> None:
        super().__init__()
        self.frequency_embedding_size = arch.timestep_input_dim
        self.proj_in = ColumnParallelLinear(
            arch.timestep_input_dim,
            arch.time_embed_hidden_size,
            bias=True,
            gather_output=False,
            dtype=FP32,
            context=context,
        )
        self.proj_out = RowParallelLinear(
            arch.time_embed_hidden_size,
            arch.time_embed_dim,
            bias=True,
            input_is_parallel=True,
            dtype=FP32,
            context=context,
        )
        self.register_buffer("_frequency_cache", None, persistent=False)
        self._inference_static_cache_enabled = False
        self._inference_static_cache: dict[tuple[float, ...], torch.Tensor] = {}
        self._inference_static_cache_hits = 0
        self._inference_static_cache_misses = 0

    def enable_inference_static_cache(self) -> None:
        if self.training:
            raise RuntimeError("timestep embedding static cache is inference-only")
        self._inference_static_cache_enabled = True
        self._inference_static_cache = {}
        self._inference_static_cache_hits = 0
        self._inference_static_cache_misses = 0

    def disable_inference_static_cache(self) -> None:
        self._inference_static_cache_enabled = False
        self._inference_static_cache = {}

    def inference_static_cache_stats(self) -> tuple[int, int]:
        return (
            self._inference_static_cache_hits,
            self._inference_static_cache_misses,
        )

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        if self._inference_static_cache_enabled:
            cache_key = tuple(
                float(value)
                for value in timestep.detach().to(torch.float32).cpu().tolist()
            )
            cached = self._inference_static_cache.get(cache_key)
            if cached is not None:
                self._inference_static_cache_hits += 1
                return cached
        half = self.frequency_embedding_size // 2
        frequencies = self._frequency_cache
        if frequencies is None or frequencies.device != timestep.device:
            frequencies = torch.exp(
                -math.log(10000.0)
                * torch.arange(half, dtype=FP32, device=timestep.device)
                / half
            )
            self._frequency_cache = frequencies
        args = timestep.to(FP32)[:, None] * frequencies[None]
        encoded = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        output = self.proj_out(F.silu(self.proj_in(encoded)))
        if self._inference_static_cache_enabled:
            self._inference_static_cache[cache_key] = output
            self._inference_static_cache_misses += 1
        return output


class MiniMaxH3Attention(nn.Module):
    def __init__(
        self,
        arch: MiniMaxH3Architecture,
        *,
        context: ParallelContext,
        load_time_w8a8_names: frozenset[str] = frozenset(),
        module_prefix: str | None = None,
    ) -> None:
        super().__init__()
        if arch.num_attention_heads % context.tp_world_size:
            raise ValueError("MiniMax H3 heads must be divisible by TP")
        self.parallel_context = context
        self.total_num_heads = arch.num_attention_heads
        self.num_heads = self.total_num_heads // context.tp_world_size
        self.head_dim = arch.attention_head_dim
        self.inner_dim = self.total_num_heads * self.head_dim
        self.local_inner_dim = self.num_heads * self.head_dim
        self.softmax_scale = self.head_dim**-0.5
        self.layer_name: str | None = None
        self.ulysses_qkv_exchange = "packed"
        qkv_name = f"{module_prefix}.qkv_proj"
        qkv_w8a8 = qkv_name in load_time_w8a8_names
        self.qkv_proj = MergedColumnParallelLinear(
            arch.hidden_size,
            [self.inner_dim] * 3,
            bias=False,
            gather_output=False,
            dtype=torch.int8 if qkv_w8a8 else BF16,
            weight_requires_grad=not qkv_w8a8,
            context=context,
        )
        self.q_norm = _norm(arch.attention_head_dim, eps=arch.qk_norm_eps)
        self.k_norm = _norm(arch.attention_head_dim, eps=arch.qk_norm_eps)
        self.out_proj = RowParallelLinear(
            self.inner_dim,
            arch.hidden_size,
            bias=False,
            input_is_parallel=True,
            dtype=BF16,
            context=context,
        )

    def _project_qkv(self, value, rope_cache, *, layout_bhsd: bool = False, _materialize_v: bool = True):
        total = value.shape[0]
        if total > _INFERENCE_ROWS and not torch.is_grad_enabled():
            # Prepare rows independently, but keep a single full-context SDPA.
            # Fuse RoPE into preparation so two full copies of Q/K never coexist.
            step = 16384 if layout_bhsd else 8192
            for start in range(0, total, step):
                rows = slice(start, min(start + step, total))
                cache = None if rope_cache is None else (rope_cache[0], rope_cache[1][rows])
                parts = self._project_qkv(
                    value[rows],
                    cache,
                    layout_bhsd=False,
                    _materialize_v=not layout_bhsd,
                )
                if start == 0:
                    if layout_bhsd:
                        outputs = tuple(
                            t.new_empty((self.num_heads, total, self.head_dim)) for t in parts
                        )
                    else:
                        outputs = tuple(t.new_empty((total, *t.shape[1:])) for t in parts)
                for dest, src in zip(outputs, parts):
                    if layout_bhsd:
                        dest[:, rows, :].copy_(src.transpose(0, 1))
                    else:
                        dest[rows].copy_(src)
                del parts, src
            return outputs

        qkv = self.qkv_proj(value)
        q, k, v = qkv.split(self.local_inner_dim, dim=-1)
        q = q.view(total, self.num_heads, self.head_dim)
        k = k.view(total, self.num_heads, self.head_dim)
        # Materialize v only when returning directly; chunked BHSD writes straight to dest.
        v = v.view(total, self.num_heads, self.head_dim)
        if _materialize_v:
            v = v.contiguous()
        q = self.q_norm(q)
        k = self.k_norm(k)
        if _materialize_v:
            del qkv
        if rope_cache is not None:
            if not torch.is_grad_enabled() and q.dtype == rope_cache[0].dtype:
                q, k = _apply_rope_qk_inplace(q, k, *rope_cache)
            else:
                q, k = apply_rope_qk(q, k, *rope_cache)
        if layout_bhsd:
            return q.transpose(0, 1).contiguous(), k.transpose(0, 1).contiguous(), v.transpose(0, 1).contiguous()
        return q, k, v

    def _can_head_group(self, *, ulysses_active: bool, head_groups: int) -> bool:
        return (
            head_groups > 1
            and not torch.is_grad_enabled()
            and not ulysses_active
            and self.parallel_context.tp_world_size == 1
            and self.num_heads % head_groups == 0
            and isinstance(self.qkv_proj, MergedColumnParallelLinear)
            and isinstance(self.out_proj, RowParallelLinear)
            and self.qkv_proj.bias is None
            and self.out_proj.bias is None
            and self.qkv_proj.weight.dtype != torch.int8
        )

    def _forward_head_grouped(
        self,
        value: torch.Tensor,
        *,
        rope_cache: tuple[torch.Tensor, torch.Tensor] | None,
        cu_seqlens: torch.Tensor,
        cu_seqlens_host: tuple[int, ...] | None,
        max_seqlen: int,
        head_groups: int,
        residual: torch.Tensor | None = None,
        gate: torch.Tensor | None = None,
        indices: torch.Tensor | None = None,
        modulation_runs: tuple[tuple[int, int, int], ...] | None = None,
        dtype: torch.dtype = BF16,
    ) -> torch.Tensor:
        """Exact full-sequence MHA split across independent head groups to bound Q/K/V/O VRAM."""
        total = value.shape[0]
        heads_per_group = self.num_heads // head_groups
        group_dim = heads_per_group * self.head_dim
        qkv_w = self.qkv_proj.weight
        out_w = self.out_proj.weight
        fuse_residual = residual is not None and gate is not None and indices is not None
        out_accum: torch.Tensor | None = (
            None
            if fuse_residual
            else torch.empty((total, out_w.shape[0]), device=value.device, dtype=value.dtype)
        )
        qkv_step = 16384
        out_step = _INFERENCE_ROWS

        for group_idx in range(head_groups):
            c0 = group_idx * group_dim
            c1 = c0 + group_dim
            w_q = qkv_w[c0:c1]
            w_k = qkv_w[self.local_inner_dim + c0 : self.local_inner_dim + c1]
            w_v = qkv_w[2 * self.local_inner_dim + c0 : 2 * self.local_inner_dim + c1]
            w_o = out_w[:, c0:c1]

            q_g = torch.empty(
                (heads_per_group, total, self.head_dim),
                device=value.device,
                dtype=qkv_w.dtype,
            )
            k_g = torch.empty_like(q_g)
            v_g = torch.empty_like(q_g)

            for start in range(0, total, qkv_step):
                rows = slice(start, min(start + qkv_step, total))
                xv = value[rows]
                chunk_len = xv.shape[0]
                qv = self.q_norm(F.linear(xv, w_q).view(chunk_len, heads_per_group, self.head_dim))
                kv = self.k_norm(F.linear(xv, w_k).view(chunk_len, heads_per_group, self.head_dim))
                vv = F.linear(xv, w_v).view(chunk_len, heads_per_group, self.head_dim)
                if rope_cache is not None:
                    pos = rope_cache[1][rows]
                    if qv.dtype == rope_cache[0].dtype:
                        qv, kv = _apply_rope_qk_inplace(qv, kv, rope_cache[0], pos)
                    else:
                        qv, kv = apply_rope_qk(qv, kv, rope_cache[0], pos)
                q_g[:, rows, :].copy_(qv.transpose(0, 1))
                k_g[:, rows, :].copy_(kv.transpose(0, 1))
                v_g[:, rows, :].copy_(vv.transpose(0, 1))
                del xv, qv, kv, vv

            if group_idx == head_groups - 1:
                del value

            segments = _packed_sdpa(
                q_g,
                k_g,
                v_g,
                cu_seqlens=cu_seqlens,
                cu_seqlens_host=cu_seqlens_host,
                max_seqlen=max_seqlen,
                scale=self.softmax_scale,
                reuse_query=False,
                layout_bhsd=True,
                return_segments=True,
            )
            assert isinstance(segments, list)
            del q_g, k_g, v_g

            seg_offset = 0
            for seg_idx in range(len(segments)):
                seg = segments[seg_idx]
                segments[seg_idx] = None  # type: ignore[call-overload]
                seg_len = int(seg.shape[1])
                for local_start in range(0, seg_len, out_step):
                    local_stop = min(local_start + out_step, seg_len)
                    chunk_o = seg[:, local_start:local_stop, :].transpose(0, 1).reshape(-1, group_dim)
                    proj = F.linear(chunk_o, w_o)
                    g_start = seg_offset + local_start
                    g_stop = seg_offset + local_stop
                    if fuse_residual:
                        assert residual is not None and gate is not None and indices is not None
                        _accumulate_gated_residual_chunk(
                            residual,
                            proj,
                            start=g_start,
                            stop=g_stop,
                            gate=gate,
                            indices=indices,
                            dtype=dtype,
                            modulation_runs=modulation_runs,
                        )
                    else:
                        assert out_accum is not None
                        rows = slice(g_start, g_stop)
                        if group_idx == 0:
                            out_accum[rows].copy_(proj)
                        else:
                            out_accum[rows].add_(proj)
                    del chunk_o, proj
                seg_offset += seg_len
                del seg
            del segments

        if fuse_residual:
            assert residual is not None
            return residual
        assert out_accum is not None
        return out_accum

    def forward(
        self,
        value: torch.Tensor | list[torch.Tensor],
        *,
        rope_cache: tuple[torch.Tensor, torch.Tensor] | None,
        cu_seqlens: torch.Tensor,
        cu_seqlens_host: tuple[int, ...] | None,
        max_seqlen: int,
        ulysses_active: bool,
        head_groups: int = 1,
        residual: torch.Tensor | None = None,
        gate: torch.Tensor | None = None,
        indices: torch.Tensor | None = None,
        modulation_runs: tuple[tuple[int, int, int], ...] | None = None,
        dtype: torch.dtype = BF16,
    ) -> torch.Tensor:
        if isinstance(value, list):
            value = value.pop()
        total = value.shape[0]
        fuse_residual = (
            residual is not None
            and gate is not None
            and indices is not None
            and not torch.is_grad_enabled()
        )
        if self._can_head_group(ulysses_active=ulysses_active, head_groups=head_groups):
            return self._forward_head_grouped(
                value,
                rope_cache=rope_cache,
                cu_seqlens=cu_seqlens,
                cu_seqlens_host=cu_seqlens_host,
                max_seqlen=max_seqlen,
                head_groups=head_groups,
                residual=residual if fuse_residual else None,
                gate=gate if fuse_residual else None,
                indices=indices if fuse_residual else None,
                modulation_runs=modulation_runs,
                dtype=dtype,
            )

        use_bhsd = (
            total > _INFERENCE_ROWS
            and not torch.is_grad_enabled()
            and not ulysses_active
            and value.is_cuda
        )
        q, k, v = self._project_qkv(value, rope_cache, layout_bhsd=use_bhsd)
        del value
        if ulysses_active:
            q, k, v = packed_qkv_sequence_to_heads(
                q, k, v, context=self.parallel_context, exchange_policy=self.ulysses_qkv_exchange,
            )
        if use_bhsd:
            segments = _packed_sdpa(
                q, k, v, cu_seqlens=cu_seqlens, cu_seqlens_host=cu_seqlens_host,
                max_seqlen=max_seqlen, scale=self.softmax_scale,
                reuse_query=False,
                layout_bhsd=True,
                return_segments=True,
            )
            assert isinstance(segments, list)
            del q, k, v
            projected = None
            seg_offset = 0
            for seg_idx in range(len(segments)):
                seg = segments[seg_idx]
                segments[seg_idx] = None  # type: ignore[call-overload]
                seg_len = int(seg.shape[1])
                for local_start in range(0, seg_len, _INFERENCE_ROWS):
                    local_stop = min(local_start + _INFERENCE_ROWS, seg_len)
                    chunk = seg[:, local_start:local_stop, :].transpose(0, 1).reshape(
                        -1, self.local_inner_dim
                    )
                    part = self.out_proj(chunk)
                    g_start = seg_offset + local_start
                    g_stop = seg_offset + local_stop
                    if fuse_residual:
                        assert residual is not None and gate is not None and indices is not None
                        _accumulate_gated_residual_chunk(
                            residual,
                            part,
                            start=g_start,
                            stop=g_stop,
                            gate=gate,
                            indices=indices,
                            dtype=dtype,
                            modulation_runs=modulation_runs,
                        )
                    else:
                        if projected is None:
                            projected = part.new_empty((total, part.shape[-1]))
                        projected[g_start:g_stop].copy_(part)
                    del chunk, part
                seg_offset += seg_len
                del seg
            del segments
            if fuse_residual:
                assert residual is not None
                return residual
            assert projected is not None
            return projected

        output = _packed_sdpa(
            q, k, v, cu_seqlens=cu_seqlens, cu_seqlens_host=cu_seqlens_host,
            max_seqlen=max_seqlen, scale=self.softmax_scale,
            reuse_query=total > _INFERENCE_ROWS and not ulysses_active,
            layout_bhsd=False,
        )
        assert isinstance(output, torch.Tensor)
        del q, k, v
        if ulysses_active:
            output = heads_to_sequence(
                output, context=self.parallel_context, num_heads=self.num_heads
            )
        projected = self.out_proj(output.reshape(total, self.local_inner_dim))
        del output
        if fuse_residual:
            assert residual is not None and gate is not None and indices is not None
            return modulate_gate(
                residual,
                gate,
                projected,
                indices,
                dtype=dtype,
                inplace=True,
                modulation_runs=modulation_runs,
            )
        return projected


class MiniMaxH3MLP(nn.Module):
    def __init__(
        self,
        arch: MiniMaxH3Architecture,
        *,
        context: ParallelContext,
        load_time_w8a8_names: frozenset[str] = frozenset(),
        module_prefix: str | None = None,
    ) -> None:
        super().__init__()
        fc1_name = f"{module_prefix}.fc1"
        fc1_w8a8 = fc1_name in load_time_w8a8_names
        self.fc1 = MergedColumnParallelLinear(
            arch.hidden_size,
            [arch.ffn_hidden_size] * 2,
            bias=False,
            gather_output=False,
            dtype=torch.int8 if fc1_w8a8 else BF16,
            weight_requires_grad=not fc1_w8a8,
            context=context,
        )
        self.fc2 = RowParallelLinear(
            arch.ffn_hidden_size,
            arch.hidden_size,
            bias=False,
            input_is_parallel=True,
            dtype=BF16,
            context=context,
        )

    def _forward_dense(self, value: torch.Tensor) -> torch.Tensor:
        if value.ndim == 2 and len(value) > _INFERENCE_ROWS and not torch.is_grad_enabled():
            out = torch.empty_like(value)
            for start in range(0, len(value), _INFERENCE_ROWS):
                rows = slice(start, start + _INFERENCE_ROWS)
                # Scope gate/up views to one call so the previous fc1 is freed.
                out[rows] = self._forward_dense(value[rows])
            return out

        projected = self.fc1(value)
        gate, up = projected.chunk(2, dim=-1)
        if not torch.is_grad_enabled():
            gate = F.silu(gate, inplace=True)
            gate.mul_(up)
            return self.fc2(gate)
        return self.fc2(F.silu(gate) * up)

    def forward_gated_residual(
        self,
        value: torch.Tensor | None,
        *,
        residual: torch.Tensor,
        gate: torch.Tensor,
        indices: torch.Tensor,
        dtype: torch.dtype,
        modulation_runs: tuple[tuple[int, int, int], ...] | None = None,
        norm: nn.Module | None = None,
        shift: torch.Tensor | None = None,
        scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fuse chunked (optional norm+mod +) MLP with in-place residual gating."""
        total = len(residual) if value is None else len(value)
        fuse_norm = norm is not None and shift is not None and scale is not None
        for start in range(0, total, _INFERENCE_ROWS):
            stop = min(start + _INFERENCE_ROWS, total)
            rows = slice(start, stop)
            if fuse_norm:
                assert norm is not None and shift is not None and scale is not None
                chunk_in = modulate_scale_shift(
                    norm(residual[rows]),
                    shift,
                    scale,
                    indices[rows],
                    dtype=dtype,
                    inplace=True,
                    modulation_runs=_slice_modulation_runs(modulation_runs, start, stop),
                )
                chunk_out = self._forward_dense(chunk_in)
                del chunk_in
            else:
                assert value is not None
                chunk_out = self._forward_dense(value[rows])
            _accumulate_gated_residual_chunk(
                residual,
                chunk_out,
                start=start,
                stop=stop,
                gate=gate,
                indices=indices,
                dtype=dtype,
                modulation_runs=modulation_runs,
            )
            del chunk_out
        return residual

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self._forward_dense(value)


class MiniMaxH3AdalnProj(nn.Module):
    def __init__(
        self,
        arch: MiniMaxH3Architecture,
        out_features: int,
        *,
        expand_ratio: int,
        modality_num: int,
        context: ParallelContext,
    ) -> None:
        super().__init__()
        if out_features != expand_ratio * arch.hidden_size * modality_num:
            raise ValueError("MiniMax H3 AdaLN output contract differs")
        self.expand_ratio = expand_ratio
        self.modality_num = modality_num
        self.hidden_size = arch.hidden_size
        self.parallel_context = context
        self.linear = ColumnParallelLinear(
            arch.time_embed_dim,
            out_features,
            bias=True,
            gather_output=False,
            dtype=BF16,
            context=context,
        )
        self._inference_static_cache_enabled = False
        self._inference_static_cache: dict[
            int, tuple[torch.Tensor, ...]
        ] = {}
        self._inference_static_cache_hits = 0
        self._inference_static_cache_misses = 0

    def enable_inference_static_cache(self) -> None:
        if self.training:
            raise RuntimeError("AdaLN static cache is inference-only")
        self._inference_static_cache_enabled = True
        self._inference_static_cache = {}
        self._inference_static_cache_hits = 0
        self._inference_static_cache_misses = 0

    def disable_inference_static_cache(self) -> None:
        self._inference_static_cache_enabled = False
        self._inference_static_cache = {}

    def inference_static_cache_stats(self) -> tuple[int, int]:
        return (
            self._inference_static_cache_hits,
            self._inference_static_cache_misses,
        )

    def project_local(self, value: torch.Tensor) -> torch.Tensor:
        return self.linear(value)

    def split_output(self, value: torch.Tensor) -> tuple[torch.Tensor, ...]:
        rows = value.shape[0]
        value = value.view(
            rows * self.modality_num, self.expand_ratio * self.hidden_size
        )
        return tuple(value.chunk(self.expand_ratio, dim=-1))

    def forward(self, value: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if self._inference_static_cache_enabled:
            cache_key = id(value)
            cached = self._inference_static_cache.get(cache_key)
            if cached is not None:
                self._inference_static_cache_hits += 1
                return cached
        projected = tp_all_gather(
            self.project_local(value), context=self.parallel_context
        )
        output = self.split_output(projected)
        if self._inference_static_cache_enabled:
            self._inference_static_cache[cache_key] = output
            self._inference_static_cache_misses += 1
        return output


class MiniMaxH3TokenRefinerBlock(nn.Module):
    def __init__(self, arch: MiniMaxH3Architecture, *, context: ParallelContext) -> None:
        super().__init__()
        self.norm1 = _norm(arch.hidden_size, eps=arch.norm_eps)
        self.norm2 = _norm(arch.hidden_size, eps=arch.norm_eps)
        self.attn = MiniMaxH3Attention(arch, context=context)
        self.mlp = MiniMaxH3MLP(arch, context=context)

    def forward(
        self,
        value: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        cu_seqlens_host: tuple[int, ...] | None,
        max_seqlen: int,
    ) -> torch.Tensor:
        value = value + self.attn(
            self.norm1(value),
            rope_cache=None,
            cu_seqlens=cu_seqlens,
            cu_seqlens_host=cu_seqlens_host,
            max_seqlen=max_seqlen,
            ulysses_active=False,
        )
        return value + self.mlp(self.norm2(value))


class MiniMaxH3TokenRefiner(nn.Module):
    def __init__(self, arch: MiniMaxH3Architecture, *, context: ParallelContext) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            MiniMaxH3TokenRefinerBlock(arch, context=context)
            for _ in range(arch.token_refiner_num_layers)
        )
        self.final_norm = _norm(arch.hidden_size, eps=arch.final_norm_eps)

    def forward(
        self,
        value: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        cu_seqlens_host: tuple[int, ...] | None,
        max_seqlen: int,
    ) -> torch.Tensor:
        for block in self.blocks:
            value = block(
                value,
                cu_seqlens=cu_seqlens,
                cu_seqlens_host=cu_seqlens_host,
                max_seqlen=max_seqlen,
            )
        return self.final_norm(value)


class MiniMaxH3DiTBlock(nn.Module):
    def __init__(
        self,
        arch: MiniMaxH3Architecture,
        *,
        context: ParallelContext,
        load_time_w8a8_names: frozenset[str] = frozenset(),
        module_prefix: str | None = None,
    ) -> None:
        super().__init__()
        self.norm1 = _norm(arch.hidden_size, eps=arch.norm_eps)
        self.norm2 = _norm(arch.hidden_size, eps=arch.norm_eps)
        self.attn = MiniMaxH3Attention(
            arch,
            context=context,
            load_time_w8a8_names=load_time_w8a8_names,
            module_prefix=(
                None if module_prefix is None else f"{module_prefix}.attn"
            ),
        )
        self.mlp = MiniMaxH3MLP(
            arch,
            context=context,
            load_time_w8a8_names=load_time_w8a8_names,
            module_prefix=(
                None if module_prefix is None else f"{module_prefix}.mlp"
            ),
        )
        self.adaln_proj = MiniMaxH3AdalnProj(
            arch,
            arch.adaln_out_features,
            expand_ratio=6,
            modality_num=MINIMAX_H3_ADALN_MODALITY_NUM,
            context=context,
        )

    def forward(
        self,
        value: torch.Tensor,
        *,
        adaln_input: torch.Tensor,
        combined_indices: torch.Tensor,
        rope_cache: tuple[torch.Tensor, torch.Tensor],
        cu_seqlens: torch.Tensor,
        cu_seqlens_host: tuple[int, ...] | None,
        max_seqlen: int,
        ulysses_active: bool,
        modulation_runs: tuple[tuple[int, int, int], ...] | None = None,
        attention_head_groups: int = 1,
    ) -> torch.Tensor:
        layer_label = self.attn.layer_name or "blocks.unknown"
        inference = not torch.is_grad_enabled()
        with h3_nvtx_range(f"dit.{layer_label}.adaln_norm"):
            parameters = self.adaln_proj(adaln_input)
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = parameters

        with h3_nvtx_range(f"dit.{layer_label}.pre_attention_norm"):
            residual = value
            hidden = modulate_scale_shift(
                self.norm1(value),
                shift_msa,
                scale_msa,
                combined_indices,
                dtype=BF16,
                inplace=inference,
                modulation_runs=modulation_runs,
            )
        fuse_attn_residual = inference and residual.ndim == 2 and residual.dtype == BF16
        with h3_nvtx_range(f"dit.{layer_label}.attention"):
            if inference:
                hidden_box = [hidden]
                del hidden
                if fuse_attn_residual:
                    value = self.attn(
                        hidden_box,
                        rope_cache=rope_cache,
                        cu_seqlens=cu_seqlens,
                        cu_seqlens_host=cu_seqlens_host,
                        max_seqlen=max_seqlen,
                        ulysses_active=ulysses_active,
                        head_groups=attention_head_groups,
                        residual=residual,
                        gate=gate_msa,
                        indices=combined_indices,
                        modulation_runs=modulation_runs,
                        dtype=BF16,
                    )
                    del residual
                else:
                    hidden = self.attn(
                        hidden_box,
                        rope_cache=rope_cache,
                        cu_seqlens=cu_seqlens,
                        cu_seqlens_host=cu_seqlens_host,
                        max_seqlen=max_seqlen,
                        ulysses_active=ulysses_active,
                        head_groups=attention_head_groups,
                    )
            else:
                hidden = self.attn(
                    hidden,
                    rope_cache=rope_cache,
                    cu_seqlens=cu_seqlens,
                    cu_seqlens_host=cu_seqlens_host,
                    max_seqlen=max_seqlen,
                    ulysses_active=ulysses_active,
                )
        with h3_nvtx_range(f"dit.{layer_label}.post_attention_norm"):
            if not fuse_attn_residual:
                value = modulate_gate(
                    residual,
                    gate_msa,
                    hidden,
                    combined_indices,
                    dtype=BF16,
                    inplace=inference,
                    modulation_runs=modulation_runs,
                )
                del residual, hidden
            if (
                inference
                and value.ndim == 2
                and len(value) > _INFERENCE_ROWS
                and value.dtype == BF16
            ):
                with h3_nvtx_range(f"dit.{layer_label}.mlp"):
                    return self.mlp.forward_gated_residual(
                        None,
                        residual=value,
                        gate=gate_mlp,
                        indices=combined_indices,
                        dtype=BF16,
                        modulation_runs=modulation_runs,
                        norm=self.norm2,
                        shift=shift_mlp,
                        scale=scale_mlp,
                    )
            hidden = modulate_scale_shift(
                self.norm2(value),
                shift_mlp,
                scale_mlp,
                combined_indices,
                dtype=BF16,
                inplace=inference,
                modulation_runs=modulation_runs,
            )
        residual = value
        with h3_nvtx_range(f"dit.{layer_label}.mlp"):
            if (
                inference
                and hidden.ndim == 2
                and len(hidden) > _INFERENCE_ROWS
                and residual.dtype == BF16
            ):
                return self.mlp.forward_gated_residual(
                    hidden,
                    residual=residual,
                    gate=gate_mlp,
                    indices=combined_indices,
                    dtype=BF16,
                    modulation_runs=modulation_runs,
                )
            mlp_out = self.mlp(hidden)
            if inference:
                del hidden
            return modulate_gate(
                residual,
                gate_mlp,
                mlp_out,
                combined_indices,
                dtype=BF16,
                inplace=inference,
                modulation_runs=modulation_runs,
            )


class MiniMaxH3FinalLayer(nn.Module):
    def __init__(self, arch: MiniMaxH3Architecture, *, context: ParallelContext) -> None:
        super().__init__()
        self.norm = _norm(arch.hidden_size, eps=arch.final_norm_eps)
        self.adaln_proj = MiniMaxH3AdalnProj(
            arch,
            arch.final_adaln_out_features,
            expand_ratio=2,
            modality_num=1,
            context=context,
        )
        self.video_out = ColumnParallelLinear(
            arch.hidden_size,
            arch.video_row_width,
            bias=True,
            gather_output=False,
            dtype=FP32,
            context=context,
        )
        self.audio_out = ColumnParallelLinear(
            arch.hidden_size,
            arch.audio_latent_channels,
            bias=True,
            gather_output=False,
            dtype=FP32,
            context=context,
        )

    def _project(self, value, adaln_input, indices, heads):
        shift, scale = self.adaln_proj(adaln_input)

        def project(rows):
            hidden = modulate_scale_shift(
                self.norm(value[rows]), shift, scale, indices[rows], dtype=BF16
            ).to(FP32)
            return tuple(head(hidden) for head in heads)

        if torch.is_grad_enabled() or len(value) <= _INFERENCE_ROWS:
            return project(slice(None))
        for start in range(0, len(value), _INFERENCE_ROWS):
            rows = slice(start, start + _INFERENCE_ROWS)
            parts = project(rows)
            if start == 0:
                outputs = tuple(t.new_empty((len(value), t.shape[-1])) for t in parts)
            for dest, src in zip(outputs, parts):
                dest[rows].copy_(src)
        return outputs

    def forward(
        self,
        value: torch.Tensor,
        *,
        adaln_input: torch.Tensor,
        inverse_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._project(value, adaln_input, inverse_indices, (self.video_out, self.audio_out))

    def forward_audio_only(
        self,
        value: torch.Tensor,
        *,
        adaln_input: torch.Tensor,
        inverse_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Project only audio velocity for the Base teacher pass."""

        return self._project(value, adaln_input, inverse_indices, (self.audio_out,))[0]

    def forward_video_only(
        self,
        value: torch.Tensor,
        *,
        adaln_input: torch.Tensor,
        inverse_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Project only video velocity when audio is supplied by Base10."""

        return self._project(value, adaln_input, inverse_indices, (self.video_out,))[0]


__all__ = [
    "BF16",
    "FP32",
    "MiniMaxH3Attention",
    "MiniMaxH3DiTBlock",
    "MiniMaxH3FinalLayer",
    "MiniMaxH3MLP",
    "MiniMaxH3Rope",
    "MiniMaxH3TimeEmbedder",
    "MiniMaxH3TokenRefiner",
    "active_native_stream_attention_metadata",
    "active_native_stream_mlp_video_stride",
    "apply_rope_qk",
    "compute_modulation_runs",
    "set_inference_packed_dense_flash_attn3",
    "modulate_gate",
    "modulate_scale_shift",
    "native_stream_attention_metadata",
    "rope_cos_sin_cache",
    "set_native_stream_attention_hook",
]
