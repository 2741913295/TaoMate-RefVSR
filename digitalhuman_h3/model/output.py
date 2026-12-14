# Modified for the TaoMate H3-VSR full-sequence video decode path.
"""Decode and save native MiniMax H3 audio-video outputs."""

from __future__ import annotations

from contextlib import contextmanager
import importlib
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
import types
import weakref
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import torch

from .components import (
    configure_bundled_video_vae_tile_parallel,
    load_bundled_audio_vae,
    load_bundled_video_vae,
    read_component_config,
)
from .packed_tokens import minimax_h3_patchify_video_latent
from ..video_vae_receipt import (
    BALANCED_LOCAL_TEMPORAL_OUTPUT_SCHEMA,
    LOCAL_TEMPORAL_OUTPUT_SCHEMA,
    TEMPORAL_WINDOW_DP_LOCAL_OUTPUT_SCHEMA,
    balanced_temporal_frame_shard,
    balanced_temporal_window_shard,
)


def apply_low_freq_color_fix(sr_chunk: torch.Tensor, lr_chunk: torch.Tensor) -> torch.Tensor:
    """Replace SR low-frequency color/luminance with upscaled LR while keeping 100% SR high-frequency detail."""
    squeeze_batch = sr_chunk.ndim == 5
    if squeeze_batch:
        sr = sr_chunk[0].permute(1, 0, 2, 3).float()  # [T, 3, H, W]
    else:
        sr = sr_chunk.float()
    if lr_chunk.ndim == 5:
        lr = lr_chunk[0].permute(1, 0, 2, 3).to(device=sr.device, dtype=torch.float32)
    else:
        lr = lr_chunk.to(device=sr.device, dtype=torch.float32)
    if lr.max().item() > 1.5 if lr.numel() else False:
        lr = lr / 255.0
    _, _, h, w = sr.shape
    if lr.shape[-2:] != (h, w):
        lr_up = torch.nn.functional.interpolate(
            lr, size=(h, w), mode="bicubic", align_corners=False
        ).clamp(0.0, 1.0)
    else:
        lr_up = lr.clamp(0.0, 1.0)

    low_h = max(8, min(h, round(h / 32)))
    low_w = max(8, min(w, round(w / 32)))

    def _low_freq(img: torch.Tensor) -> torch.Tensor:
        down = torch.nn.functional.interpolate(img, size=(low_h, low_w), mode="area")
        return torch.nn.functional.interpolate(
            down, size=(h, w), mode="bilinear", align_corners=False
        )

    sr_low = _low_freq(sr)
    lr_low = _low_freq(lr_up)
    fixed = (sr - sr_low + lr_low).clamp(0.0, 1.0)
    if squeeze_batch:
        return fixed.permute(1, 0, 2, 3).unsqueeze(0)
    return fixed


def _reverse_normalize(
    latent: torch.Tensor,
    *,
    mean_values: list[float],
    std_values: list[float],
) -> torch.Tensor:
    mean = torch.as_tensor(mean_values, dtype=latent.dtype, device=latent.device)
    std = torch.as_tensor(std_values, dtype=latent.dtype, device=latent.device)
    if mean.ndim != 1 or mean.shape != std.shape or int(latent.shape[1]) != int(mean.numel()):
        raise ValueError("H3 VAE latent normalization geometry differs")
    shape = [1] * latent.ndim
    shape[1] = int(mean.numel())
    return latent * std.view(shape) + mean.view(shape)


def _canonical_video(
    frames: torch.Tensor,
    *,
    batch_size: int,
    preserve_dtype: bool = False,
) -> torch.Tensor:
    if frames.ndim == 4:
        frames = frames.reshape(batch_size, -1, *frames.shape[1:]).transpose(1, 2)
    if frames.ndim != 5 or int(frames.shape[0]) != batch_size:
        raise ValueError(f"unexpected decoded H3 video shape {tuple(frames.shape)}")
    if preserve_dtype:
        return frames.contiguous()
    return frames.float().contiguous()


@contextmanager
def _prefer_vae_cudnn_sdpa(enabled: bool):
    """Temporarily prefer cuDNN SDPA inside the bundled ViT3D VAE without editing weights/."""
    if not enabled:
        yield
        return
    env_key = "MINIMAX_H3_TORCH_SDPA_BACKEND"
    previous = os.environ.get(env_key)
    if not previous or previous.strip().lower() in {"auto", "default"}:
        os.environ[env_key] = "cudnn"
        changed = True
    else:
        changed = False
    try:
        yield
    finally:
        if changed:
            if previous is None:
                os.environ.pop(env_key, None)
            else:
                os.environ[env_key] = previous


@contextmanager
def _prefer_vae_fp16_accumulation(enabled: bool):
    """Temporarily enable FP16 Tensor Core accumulation inside ViT3D VAE decode (PSNR > 62 dB)."""
    flag = os.environ.get("MINIMAX_H3_VAE_DECODER_FAST_FP16_ACCUM", "1").strip().lower()
    want = enabled and flag not in {"0", "false", "no", "off"}
    if not want or not hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
        yield
        return
    previous = bool(torch.backends.cuda.matmul.allow_fp16_accumulation)
    torch.backends.cuda.matmul.allow_fp16_accumulation = True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_fp16_accumulation = previous


def prepare_video_vae_decoder_fast_2d_ops(video_vae: Any) -> bool:
    """Wrap ViT3D decoder block Linears & SwiGLU to use 2D F.linear + in-place SiLU*up.

    Avoids PyTorch 2.9's 3D F.linear(x, w, bias) fallback under allow_fp16_accumulation=True
    (195.7 TFLOPS 2D vs 51.2 TFLOPS 3D on Ada Lovelace) while keeping original RoPE & norms
    untouched and making zero modifications to weights/.
    """
    decoder = getattr(video_vae, "decoder", None)
    blocks = getattr(decoder, "transformer_blocks", None)
    if blocks is None or not isinstance(blocks, torch.nn.Module):
        return False
    patched = False

    def _wrap_2d_linear(lin: torch.nn.Module) -> bool:
        if not isinstance(lin, torch.nn.Linear) or getattr(lin, "_h3vsr_2d_linear_patched", False):
            return False

        def _forward_2d(self_lin: torch.nn.Linear, inp: torch.Tensor) -> torch.Tensor:
            if inp.ndim > 2:
                orig = inp.shape
                out = torch.nn.functional.linear(
                    inp.reshape(-1, orig[-1]), self_lin.weight, self_lin.bias
                )
                return out.reshape(*orig[:-1], out.shape[-1])
            return torch.nn.functional.linear(inp, self_lin.weight, self_lin.bias)

        lin.forward = types.MethodType(_forward_2d, lin)  # type: ignore[method-assign]
        lin._h3vsr_2d_linear_patched = True  # type: ignore[attr-defined]
        return True

    for blk in blocks:
        attn = getattr(blk, "attn", None)
        if attn is not None:
            for attr in ("to_qkv", "to_out"):
                mod = getattr(attn, attr, None)
                if mod is not None and _wrap_2d_linear(mod):
                    patched = True
        ff = getattr(blk, "ff", None)
        if (
            ff is not None
            and not getattr(ff, "_h3vsr_fast_ff_patched", False)
            and isinstance(getattr(ff, "w1", None), torch.nn.Linear)
            and isinstance(getattr(ff, "w2", None), torch.nn.Linear)
        ):
            def _fast_ff_forward(self_ff: Any, hidden_states: torch.Tensor) -> torch.Tensor:
                orig = hidden_states.shape
                x2d = hidden_states.reshape(-1, orig[-1]) if hidden_states.ndim > 2 else hidden_states
                h = torch.nn.functional.linear(x2d, self_ff.w1.weight, self_ff.w1.bias)
                if getattr(self_ff, "use_gated", False):
                    gate, up = h.chunk(2, dim=-1)
                    if isinstance(getattr(self_ff, "act_fn", None), torch.nn.SiLU):
                        torch.nn.functional.silu(gate, inplace=True)
                        gate.mul_(up)
                        mid = gate
                    else:
                        mid = self_ff.act_fn(gate) * up
                else:
                    mid = self_ff.act_fn(h)
                out = torch.nn.functional.linear(mid, self_ff.w2.weight, self_ff.w2.bias)
                return out.reshape(*orig[:-1], out.shape[-1]) if hidden_states.ndim > 2 else out

            ff.forward = types.MethodType(_fast_ff_forward, ff)
            ff._h3vsr_fast_ff_patched = True
            patched = True
    return patched


def prepare_video_vae_decoder_fp16_linears(video_vae: Any) -> bool:
    """Convert ViT3D decoder transformer-block Linear layers to FP16 (bit-exact with FP16 autocast).

    Keeps x_embedder, proj_out, post_quant_conv, encoder, and all norms in FP32 to match the
    bundled autocast policy while roughly halving decoder VRAM and H2D transfer volume.
    """
    decoder = getattr(video_vae, "decoder", None)
    blocks = getattr(decoder, "transformer_blocks", None)
    if blocks is None or not isinstance(blocks, torch.nn.Module):
        return False
    converted = False
    for module in blocks.modules():
        if isinstance(module, torch.nn.Linear):
            if module.weight is not None and module.weight.dtype == torch.float32:
                module.to(dtype=torch.float16)
                converted = True
    return converted


def _decode_tiled_streaming(
    vae,
    z: torch.Tensor,
    *,
    tile_batch_size: int | None = None,
) -> torch.Tensor:
    """Single-rank, unstacked-equivalent KL VAE tiled_decode with optional CUDA tile micro-batching."""
    r = vae.vae_ratio
    height, width = z.shape[-2] * r, z.shape[-1] * r
    ys, heights, dy = vae.split_tiles(height, True)
    xs, widths, dx = vae.split_tiles(width, True)
    if tile_batch_size is None:
        tile_batch_size = (
            16
            if (z.is_cuda and isinstance(getattr(vae, "decoder", None), torch.nn.Module))
            else 1
        )
    tile_batch_size = max(1, int(tile_batch_size))
    above = [None] * len(xs)
    result = None

    def _decode_row_tiles(y: int, h: int) -> list[torch.Tensor]:
        if tile_batch_size <= 1 or len(xs) <= 1:
            return [
                vae.decode(z[..., y // r : (y + h) // r, x // r : (x + w) // r])
                for x, w in zip(xs, widths)
            ]
        decoded_row: list[torch.Tensor | None] = [None] * len(xs)
        j = 0
        while j < len(xs):
            w0 = widths[j]
            batch_indices = [j]
            k = j + 1
            while k < len(xs) and len(batch_indices) < tile_batch_size and widths[k] == w0:
                batch_indices.append(k)
                k += 1
            if len(batch_indices) == 1:
                x = xs[j]
                decoded_row[j] = vae.decode(
                    z[..., y // r : (y + h) // r, x // r : (x + w0) // r]
                )
            else:
                batch_in = torch.cat(
                    [
                        z[..., y // r : (y + h) // r, xs[idx] // r : (xs[idx] + widths[idx]) // r]
                        for idx in batch_indices
                    ],
                    dim=0,
                )
                batch_out = vae.decode(batch_in)
                del batch_in
                sample_b = int(z.shape[0])
                parts = batch_out.unflatten(0, (len(batch_indices), sample_b)).unbind(dim=0)
                del batch_out
                for idx, part in zip(batch_indices, parts):
                    decoded_row[idx] = part
            j = k
        return decoded_row  # type: ignore[return-value]

    for i, (y, h) in enumerate(zip(ys, heights)):
        left = None
        row_decoded = _decode_row_tiles(y, h)
        for j, (x, w) in enumerate(zip(xs, widths)):
            raw = row_decoded[j]
            row_decoded[j] = None
            if result is None:
                result = raw.new_empty((*raw.shape[:-2], height, width))
            # klvae reads original, unblended neighbors even at four-way seams.
            tile = vae.blend(above[j], raw, dy[i - 1], dim=-2) if i else raw
            if j:
                tile = vae.blend(left, tile, dx[j - 1], dim=-1)
            if i < len(dy):
                above[j] = raw[..., -dy[i] :, :].clone()
            else:
                above[j] = None
            left = raw
            rows = h - (dy[i] if i < len(dy) else 0)
            cols = w - (dx[j] if j < len(dx) else 0)
            result[..., y : y + rows, x : x + cols].copy_(tile[..., :rows, :cols])
            del tile, raw
    return result


class H3LatentDecoder:
    """Native H3 VAE with full-resolution, time-balanced CPU output for long clips."""
    def __init__(
        self,
        *,
        video_vae_root: Path | None = None,
        audio_vae_root: Path | None = None,
        video_parallel_group: Any | None = None,
        video_parallel_rank: int = 0,
        video_parallel_world_size: int = 1,
        load_audio: bool = True,
        video_vae: Any | None = None,
        video_config: dict[str, Any] | None = None,
    ) -> None:
        self.video_parallel_group = video_parallel_group
        self.video_parallel_rank = video_parallel_rank
        self.video_parallel_world_size = video_parallel_world_size
        if video_config is not None:
            self.video_config = video_config
        else:
            if video_vae_root is None:
                raise ValueError("video_vae_root is required when video_config is not supplied")
            self.video_config = read_component_config(video_vae_root)
        if load_audio:
            if audio_vae_root is None:
                raise ValueError("audio_vae_root is required when load_audio is True")
            self.audio_config = read_component_config(audio_vae_root)
        else:
            self.audio_config = None
        if video_vae is not None:
            self.video_vae = video_vae.cpu().eval()
            configure_bundled_video_vae_tile_parallel(
                self.video_vae,
                group=video_parallel_group,
                rank=video_parallel_rank,
                world_size=video_parallel_world_size,
            )
        else:
            if video_vae_root is None:
                raise ValueError("video_vae_root is required when video_vae is not supplied")
            self.video_vae = load_bundled_video_vae(
                video_vae_root,
                tile_parallel_group=video_parallel_group,
                tile_parallel_rank=video_parallel_rank,
                tile_parallel_world_size=video_parallel_world_size,
            ).cpu().eval()
        self.audio_vae = (
            load_bundled_audio_vae(audio_vae_root).cpu().eval()
            if load_audio and audio_vae_root is not None
            else None
        )
        self._video_vae_fp8_linears_enabled = False
        self._video_vae_fp8_attention_enabled = False
        self._video_vae_exact_fusions_enabled = False
        self._video_vae_mlp_spatial_stride = 1
        self._video_vae_attention_kv_spatial_stride = 1
        self._video_vae_temporal_token_overlap: int | None = None
        self._video_vae_cpu_temporal_output_enabled = False
        self._video_vae_temporal_window_dp_enabled = False
        self._video_vae_temporal_window_microbatch_size = 1
        self._video_vae_gpu_rgb24_output_enabled = False
        self._stream_crop_xywh: tuple[int, int, int, int] | None = None
        self._stream_output_uint8: bool = False
        self._stream_max_frames: int | None = None
        self._stream_did_postprocess: bool = False
        self._stream_frame_sink: Callable[[torch.Tensor], None] | None = None
        self._stream_sink_frames_sent: int = 0
        self._stream_deadline: float | None = None
        self._stream_color_fix_fn: Callable[[int, int, torch.device], torch.Tensor] | None = None
        self._temporal_decoder = None
        self.last_video_decode_receipt: dict[str, Any] | None = None
        self.video_vae_fp8_receipt: dict[str, Any] | None = None
        self.video_vae_fp8_attention_receipt: dict[str, Any] | None = None
        self.video_vae_exact_fusions_receipt: dict[str, Any] | None = None
        self.video_vae_sparse_token_receipt: dict[str, Any] | None = None

    def enable_video_vae_cpu_temporal_output(
        self,
        *,
        balanced_across_ranks: bool = False,
    ) -> None:
        """Keep the assembled decoded video on CPU while VAE tiles stay on CUDA."""

        if self._video_vae_cpu_temporal_output_enabled:
            return
        decoder_ref = weakref.ref(self)
        video_parallel_rank = self.video_parallel_rank
        video_parallel_world_size = self.video_parallel_world_size
        retain_full_output = video_parallel_rank == 0 and not balanced_across_ranks

        def decode_temporal_streaming(
            active_vae: Any,
            z: torch.Tensor,
            z_head: torch.Tensor | None,
            z_tail: torch.Tensor | None,
            num_chunks: int,
            pad_tokens: int,
            temporal_cat_dtype: torch.dtype | None,
        ) -> torch.Tensor:
            total_frames, pad_frames, output_frames = (
                active_vae._decode_temporal_output_frame_plan(
                    z, z_head, z_tail, num_chunks, pad_tokens
                )
            )
            if output_frames <= 0:
                raise ValueError(
                    "decode_temporal streaming planned non-positive "
                    f"output_frames={output_frames} total_frames={total_frames} "
                    f"pad_frames={pad_frames}"
                )

            if balanced_across_ranks:
                retained_frame_start, retained_output_frames = (
                    balanced_temporal_frame_shard(
                        output_frames,
                        rank=video_parallel_rank,
                        world_size=video_parallel_world_size,
                    )
                )
            else:
                retained_frame_start = 0
                retained_output_frames = output_frames if retain_full_output else 1

            chunk_dec = active_vae.tokens_chunk_size * active_vae.vae_ratio_t
            split_count = int(active_vae.token_drop > 0) + 1
            decoded = None
            return_frame = None
            decoded_overlap = None
            copy_stream = (
                torch.cuda.Stream(device=z.device)
                if balanced_across_ranks and z.device.type == "cuda"
                else None
            )
            write_pos = 0
            logical_frames = 0
            dropped_frames = 0

            def copy_part_to_host(
                destination: torch.Tensor,
                source: torch.Tensor,
            ) -> None:
                if copy_stream is None:
                    destination.copy_(source.detach().to(device="cpu"))
                    return
                compute_stream = torch.cuda.current_stream(device=source.device)
                with torch.cuda.stream(copy_stream):
                    copy_stream.wait_stream(compute_stream)
                    destination.copy_(source.detach(), non_blocking=True)
                    source.record_stream(copy_stream)

            def write_part(part: torch.Tensor) -> None:
                nonlocal decoded, return_frame, write_pos
                nonlocal logical_frames, dropped_frames
                part_frames = int(part.shape[2])
                if part_frames <= 0:
                    return
                logical_frames += part_frames
                decoder_inst = decoder_ref()
                stream_crop = (
                    decoder_inst._stream_crop_xywh
                    if (decoder_inst is not None and not balanced_across_ranks and retain_full_output)
                    else None
                )
                stream_uint8 = bool(
                    decoder_inst is not None
                    and decoder_inst._stream_output_uint8
                    and not balanced_across_ranks
                    and retain_full_output
                )
                stream_max_frames = (
                    decoder_inst._stream_max_frames
                    if (decoder_inst is not None and not balanced_across_ranks and retain_full_output)
                    else None
                )
                effective_limit = (
                    min(output_frames, stream_max_frames)
                    if stream_max_frames is not None
                    else output_frames
                )
                remaining = effective_limit - write_pos
                copy_frames = min(part_frames, max(0, remaining))
                if copy_frames > 0:
                    if balanced_across_ranks:
                        if decoded is None:
                            output_shape = list(part.shape)
                            output_shape[2] = retained_output_frames
                            decoded = torch.empty(
                                output_shape,
                                dtype=part.dtype,
                                device=torch.device("cpu"),
                                pin_memory=copy_stream is not None,
                            )
                        global_start = write_pos
                        global_stop = write_pos + copy_frames
                        retained_stop = retained_frame_start + retained_output_frames
                        copy_start = max(global_start, retained_frame_start)
                        copy_stop = min(global_stop, retained_stop)
                        if copy_stop > copy_start:
                            part_start = copy_start - global_start
                            part_stop = copy_stop - global_start
                            destination_start = copy_start - retained_frame_start
                            destination_stop = copy_stop - retained_frame_start
                            assert decoded is not None
                            copy_part_to_host(
                                decoded[
                                    :,
                                    :,
                                    destination_start:destination_stop,
                                    :,
                                    :,
                                ],
                                part[:, :, part_start:part_stop],
                            )
                    elif retain_full_output:
                        chunk_dev = part[:, :, :copy_frames].detach()
                        if stream_crop is not None:
                            cx, cy, cw, ch = stream_crop
                            chunk_dev = chunk_dev[:, :, :, cy : cy + ch, cx : cx + cw]
                        if stream_uint8:
                            with torch.autocast(device_type=chunk_dev.device.type, enabled=False):
                                reverted = active_vae.processor.revert_tensor(chunk_dev.float()).clamp(0.0, 1.0)
                                color_fix_fn = (
                                    decoder_inst._stream_color_fix_fn
                                    if (decoder_inst is not None and not balanced_across_ranks)
                                    else None
                                )
                                if color_fix_fn is not None:
                                    lr_chunk = color_fix_fn(
                                        write_pos, write_pos + copy_frames, reverted.device
                                    )
                                    reverted = apply_low_freq_color_fix(reverted, lr_chunk)
                                    del lr_chunk
                                chunk_dev = (
                                    (reverted * 255.0)
                                    .round()
                                    .to(torch.uint8)
                                )
                                del reverted
                            if decoder_inst is not None:
                                decoder_inst._stream_did_postprocess = True
                        frame_sink = (
                            decoder_inst._stream_frame_sink
                            if (decoder_inst is not None and not balanced_across_ranks)
                            else None
                        )
                        if frame_sink is not None:
                            if chunk_dev.dtype != torch.uint8:
                                with torch.autocast(device_type=chunk_dev.device.type, enabled=False):
                                    chunk_dev = (
                                        (chunk_dev.float().clamp(0.0, 1.0) * 255.0)
                                        .round()
                                        .to(torch.uint8)
                                    )
                            # Permute CHW -> HWC on GPU (<1 ms) before D2H so background FFmpeg
                            # overlaps 100% of CPU libx264 encoding with GPU VAE decoding.
                            hwc_cpu = (
                                chunk_dev[0]
                                .permute(1, 2, 3, 0)
                                .contiguous()
                                .to(device=torch.device("cpu"))
                            )
                            del chunk_dev
                            frame_sink(hwc_cpu)
                            if decoder_inst is not None:
                                decoder_inst._stream_sink_frames_sent += copy_frames
                            if decoded is None:
                                decoded = (
                                    hwc_cpu[:1]
                                    .permute(3, 0, 1, 2)
                                    .unsqueeze(0)
                                    .contiguous()
                                )
                            del hwc_cpu
                        else:
                            if decoded is None:
                                output_shape = list(chunk_dev.shape)
                                output_shape[2] = effective_limit
                                decoded = torch.empty(
                                    output_shape,
                                    dtype=chunk_dev.dtype,
                                    device=torch.device("cpu"),
                                )
                            host_part = chunk_dev.to(device=torch.device("cpu"))
                            del chunk_dev
                            decoded[
                                :, :, write_pos : write_pos + copy_frames, :, :
                            ].copy_(host_part)
                            del host_part
                    elif return_frame is None:
                        return_frame = (
                            part[:, :, :1]
                            .detach()
                            .to(device=torch.device("cpu"))
                            .contiguous()
                        )
                    write_pos += copy_frames
                dropped_frames += part_frames - copy_frames

            for chunk_index in range(num_chunks):
                decoder_inst_dl = decoder_ref()
                if (
                    decoder_inst_dl is not None
                    and decoder_inst_dl._stream_deadline is not None
                    and time.monotonic() > decoder_inst_dl._stream_deadline
                ):
                    raise TimeoutError(
                        f"VAE decode chunk {chunk_index}/{num_chunks} exceeded per-video time limit"
                    )
                token_start = chunk_index * active_vae.tokens_chunk_size
                token_end = (
                    token_start
                    + active_vae.tokens_chunk_size
                    + active_vae.token_overlap
                )
                clip_z = z[:, :, token_start:token_end, :, :]
                if chunk_index == 0 and z_head is not None:
                    clip_z = torch.cat([z_head, clip_z], dim=2)
                if chunk_index == num_chunks - 1 and z_tail is not None:
                    clip_z = torch.cat([clip_z, z_tail], dim=2)

                if (video_parallel_world_size == 1 and active_vae.decoder_tiling
                        and not active_vae.stack_tiling):
                    clip_decoded = _decode_tiled_streaming(active_vae, clip_z)
                else:
                    clip_decoded = active_vae._adaptive_decode(clip_z)
                if (
                    temporal_cat_dtype is not None
                    and clip_decoded.dtype != temporal_cat_dtype
                ):
                    clip_decoded = clip_decoded.to(temporal_cat_dtype)
                if clip_decoded.device != z.device:
                    clip_decoded = clip_decoded.to(z.device)

                decoded_tail = None
                if chunk_index == 0 and z_head is not None:
                    write_part(
                        clip_decoded[
                            :,
                            :,
                            active_vae.vae_ratio_t - 1 : active_vae.vae_ratio_t,
                            :,
                            :,
                        ]
                    )
                    clip_decoded = clip_decoded[
                        :, :, active_vae.vae_ratio_t :, :, :
                    ]
                if chunk_index == num_chunks - 1 and z_tail is not None:
                    decoded_tail = clip_decoded[:, :, -1:, :, :]
                    clip_decoded = clip_decoded[
                        :, :, : -active_vae.vae_ratio_t, :, :
                    ]

                for split_index in range(split_count):
                    frame_start = split_index * chunk_dec
                    frame_end = min(
                        frame_start + chunk_dec, int(clip_decoded.shape[2])
                    )
                    clip_chunk = clip_decoded[
                        :, :, frame_start:frame_end, :, :
                    ]
                    clip_chunk = clip_chunk[
                        :, :, active_vae.frame_pre_padding :, :, :
                    ]
                    if split_index == 0:
                        if decoded_overlap is not None:
                            clip_chunk = active_vae.blend(
                                decoded_overlap,
                                clip_chunk,
                                active_vae.frame_overlap,
                                dim=-3,
                            )
                            decoded_overlap = None
                        write_part(clip_chunk)
                    else:
                        decoded_overlap = clip_chunk.contiguous()

                if chunk_index == num_chunks - 1:
                    if decoded_overlap is not None:
                        write_part(decoded_overlap)
                        decoded_overlap = None
                    if decoded_tail is not None:
                        write_part(decoded_tail)
                del clip_chunk, clip_decoded, clip_z

            if copy_stream is not None:
                copy_stream.synchronize()

            if (retain_full_output or balanced_across_ranks) and decoded is None:
                raise RuntimeError(
                    "decode_temporal streaming produced no output tensor"
                )
            if (
                not retain_full_output
                and not balanced_across_ranks
                and return_frame is None
            ):
                raise RuntimeError(
                    "decode_temporal streaming produced no return frame"
                )
            decoder_inst_check = decoder_ref()
            expected_output_frames = output_frames
            expected_dropped_frames = pad_frames
            if (
                decoder_inst_check is not None
                and decoder_inst_check._stream_max_frames is not None
                and not balanced_across_ranks
                and retain_full_output
            ):
                expected_output_frames = min(output_frames, decoder_inst_check._stream_max_frames)
                expected_dropped_frames = total_frames - expected_output_frames
            if (
                logical_frames != total_frames
                or dropped_frames != expected_dropped_frames
                or write_pos != expected_output_frames
            ):
                raise RuntimeError(
                    "decode_temporal streaming frame plan mismatch: "
                    f"logical_frames={logical_frames} total_frames={total_frames} "
                    f"dropped_frames={dropped_frames} pad_frames={pad_frames} "
                    f"write_pos={write_pos} output_frames={output_frames}"
                )
            decoder = decoder_ref()
            if decoder is None:
                raise RuntimeError(
                    "Video VAE temporal-output decoder was released during decode"
                )
            decoder.last_video_decode_receipt = {
                "schema": (
                    BALANCED_LOCAL_TEMPORAL_OUTPUT_SCHEMA
                    if balanced_across_ranks
                    else LOCAL_TEMPORAL_OUTPUT_SCHEMA
                ),
                "video_parallel_rank": video_parallel_rank,
                "video_parallel_world_size": video_parallel_world_size,
                "output_retained_rank0_only": not balanced_across_ranks,
                "full_output_retained": (
                    video_parallel_world_size == 1
                    if balanced_across_ranks
                    else retain_full_output
                ),
                "logical_frames": logical_frames,
                "dropped_frames": dropped_frames,
                "output_frames": output_frames,
                "retained_output_frames": retained_output_frames,
                "async_d2h": copy_stream is not None,
            }
            if balanced_across_ranks:
                decoder.last_video_decode_receipt["retained_frame_start"] = (
                    retained_frame_start
                )
            return (
                decoded
                if (retain_full_output or balanced_across_ranks)
                else return_frame
            )

        self._temporal_decoder = decode_temporal_streaming
        self._video_vae_cpu_temporal_output_enabled = True

    def _decode_base(self, visual):
        hook = getattr(self, "_temporal_decoder", None)
        if hook is None:
            return self.video_vae.decode_base(visual)
        model = self.video_vae.model
        name = "_decode_temporal_streaming"
        # Restore a pre-existing instance override, or expose the class method again.
        previous = vars(model).get(name)
        had_override = name in vars(model)
        setattr(model, name, types.MethodType(hook, model))
        try:
            return self.video_vae.decode_base(visual)
        finally:
            if had_override:
                setattr(model, name, previous)
            else:
                delattr(model, name)

    def decode_video(
        self,
        *,
        video_latents: torch.Tensor,
        device: torch.device,
        offload_after_decode: bool = True,
        crop_xywh: tuple[int, int, int, int] | None = None,
        output_uint8: bool = False,
        max_frames: int | None = None,
        frame_sink: Callable[[torch.Tensor], None] | None = None,
        deadline: float | None = None,
        color_fix_fn: Callable[[int, int, torch.device], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        self.last_video_decode_receipt = None
        self._stream_crop_xywh = crop_xywh
        self._stream_output_uint8 = bool(output_uint8)
        self._stream_max_frames = max_frames
        self._stream_did_postprocess = False
        self._stream_frame_sink = frame_sink
        self._stream_sink_frames_sent = 0
        self._stream_deadline = deadline
        self._stream_color_fix_fn = color_fix_fn
        # Leave the encoder on the host.
        decoder_only = hasattr(self.video_vae, "decoder") and hasattr(
            self.video_vae, "post_quant_conv"
        )
        if device.type == "cuda":
            prepare_video_vae_decoder_fp16_linears(self.video_vae)
            prepare_video_vae_decoder_fast_2d_ops(self.video_vae)
        if decoder_only:
            self.video_vae.decoder.to(device)
            self.video_vae.post_quant_conv.to(device)
            video_vae = self.video_vae.eval()
        else:
            video_vae = self.video_vae.to(device).eval()
        try:
            height, width = (int(v) * video_vae.vae_ratio for v in video_latents.shape[-2:])
            tile_count = len(video_vae.split_tiles(height, True)[0]) * len(video_vae.split_tiles(width, True)[0])
            # An empty tile rank cannot participate in the native variable-shape
            # gather. Decode locally on each rank when the grid is too small.
            local_only = tile_count < self.video_parallel_world_size
            configure_bundled_video_vae_tile_parallel(
                video_vae,
                group=None if local_only else self.video_parallel_group,
                rank=0 if local_only else self.video_parallel_rank,
                world_size=1 if local_only else self.video_parallel_world_size,
            )
            visual = _reverse_normalize(
                video_latents.to(device=device, dtype=torch.float32),
                mean_values=self.video_config["latents_mean"],
                std_values=self.video_config["latents_std"],
            )
            prepare = getattr(video_vae, "prepare_decoder_autocast_weights", None)
            if callable(prepare):
                prepare(torch.float16)
            with (
                torch.inference_mode(),
                _prefer_vae_cudnn_sdpa(device.type == "cuda"),
                _prefer_vae_fp16_accumulation(device.type == "cuda"),
                torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=device.type == "cuda",
                ),
            ):
                frames = self._decode_base(visual)
                if not self._stream_did_postprocess:
                    if frames.device.type == "cpu" and frames.ndim == 5 and frames.shape[2] > 16:
                        # The bundled inverse normalization acts independently per pixel.
                        for part in frames.split(16, dim=2):
                            part.copy_(video_vae.processor.revert_tensor(part))
                    else:
                        frames = video_vae.processor.revert_tensor(frames)
                    if crop_xywh is not None and frames.ndim == 5:
                        cx, cy, cw, ch = crop_xywh
                        frames = frames[:, :, :, cy : cy + ch, cx : cx + cw]
                    if max_frames is not None and frames.ndim == 5:
                        frames = frames[:, :, :max_frames]
                    if color_fix_fn is not None and frames.ndim == 5:
                        n_f = int(frames.shape[2])
                        frames = apply_low_freq_color_fix(
                            frames.clamp(0.0, 1.0), color_fix_fn(0, n_f, frames.device)
                        )
                    if output_uint8:
                        frames = (frames.float().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
            frames = _canonical_video(
                frames,
                batch_size=int(video_latents.shape[0]),
                preserve_dtype=(
                    self._video_vae_gpu_rgb24_output_enabled or bool(output_uint8)
                ),
            ).cpu()
            if frame_sink is not None and self._stream_sink_frames_sent == 0:
                to_send = frames[0]
                if to_send.dtype != torch.uint8:
                    to_send = (to_send.float().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
                frame_sink(to_send.permute(1, 2, 3, 0).contiguous())
                self._stream_sink_frames_sent = int(to_send.shape[1])
            return frames
        finally:
            self._stream_crop_xywh = None
            self._stream_output_uint8 = False
            self._stream_max_frames = None
            self._stream_did_postprocess = False
            self._stream_frame_sink = None
            self._stream_sink_frames_sent = 0
            self._stream_deadline = None
            self._stream_color_fix_fn = None
            if offload_after_decode:
                if decoder_only:
                    self.video_vae.decoder.cpu()
                    self.video_vae.post_quant_conv.cpu()
                else:
                    self.video_vae.cpu()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    def decode_audio(
        self,
        *,
        audio_latents: torch.Tensor,
        device: torch.device,
        offload_after_decode: bool = True,
    ) -> tuple[torch.Tensor, int]:
        if self.audio_vae is None or self.audio_config is None:
            raise RuntimeError("H3 audio VAE decoder is not loaded on this rank")
        audio_vae = self.audio_vae.to(device).eval()
        try:
            audio = _reverse_normalize(
                audio_latents.to(device=device, dtype=torch.float32),
                mean_values=self.audio_config["latents_mean"],
                std_values=self.audio_config["latents_std"],
            )
            with torch.inference_mode():
                waveform = audio_vae.decode(audio)
            if waveform.ndim != 3 or int(waveform.shape[1]) != 1:
                raise ValueError(
                    f"unexpected decoded H3 audio shape {tuple(waveform.shape)}"
                )
            waveform = waveform.permute(1, 0, 2).contiguous().float().cpu()
            return waveform, int(audio_vae.sample_rate)
        finally:
            if offload_after_decode:
                self.audio_vae.cpu()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

def _rgb24_frames(frames: torch.Tensor):
    for frame in frames[0].detach().unbind(1):
        rgb = frame.permute(1, 2, 0).contiguous().cpu().numpy()
        if frames.dtype != torch.uint8:
            rgb = (rgb.clip(0, 1) * 255.0).round().astype("uint8")
        yield memoryview(rgb)


def _ffmpeg_color_flags(color_info: Mapping[str, str] | None) -> tuple[list[str], list[str]]:
    if not color_info:
        return [], []
    cs = str(color_info.get("color_space") or "bt709").lower()
    cp = str(color_info.get("color_primaries") or cs).lower()
    ct = str(color_info.get("color_transfer") or cs).lower()
    cr = str(color_info.get("color_range") or "tv").lower()
    if cs == "bt709":
        matrix = "bt709"
    elif cs in {"bt2020nc", "bt2020c", "bt2020"}:
        matrix = "bt2020"
    else:
        matrix = "bt601"
    range_vf = "full" if cr in {"pc", "full", "jpeg"} else "limited"
    cr_flag = "pc" if range_vf == "full" else "tv"
    vf_args = [
        "-vf",
        (
            f"scale=out_color_matrix={matrix}:out_range={range_vf},"
            f"setparams=colorspace={cs}:color_primaries={cp}:color_trc={ct}:range={range_vf}"
        ),
    ]
    tag_args = [
        "-colorspace", cs,
        "-color_primaries", cp,
        "-color_trc", ct,
        "-color_range", cr_flag,
    ]
    return vf_args, tag_args


def _build_single_pass_ffmpeg_cmd(
    ffmpeg: str,
    *,
    frame_width: int,
    frame_height: int,
    fps: int,
    target_frames: int,
    audio_source: str | Path | None,
    crf: int,
    encoder: str,
    output_path: Path,
    color_info: Mapping[str, str] | None = None,
) -> list[str]:
    command = [
        ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s:v",
        f"{frame_width}x{frame_height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
    ]
    if audio_source is not None:
        command.extend(
            (
                "-i",
                str(audio_source),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-af",
                f"atrim=duration={target_frames / fps}",
            )
        )
    else:
        command.extend(("-map", "0:v:0", "-an"))

    command.extend(("-frames:v", str(target_frames), "-r", str(fps)))
    vf_args, tag_args = _ffmpeg_color_flags(color_info)
    command.extend(vf_args)
    if encoder == "nvenc":
        command.extend(
            (
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p4",
                "-rc",
                "constqp",
                "-qp",
                str(crf),
                "-pix_fmt",
                "yuv420p",
            )
        )
    else:
        command.extend(
            (
                "-c:v",
                "libx264",
                "-threads",
                "6",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "veryfast",
                "-profile:v",
                "high",
                "-crf",
                str(crf),
            )
        )
    command.extend(tag_args)
    command.extend(
        (
            "-video_track_timescale",
            str(fps * 1000),
            "-movflags",
            "+faststart",
            str(output_path),
        )
    )
    return command


def _verify_mp4_decode(ffmpeg: str, mp4_path: Path) -> None:
    verify = subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-xerror",
            "-i",
            str(mp4_path),
            "-map",
            "0:v:0",
            "-f",
            "null",
            "-",
        ],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    if verify.returncode != 0:
        detail = verify.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"H3 MP4 video decode verification failed: {detail}")


class StreamingFFmpegVideoWriter:
    """Atomically stream uint8 HWC frame chunks to FFmpeg on a background thread during GPU decode."""

    def __init__(
        self,
        path: Path,
        *,
        width: int,
        height: int,
        fps: int,
        target_frames: int,
        audio_source: str | Path | None = None,
        crf: int = 12,
        encoder: str = "libx264",
        verify_decode: bool = True,
        queue_size: int = 4,
        color_info: Mapping[str, str] | None = None,
    ) -> None:
        self.path = Path(path).resolve()
        if self.path.suffix.lower() != ".mp4":
            raise ValueError("H3 decoded output path must end in .mp4")
        if min(int(width), int(height)) < 2 or int(target_frames) < 1 or int(fps) <= 0:
            raise ValueError("H3 streaming writer requires positive dimensions, frames, and fps")
        if encoder not in {"libx264", "nvenc"}:
            raise ValueError(f"Unsupported video encoder {encoder!r}; choose 'libx264' or 'nvenc'")
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("ffmpeg is required to save H3 decoded video")
        self._ffmpeg = ffmpeg
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.target_frames = int(target_frames)
        self.audio_source = audio_source
        self.crf = int(crf)
        self.encoder = encoder
        self.verify_decode = bool(verify_decode)
        self.color_info = dict(color_info) if color_info else None
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=max(1, int(queue_size)))
        self._abort = threading.Event()
        self._write_error: BaseException | None = None
        self._frames_queued = 0
        self._published_temp: Path | None = None
        self._errors_file: Any | None = None
        self._process: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None

    def _writer_loop(self) -> None:
        assert self._process is not None and self._process.stdin is not None
        stdin = self._process.stdin
        try:
            with stdin:
                while True:
                    item = self._queue.get()
                    if item is None:
                        break
                    if self._abort.is_set():
                        continue
                    arr = item.numpy() if isinstance(item, torch.Tensor) else item
                    for idx in range(int(arr.shape[0])):
                        stdin.write(memoryview(arr[idx]))
                    del arr, item
        except OSError as error:
            if not isinstance(error, BrokenPipeError) and getattr(error, "errno", None) != 22:
                self._write_error = error
        except BaseException as error:
            self._write_error = error

    def __enter__(self) -> "StreamingFFmpegVideoWriter":
        self.path.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            prefix=f".{self.path.name}.",
            suffix=".mp4",
            dir=self.path.parent,
            delete=False,
        ) as handle:
            self._published_temp = Path(handle.name)
        command = _build_single_pass_ffmpeg_cmd(
            self._ffmpeg,
            frame_width=self.width,
            frame_height=self.height,
            fps=self.fps,
            target_frames=self.target_frames,
            audio_source=self.audio_source,
            crf=self.crf,
            encoder=self.encoder,
            output_path=self._published_temp,
            color_info=self.color_info,
        )
        self._errors_file = tempfile.TemporaryFile()
        try:
            self._process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=self._errors_file,
            )
            self._thread = threading.Thread(
                target=self._writer_loop,
                name="h3vsr-ffmpeg-stream",
                daemon=True,
            )
            self._thread.start()
        except BaseException:
            self._cleanup_on_failure()
            raise
        return self

    def write_hwc_chunk(self, hwc_uint8: torch.Tensor) -> None:
        if self._write_error is not None:
            raise self._write_error
        if (
            hwc_uint8.ndim != 4
            or hwc_uint8.dtype != torch.uint8
            or int(hwc_uint8.shape[1]) != self.height
            or int(hwc_uint8.shape[2]) != self.width
            or int(hwc_uint8.shape[3]) != 3
        ):
            raise ValueError(
                f"Expected HWC uint8 chunk [T, {self.height}, {self.width}, 3], "
                f"got {tuple(hwc_uint8.shape)} ({hwc_uint8.dtype})"
            )
        remaining = self.target_frames - self._frames_queued
        if remaining <= 0:
            return
        chunk = hwc_uint8[:remaining].detach().cpu().contiguous()
        n_frames = int(chunk.shape[0])
        if n_frames <= 0:
            return
        while True:
            if self._write_error is not None:
                raise self._write_error
            if self._process is not None and self._process.poll() is not None and self._queue.full():
                break
            try:
                self._queue.put(chunk, timeout=0.2)
                break
            except queue.Full:
                continue
        self._frames_queued += n_frames

    def _cleanup_on_failure(self) -> None:
        self._abort.set()
        if self._thread is not None and self._thread.is_alive():
            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass
        if self._process is not None and self._process.poll() is None:
            try:
                self._process.terminate()
            except OSError:
                pass
            try:
                self._process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        if self._errors_file is not None:
            self._errors_file.close()
            self._errors_file = None
        if self._published_temp is not None:
            self._published_temp.unlink(missing_ok=True)
            self._published_temp = None

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if exc_type is not None:
            self._cleanup_on_failure()
            return
        try:
            self._queue.put(None)
            if self._thread is not None:
                self._thread.join()
            assert self._process is not None
            returncode = self._process.wait()
            if self._write_error is not None:
                raise self._write_error
            if returncode != 0:
                assert self._errors_file is not None
                self._errors_file.seek(0)
                detail = self._errors_file.read().decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"ffmpeg failed to encode H3 video: {detail}")
            if self._frames_queued != self.target_frames:
                raise RuntimeError(
                    f"Streaming FFmpeg writer received {self._frames_queued} of "
                    f"{self.target_frames} expected frames"
                )
            assert self._published_temp is not None
            if self.verify_decode:
                _verify_mp4_decode(self._ffmpeg, self._published_temp)
            self._published_temp.replace(self.path)
            self._published_temp = None
        finally:
            if self._errors_file is not None:
                self._errors_file.close()
                self._errors_file = None
            if self._published_temp is not None:
                self._published_temp.unlink(missing_ok=True)
                self._published_temp = None


def save_h3_video_mp4_single_pass(
    path: Path,
    *,
    frames: torch.Tensor,
    fps: int,
    published_frames: int | None = None,
    audio_source: str | Path | None = None,
    crf: int = 12,
    encoder: str = "libx264",
    verify_decode: bool = True,
    color_info: Mapping[str, str] | None = None,
) -> Path:
    """Atomically encode RGB frames and mux optional source audio in a single FFmpeg pass."""
    path = path.resolve()
    path.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    if path.suffix.lower() != ".mp4":
        raise ValueError("H3 decoded output path must end in .mp4")
    if frames.ndim != 5 or int(frames.shape[0]) != 1 or int(frames.shape[1]) != 3:
        raise ValueError(f"unexpected H3 output frames shape {tuple(frames.shape)}")
    total_frames = int(frames.shape[2])
    if total_frames < 1 or fps <= 0:
        raise ValueError("H3 video output requires frames and a positive fps")
    target_frames = total_frames if published_frames is None else min(total_frames, int(published_frames))
    if target_frames < 1:
        raise ValueError("published H3 video frame count must be positive")
    if encoder not in {"libx264", "nvenc"}:
        raise ValueError(f"Unsupported video encoder {encoder!r}; choose 'libx264' or 'nvenc'")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to save H3 decoded video")

    frame_height, frame_width = int(frames.shape[-2]), int(frames.shape[-1])
    published_temp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{path.name}.",
            suffix=".mp4",
            dir=path.parent,
            delete=False,
        ) as handle:
            published_temp = Path(handle.name)

        command = _build_single_pass_ffmpeg_cmd(
            ffmpeg,
            frame_width=frame_width,
            frame_height=frame_height,
            fps=fps,
            target_frames=target_frames,
            audio_source=audio_source,
            crf=crf,
            encoder=encoder,
            output_path=published_temp,
            color_info=color_info,
        )

        trimmed = frames[:, :, :target_frames]
        with tempfile.TemporaryFile() as errors:
            with subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=errors,
            ) as process:
                assert process.stdin is not None
                try:
                    with process.stdin:
                        for data in _rgb24_frames(trimmed):
                            process.stdin.write(data)
                except OSError as error:
                    if not isinstance(error, BrokenPipeError) and error.errno != 22:
                        raise
            if process.returncode != 0:
                errors.seek(0)
                detail = errors.read().decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"ffmpeg failed to encode H3 video: {detail}")

        if verify_decode:
            _verify_mp4_decode(ffmpeg, published_temp)

        published_temp.replace(path)
        published_temp = None
    finally:
        if published_temp is not None:
            published_temp.unlink(missing_ok=True)
    return path.resolve(strict=True)


def save_h3_video_mp4(
    path: Path,
    *,
    frames: torch.Tensor,
    fps: int,
    video_filter: str | None = None,
    published_frames: int | None = None,
    crf: int = 12,
    verify_decode: bool = True,
) -> Path:
    """Atomically publish a decodable video-only H3 segment."""

    path = path.resolve()
    path.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    if path.suffix.lower() != ".mp4":
        raise ValueError("H3 decoded output path must end in .mp4")
    if (
        frames.ndim != 5
        or int(frames.shape[0]) != 1
        or int(frames.shape[1]) != 3
    ):
        raise ValueError(f"unexpected H3 output frames shape {tuple(frames.shape)}")
    if int(frames.shape[2]) < 1 or fps <= 0:
        raise ValueError("H3 video output requires frames and a positive fps")
    if video_filter is not None and published_frames is None:
        raise ValueError("filtered H3 video output requires published_frames")
    if published_frames is not None and published_frames < 1:
        raise ValueError("published H3 video frame count must be positive")
    if not 0 <= crf <= 51:
        raise ValueError("H3 video CRF must be in [0, 51]")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to save H3 decoded video")
    with tempfile.TemporaryDirectory(prefix="digitalhuman-h3-video-") as temporary:
        encoded = Path(temporary) / "video.mp4"
        frame_height, frame_width = frames.shape[-2:]
        command = [
            ffmpeg,
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s:v",
            f"{frame_width}x{frame_height}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-an",
        ]
        if video_filter is not None:
            command.extend(("-vf", video_filter))
        if published_frames is not None:
            command.extend(("-frames:v", str(published_frames)))
        command.extend(
            (
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                str(crf),
                "-pix_fmt",
                "yuv420p",
                str(encoded),
            )
        )
        # A file keeps stderr draining while the parent blocks on the rawvideo pipe.
        with tempfile.TemporaryFile() as errors:
            with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                  stderr=errors) as process:
                assert process.stdin is not None
                try:
                    with process.stdin:
                        for data in _rgb24_frames(frames):
                            process.stdin.write(data)
                except OSError as error:
                    # -frames:v may close the reader early (EINVAL on Windows).
                    if not isinstance(error, BrokenPipeError) and error.errno != 22:
                        raise
            if process.returncode != 0:
                errors.seek(0)
                detail = errors.read().decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"ffmpeg failed to encode H3 video: {detail}")
        if verify_decode:
            verify = subprocess.run(
                [
                    ffmpeg,
                    "-v",
                    "error",
                    "-xerror",
                    "-i",
                    str(encoded),
                    "-map",
                    "0:v:0",
                    "-f",
                    "null",
                    "-",
                ],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            if verify.returncode != 0:
                detail = verify.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(
                    f"H3 MP4 video decode verification failed: {detail}"
                )
        published_temp: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix=f".{path.name}.",
                suffix=".part",
                dir=path.parent,
                delete=False,
            ) as handle:
                published_temp = Path(handle.name)
            shutil.copyfile(encoded, published_temp)
            published_temp.replace(path)
        finally:
            if published_temp is not None:
                published_temp.unlink(missing_ok=True)
    return path.resolve(strict=True)

def write_h3_rgb24_shard(
    path: Path,
    *,
    frames: torch.Tensor,
    frame_start: int,
) -> dict[str, Any]:
    """Write one contiguous decoded-frame shard without a giant bytes copy."""

    if frames.ndim != 5 or int(frames.shape[0]) != 1 or int(frames.shape[1]) != 3:
        raise ValueError(f"unexpected H3 output frames shape {tuple(frames.shape)}")
    if frame_start < 0:
        raise ValueError("H3 RGB24 shard frame start must be non-negative")
    path = path.resolve()
    path.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    video = frames[0].permute(1, 2, 3, 0).detach().cpu().contiguous().numpy()
    if frames.dtype != torch.uint8:
        video = (video.clip(0, 1) * 255.0).round().astype("uint8")
    frame_count, frame_height, frame_width = video.shape[:3]
    with path.open("wb") as handle:
        video.tofile(handle)
    return {
        "path": str(path.resolve(strict=True)),
        "frame_start": int(frame_start),
        "frame_count": int(frame_count),
        "frame_width": int(frame_width),
        "frame_height": int(frame_height),
        "rgb24_bytes": int(video.nbytes),
    }

def save_h3_video_mp4_from_rgb24_shards(
    path: Path,
    *,
    shards: Sequence[Mapping[str, Any]],
    fps: int,
    video_filter: str | None = None,
    published_frames: int | None = None,
    crf: int = 12,
    verify_decode: bool = True,
) -> Path:
    """Encode ordered RGB24 shard files with the canonical H3 video settings."""

    path = path.resolve()
    path.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    if path.suffix.lower() != ".mp4":
        raise ValueError("H3 decoded output path must end in .mp4")
    if not shards or fps <= 0:
        raise ValueError("H3 sharded video output requires frames and a positive fps")
    if video_filter is not None and published_frames is None:
        raise ValueError("filtered H3 video output requires published_frames")
    if published_frames is not None and published_frames < 1:
        raise ValueError("published H3 video frame count must be positive")
    if not 0 <= crf <= 51:
        raise ValueError("H3 video CRF must be in [0, 51]")

    ordered = sorted(shards, key=lambda item: int(item["frame_start"]))
    frame_width = int(ordered[0]["frame_width"])
    frame_height = int(ordered[0]["frame_height"])
    next_frame = 0
    shard_paths: list[Path] = []
    for shard in ordered:
        frame_start = int(shard["frame_start"])
        frame_count = int(shard["frame_count"])
        if frame_start != next_frame:
            raise RuntimeError("H3 RGB24 frame shards are not contiguous")
        if (
            int(shard["frame_width"]) != frame_width
            or int(shard["frame_height"]) != frame_height
        ):
            raise RuntimeError("H3 RGB24 frame shard geometry differs")
        expected_bytes = frame_count * frame_width * frame_height * 3
        shard_path = Path(str(shard["path"])).resolve(strict=True)
        if int(shard["rgb24_bytes"]) != expected_bytes:
            raise RuntimeError("H3 RGB24 frame shard byte count differs")
        if shard_path.stat().st_size != expected_bytes:
            raise RuntimeError("H3 RGB24 frame shard file size differs")
        shard_paths.append(shard_path)
        next_frame += frame_count
    if next_frame < 1:
        raise ValueError("H3 sharded video output cannot be empty")

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to save H3 decoded video")
    with tempfile.TemporaryDirectory(prefix="digitalhuman-h3-video-") as temporary:
        encoded = Path(temporary) / "video.mp4"
        command = [
            ffmpeg,
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s:v",
            f"{frame_width}x{frame_height}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-an",
        ]
        if video_filter is not None:
            command.extend(("-vf", video_filter))
        if published_frames is not None:
            command.extend(("-frames:v", str(published_frames)))
        command.extend(
            (
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                str(crf),
                "-pix_fmt",
                "yuv420p",
                str(encoded),
            )
        )
        with tempfile.TemporaryFile() as stderr_file:
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=stderr_file,
            )
            assert process.stdin is not None
            try:
                for shard_path in shard_paths:
                    with shard_path.open("rb") as handle:
                        shutil.copyfileobj(
                            handle,
                            process.stdin,
                            length=16 * 1024 * 1024,
                        )
                process.stdin.close()
                returncode = process.wait()
            except BaseException:
                process.kill()
                process.wait()
                raise
            stderr_file.seek(0)
            stderr = stderr_file.read()
        if returncode != 0:
            detail = stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg failed to encode H3 video: {detail}")
        if verify_decode:
            verify = subprocess.run(
                [
                    ffmpeg,
                    "-v",
                    "error",
                    "-xerror",
                    "-i",
                    str(encoded),
                    "-map",
                    "0:v:0",
                    "-f",
                    "null",
                    "-",
                ],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            if verify.returncode != 0:
                detail = verify.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(
                    f"H3 MP4 video decode verification failed: {detail}"
                )
        published_temp: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix=f".{path.name}.",
                suffix=".part",
                dir=path.parent,
                delete=False,
            ) as handle:
                published_temp = Path(handle.name)
            shutil.copyfile(encoded, published_temp)
            published_temp.replace(path)
        finally:
            if published_temp is not None:
                published_temp.unlink(missing_ok=True)
    return path.resolve(strict=True)

def save_h3_mp4(
    path: Path,
    *,
    frames: torch.Tensor,
    audio: torch.Tensor,
    fps: int,
    sample_rate: int,
    lossless_audio_path: Path | None = None,
) -> Path:
    """Publish one decodable MP4 and, when requested, decoded float WAV audio."""

    path = path.resolve()
    path.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    if path.suffix.lower() != ".mp4":
        raise ValueError("H3 decoded output path must end in .mp4")
    lossless_audio = None
    if lossless_audio_path is not None:
        lossless_audio = lossless_audio_path.expanduser().resolve()
        if (
            lossless_audio.suffix.lower() != ".wav"
            or lossless_audio.parent != path.parent
        ):
            raise ValueError(
                "H3 lossless audio sidecar must be a WAV beside the decoded MP4"
            )
    if frames.ndim != 5 or int(frames.shape[0]) != 1 or int(frames.shape[1]) != 3:
        raise ValueError(f"unexpected H3 output frames shape {tuple(frames.shape)}")
    if audio.ndim != 3 or int(audio.shape[0]) != 1 or int(audio.shape[1]) not in {1, 2}:
        raise ValueError(f"unexpected H3 output audio shape {tuple(audio.shape)}")
    if int(frames.shape[2]) < 1 or int(audio.shape[2]) < 1:
        raise ValueError("H3 decoded output cannot contain empty video or audio")
    if fps <= 0 or sample_rate <= 0:
        raise ValueError("H3 output fps and sample rate must be positive")
    video = frames[0].permute(1, 2, 3, 0).detach().clamp(0, 1).cpu().numpy()
    video = (video * 255.0).round().astype("uint8")
    waveform = audio[0].detach().float().transpose(0, 1).cpu().numpy()
    if not waveform.any():
        raise RuntimeError("H3 decoded audio is exactly silent")
    wavfile = importlib.import_module("scipy.io.wavfile")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to save H3 decoded video")
    with tempfile.TemporaryDirectory(prefix="digitalhuman-h3-output-") as temporary:
        root = Path(temporary)
        silent = root / "video.mp4"
        wav = root / "audio.wav"
        muxed = root / "audio_video.mp4"
        frame_height, frame_width = video.shape[1:3]
        encode = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s:v",
                f"{frame_width}x{frame_height}",
                "-r",
                str(fps),
                "-i",
                "pipe:0",
                "-an",
                "-c:v",
                "libx264",
                "-crf",
                "12",
                "-pix_fmt",
                "yuv420p",
                str(silent),
            ],
            input=video.tobytes(),
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        if encode.returncode != 0:
            detail = encode.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg failed to encode H3 video: {detail}")
        # Preserve the existing mux behavior while allowing quality evaluation
        # to retain the original decoded float samples before AAC encoding.
        wavfile.write(wav, sample_rate, waveform.clip(-1, 1))
        mux = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(silent),
                "-i",
                str(wav),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-ar",
                str(sample_rate),
                "-ac",
                str(waveform.shape[1]),
                "-shortest",
                "-movflags",
                "+faststart",
                str(muxed),
            ],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        if mux.returncode != 0:
            detail = mux.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg failed to mux H3 audio/video: {detail}")
        verify = subprocess.run(
            [
                ffmpeg,
                "-v",
                "error",
                "-xerror",
                "-i",
                str(muxed),
                "-map",
                "0:v:0",
                "-map",
                "0:a:0",
                "-f",
                "null",
                "-",
            ],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        if verify.returncode != 0:
            detail = verify.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"H3 MP4 video/audio decode verification failed: {detail}"
            )
        published_temp: Path | None = None
        lossless_temp: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                prefix=f".{path.name}.",
                suffix=".part",
                dir=path.parent,
                delete=False,
            ) as handle:
                published_temp = Path(handle.name)
            shutil.copyfile(muxed, published_temp)
            if lossless_audio is not None:
                with tempfile.NamedTemporaryFile(
                    prefix=f".{lossless_audio.name}.",
                    suffix=".wav",
                    dir=path.parent,
                    delete=False,
                ) as handle:
                    lossless_temp = Path(handle.name)
                wavfile.write(lossless_temp, sample_rate, waveform)
                lossless_temp.replace(lossless_audio)
            published_temp.replace(path)
        finally:
            if published_temp is not None:
                published_temp.unlink(missing_ok=True)
            if lossless_temp is not None:
                lossless_temp.unlink(missing_ok=True)
    return path.resolve(strict=True)
