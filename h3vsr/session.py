"""Persistent single-GPU RefVSR inference session for zero-reload production serving."""

from __future__ import annotations

from contextlib import ExitStack
import gc
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
from typing import Any, Callable

import torch

from digitalhuman_h3.codec import H3OnlineCodec
from digitalhuman_h3.distributed import ParallelContext, use_parallel_context
from digitalhuman_h3.model.architecture import MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT
from digitalhuman_h3.model.output import (
    prepare_video_vae_decoder_fast_2d_ops,
    prepare_video_vae_decoder_fp16_linears,
)
from digitalhuman_h3.model.pipeline import MiniMaxH3NativePipeline

from .conditioning import decode_output, encode_conditions
from .engine import denoise_latents, upscale_latents
from .media import PreparedMedia, prepare_media
from .monitoring import InferenceMonitor, default_monitor_paths
from .offload import (
    DiTBlockOffloader,
    InferenceTimeoutError,
    attach_dit_block_offloader,
    windows_vram_budget,
)
from .pipeline import free_cached_memory, select_attention_head_groups
from .prompt_cache import DEFAULT_PROMPT_CACHE_FILENAME, load_prompt_embeds
from .weights import load_weights


class RefVSRSession:
    """Keep DiT (with FP32-merged LoRA), VAEs, upsampler, and prompt embeddings resident in host RAM.

    Designed for single-GPU (24 GiB) + high-RAM (128 GiB) serving:
    - Eliminates ~65s of disk/safetensors reload per video.
    - Leaves GPU idle (~0 GiB allocated) between jobs and frees GPU resident
      non-block DiT modules before VAE encode/upscale/decode.
    - Enforces Windows VRAM allocator cap, Ping-Pong offload slots, adaptive
      head-grouped exact full-context attention (supporting up to 1080p->4K),
      and per-sequence-length activation re-calibration.
    """

    def __init__(
        self,
        *,
        model_root: Path,
        weights_dir: Path,
        prompt_embeds_path: Path | None = None,
        device: str | torch.device = "cuda:0",
        vram_reserve_gb: float = 3.0,
        prefetch_blocks: int = 1,
        eager_load: bool = True,
        log_fn: Callable[[str], None] | None = None,
    ) -> None:
        self.model_root = Path(model_root).expanduser().resolve()
        if self.model_root.name == "Ref2VA":
            self.model_root = self.model_root.parent
        self.weights_dir = Path(weights_dir).expanduser().resolve()
        self.prompt_embeds_path = (
            Path(prompt_embeds_path).expanduser().resolve()
            if prompt_embeds_path is not None
            else (self.weights_dir / DEFAULT_PROMPT_CACHE_FILENAME).resolve()
        )
        self.device = torch.device(device)
        self.vram_reserve_gb = float(vram_reserve_gb)
        self.prefetch_blocks = int(prefetch_blocks)
        self._log = log_fn or (lambda msg: print(msg, flush=True))

        self._infer_lock = threading.Lock()
        self._loaded = False
        self._load_elapsed_sec: float = 0.0

        self.context = ParallelContext()
        self.preloaded_prompt: tuple[torch.Tensor, torch.Tensor, dict[str, Any]] | None = None
        self.refined_prompt_embeds: torch.Tensor | None = None
        self.video_vae: Any | None = None
        self.video_config: dict[str, Any] | None = None
        self.audio_vae: Any | None = None
        self.audio_config: dict[str, Any] | None = None
        self.upscaler_state: dict[str, torch.Tensor] | None = None
        self.transformer: Any | None = None
        self.offloader: DiTBlockOffloader | None = None

        if eager_load:
            self.load()

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def load_elapsed_sec(self) -> float:
        return self._load_elapsed_sec

    def _move_dit_non_block_modules(self, target_device: torch.device) -> None:
        if self.transformer is None:
            return
        for name, child in self.transformer.named_children():
            if name != "blocks":
                child.to(target_device)

    def load(self) -> None:
        with self._infer_lock:
            if self._loaded:
                return
            if self.device.type == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA GPU is required for RefVSRSession.")
            t0 = time.perf_counter()
            if self.device.type == "cuda":
                torch.cuda.set_device(self.device)

            self._log(f"[RefVSRSession] Loading cached prompt embeddings from {self.prompt_embeds_path}")
            self.preloaded_prompt = load_prompt_embeds(self.prompt_embeds_path)

            self._log(f"[RefVSRSession] Loading Video/Audio VAEs on CPU from {self.model_root}")
            codec = H3OnlineCodec(
                self.model_root,
                "ref2va",
                torch.device("cpu"),
                video_parallel_group=None,
                video_parallel_rank=0,
                video_parallel_world_size=1,
                load_audio=True,
            )
            self.video_vae = codec.video_vae
            self.video_config = codec.video_config
            self.audio_vae = codec.audio_vae
            self.audio_config = codec.audio_config
            if self.device.type == "cuda":
                prepare_video_vae_decoder_fp16_linears(self.video_vae)
                prepare_video_vae_decoder_fast_2d_ops(self.video_vae)
            del codec

            self._log(f"[RefVSRSession] Loading adapter and latent upsampler from {self.weights_dir}")
            weights = load_weights(self.weights_dir)
            self.upscaler_state = weights.upscaler_state

            self._log("[RefVSRSession] Loading H3 DiT backbone on CPU and FP32-merging RAW LoRA")
            with use_parallel_context(self.context):
                pipe = MiniMaxH3NativePipeline(
                    model_root=self.model_root,
                    variant="ref2va",
                    device=self.device,
                    parallel_context=self.context,
                    rank=0,
                    world_size=1,
                    defer_transformer=True,
                    defer_text_encoder=True,
                    load_tokenizer=False,
                )
                transformer = pipe.load_transformer(
                    device=torch.device("cpu"),
                    on_shard_progress=lambda i, n, name: self._log(
                        f"  DiT shard [{i}/{n}] {name}"
                    ),
                    lora_state=weights.generator_state,
                )
                weights.apply_generator(transformer, merge=True)
                del weights, pipe

            self.transformer = transformer
            self.offloader = attach_dit_block_offloader(
                transformer,
                device=self.device,
                prefetch_blocks=self.prefetch_blocks,
                vram_reserve_gb=self.vram_reserve_gb,
                allocator_capped=(os.name == "nt" and self.device.type == "cuda"),
            )
            # Pre-refine the fixed cached prompt once so every request skips token_refiner.
            with torch.inference_mode(), use_parallel_context(self.context):
                text_hidden, _, _ = self.preloaded_prompt
                cu = torch.tensor([0, int(text_hidden.shape[0])], device=self.device, dtype=torch.int32)
                self.refined_prompt_embeds = (
                    self.transformer.refine_prompt_embeds(text_hidden, cu, device=self.device)
                    .detach()
                    .cpu()
                )
                del cu
            # Keep GPU completely free while idle between requests.
            self._move_dit_non_block_modules(torch.device("cpu"))
            free_cached_memory()

            self._load_elapsed_sec = time.perf_counter() - t0
            self._loaded = True
            self._log(f"[RefVSRSession] Ready in {self._load_elapsed_sec:.2f}s (models resident in host RAM)")

    def close(self) -> None:
        with self._infer_lock:
            if self.offloader is not None:
                self.offloader.release()
                self.offloader = None
            self.transformer = None
            self.video_vae = None
            self.video_config = None
            self.audio_vae = None
            self.audio_config = None
            self.upscaler_state = None
            self.preloaded_prompt = None
            self.refined_prompt_embeds = None
            self._loaded = False
            free_cached_memory()

    def restore_video(
        self,
        input_path: str | Path,
        output_path: str | Path,
        *,
        scale: int = 2,
        steps: int = 2,
        sigma: float = 0.5,
        seed: int = 42,
        size: tuple[int, int] | None = None,
        encoder: str = "libx264",
        tight_align: bool = False,
        color_fix: bool = True,
        work_dir: Path | None = None,
        metrics_path: Path | None = None,
        log_path: Path | None = None,
        stage_callback: Callable[[str, str], None] | None = None,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        """Run one full-clip lossless restoration job reusing resident CPU models."""
        if not self._loaded:
            self.load()

        input_resolved = Path(input_path).expanduser().resolve(strict=True)
        output_resolved = Path(output_path).expanduser().resolve()
        if output_resolved.exists():
            raise FileExistsError(f"Output already exists: {output_resolved}")
        if output_resolved.suffix.lower() != ".mp4":
            raise ValueError("Output path must end with .mp4")
        if scale not in (2, 3, 4):
            raise ValueError("scale must be 2, 3, or 4")
        if steps not in (1, 2):
            raise ValueError("steps must be 1 or 2")
        if not 0.0 < sigma <= 1.0:
            raise ValueError("sigma must be in (0, 1]")
        if encoder not in ("libx264", "nvenc"):
            raise ValueError("encoder must be 'libx264' or 'nvenc'")

        def notify(stage: str, detail: str) -> None:
            if stage_callback is not None:
                try:
                    stage_callback(stage, detail)
                except Exception:
                    pass

        default_metrics, default_log = default_monitor_paths(output_resolved)
        monitor = InferenceMonitor(
            device=self.device,
            metrics_path=metrics_path or default_metrics,
            log_path=log_path or default_log,
            enabled=True,
        )

        with self._infer_lock:
            assert self.transformer is not None
            assert self.offloader is not None
            assert self.video_vae is not None and self.video_config is not None
            assert self.audio_vae is not None and self.audio_config is not None
            assert self.upscaler_state is not None
            assert self.preloaded_prompt is not None

            if self.device.type == "cuda":
                torch.cuda.set_device(self.device)

            deadline = (
                (time.monotonic() + float(timeout_sec))
                if (timeout_sec is not None and float(timeout_sec) > 0.0)
                else None
            )

            def check_deadline(stage_name: str) -> None:
                if deadline is not None and time.monotonic() > deadline:
                    raise InferenceTimeoutError(
                        f"Exceeded per-video timeout ({timeout_sec:.0f}s) before/during {stage_name}"
                    )

            try:
                monitor.start()
                monitor.set_metadata("input", str(input_resolved))
                monitor.set_metadata("output", str(output_resolved))
                monitor.set_metadata("model_root", str(self.model_root))
                monitor.set_metadata("weights", str(self.weights_dir))
                monitor.set_metadata("scale", int(scale))
                monitor.set_metadata("steps", int(steps))
                monitor.set_metadata("sigma", float(sigma))
                monitor.set_metadata("seed", int(seed))
                monitor.set_metadata("encoder", encoder)
                monitor.set_metadata("tight_align", bool(tight_align))
                monitor.set_metadata("color_fix", bool(color_fix))
                monitor.set_metadata("persistent_session", True)
                monitor.set_metadata("timeout_sec", None if timeout_sec is None else float(timeout_sec))
                monitor.set_metadata("prompt_source", str(self.prompt_embeds_path))

                with ExitStack() as stack, use_parallel_context(self.context):
                    cap = None
                    if os.name == "nt" and self.device.type == "cuda":
                        cap = stack.enter_context(
                            windows_vram_budget(self.device, self.vram_reserve_gb)
                        )
                        monitor.set_metadata("allocator_limit_gib", round(cap / (1 << 30), 3))
                        monitor.log(f"Windows CUDA allocator limit: {cap / (1 << 30):.2f} GiB")

                    stack.enter_context(torch.inference_mode())

                    notify("prepare_media", "Preparing source video and audio")
                    with monitor.stage("prepare_media", "Preparing source video and audio"):
                        if work_dir is not None:
                            work_dir.mkdir(parents=True, exist_ok=True)
                        temp_dir = stack.enter_context(
                            TemporaryDirectory(prefix="h3vsr-job-", dir=work_dir)
                        )
                        prepare_media(
                            input_resolved,
                            work_dir=Path(temp_dir),
                            scale=scale,
                            output_wh=size,
                            tight_align=bool(tight_align),
                        )
                        media = PreparedMedia.load(Path(temp_dir))

                    monitor.set_metadata("source_wh", list(media.source_wh))
                    monitor.set_metadata("output_wh", list(media.output_wh))
                    monitor.set_metadata("frame_count", int(media.frame_count))
                    monitor.set_metadata("has_audio", bool(media.has_audio))
                    monitor.set_metadata("color_info", getattr(media, "color_info", None))

                    geom = media.geometry
                    target = tuple(
                        geom[key] for key in ("video_latent_t", "video_latent_h", "video_latent_w")
                    )
                    t, h, w = target
                    video_tokens = t * (h // 2) * (w // 2)
                    head_groups = 1
                    if cap is not None:
                        head_groups = select_attention_head_groups(video_tokens, cap)

                    check_deadline("encode_conditions")
                    notify("encode_conditions", "Encoding source video and audio conditions")
                    with monitor.stage("encode_conditions", "Encoding source video and audio conditions"):
                        shared = encode_conditions(
                            self.model_root,
                            media,
                            prompt=None,
                            reference_images=[],
                            hd_reference=None,
                            device=self.device,
                            seed=seed,
                            context=self.context,
                            monitor=monitor,
                            video_vae=self.video_vae,
                            video_config=self.video_config,
                            audio_vae=self.audio_vae,
                            audio_config=self.audio_config,
                            preloaded_prompt=self.preloaded_prompt,
                        )
                        if self.refined_prompt_embeds is not None:
                            shared["refined_prompt_embeds"] = self.refined_prompt_embeds
                        free_cached_memory()

                    tokens = video_tokens + sum(
                        len(shared[k]) for k in ("condition_rows", "audio_rows", "text_hidden")
                    )
                    alignment = MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT
                    tokens = (tokens + alignment - 1) // alignment * alignment
                    monitor.set_metadata("packed_tokens", tokens)
                    monitor.set_metadata("latent_thw", list(target))
                    if cap is not None:
                        head_groups = select_attention_head_groups(tokens, cap)
                        monitor.set_metadata("attention_head_groups", head_groups)
                        monitor.set_metadata(
                            "bf16_reduced_precision_reduction",
                            bool(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction),
                        )

                    check_deadline("upscale_latents")
                    notify("upscale_latents", "Upscaling full video latent")
                    with monitor.stage("upscale_latents", "Upscaling full video latent"):
                        clean = upscale_latents(
                            shared.pop("lr_native"),
                            target,
                            self.upscaler_state,
                            self.video_config,
                            self.device,
                        )
                        free_cached_memory()

                    def on_step_complete(step: int, total_steps: int, elapsed_sec: float) -> None:
                        monitor.record_step_time(step, elapsed_sec)
                        notify(f"denoise_step_{step}", f"Completed Euler step {step}/{total_steps}")
                        monitor.log(f"Euler step {step}/{total_steps} finished in {elapsed_sec:.2f}s")

                    check_deadline("denoise_latents")
                    notify("denoise_latents", f"Running full-clip DiT denoising ({steps} steps)")
                    with monitor.stage("denoise_latents", "Running full-clip DiT denoising"):
                        self.transformer._inference_attention_head_groups = head_groups
                        self.offloader.reset_run_stats()
                        self.offloader.before_peak_reset = monitor.capture_cuda_peaks
                        self.offloader._deadline = deadline
                        self._move_dit_non_block_modules(self.device)
                        try:
                            result = denoise_latents(
                                self.transformer,
                                clean,
                                shared,
                                geom,
                                self.device,
                                self.context,
                                sigma=sigma,
                                steps=steps,
                                seed=seed,
                                on_step_complete=on_step_complete,
                            )
                        finally:
                            self.offloader._deadline = None
                            self.offloader.before_peak_reset = None
                            monitor.set_metadata("dit_offload", self.offloader.stats())
                            self._move_dit_non_block_modules(torch.device("cpu"))
                            del clean, shared
                            free_cached_memory()

                    check_deadline("decode_and_mux")
                    notify("decode_and_mux", "Decoding full sequence and encoding MP4")
                    with monitor.stage("decode_and_mux", "Decoding full sequence and encoding MP4"):
                        output_resolved.parent.mkdir(parents=True, exist_ok=True)
                        decode_output(
                            self.model_root,
                            result,
                            media,
                            output_resolved,
                            device=self.device,
                            context=self.context,
                            video_vae=self.video_vae,
                            video_config=self.video_config,
                            encoder=encoder,
                            deadline=deadline,
                            color_fix=bool(color_fix),
                        )
                        del result
                        free_cached_memory()

                    report = monitor.finish()
                    notify("succeeded", f"Saved {output_resolved.name}")
                    return report
            except (InferenceTimeoutError, TimeoutError) as exc:
                output_resolved.unlink(missing_ok=True)
                monitor.finish_with_error("timeout", str(exc))
                notify("timeout", str(exc))
                if not isinstance(exc, InferenceTimeoutError):
                    raise InferenceTimeoutError(str(exc)) from exc
                raise
            except BaseException as exc:
                output_resolved.unlink(missing_ok=True)
                if isinstance(exc, Exception):
                    monitor.finish_with_error("failed", f"{type(exc).__name__}: {exc}")
                    notify("failed", f"{type(exc).__name__}: {exc}")
                raise
            finally:
                if self.offloader is not None:
                    self.offloader._deadline = None
                self._move_dit_non_block_modules(torch.device("cpu"))
                monitor.close()
                gc.collect()
                if self.device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
