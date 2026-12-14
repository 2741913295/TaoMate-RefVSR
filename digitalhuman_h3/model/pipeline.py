# SPDX-License-Identifier: Apache-2.0
# Modified for the TaoMate H3-VSR inference release.
"""Native H3 inference pipeline for prompts, transform loading and full-sequence decoding."""
from __future__ import annotations

import gc
import contextlib
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from digitalhuman_h3.distributed import ParallelContext, use_parallel_context
from .components import partition_root, read_component_config, load_bundled_video_vae
from .dit import MiniMaxH3DiT
from .output import H3LatentDecoder, save_h3_mp4, save_h3_video_mp4, save_h3_video_mp4_from_rgb24_shards, write_h3_rgb24_shard
from ..video_vae_receipt import build_parallel_video_vae_temporal_output_receipt
from .presentation import minimax_h3_multi_image_presentation, minimax_h3_text_only_ids
from .text_encoder import MiniMaxH3TextEncoder, load_minimax_h3_text_weights
from .weight_loading import load_minimax_h3_dit_weights


class MiniMaxH3NativePipeline:
    def __init__(
        self,
        *,
        model_root: str | Path,
        variant: str,
        device: torch.device,
        parallel_context: ParallelContext,
        rank: int,
        world_size: int,
        defer_transformer: bool = False,
        defer_text_encoder: bool = False,
        load_tokenizer: bool = True,
        transformer_load_w8a8_policy: str | None = None,
    ) -> None:
        if variant not in {"fl2va", "ref2va"}:
            raise ValueError("variant must be fl2va or ref2va")
        self.model_root = Path(model_root).resolve(strict=True)
        self.partition_root = partition_root(self.model_root, variant)
        self.variant = variant
        self.device = device
        self.parallel_context = parallel_context
        self.rank = rank
        self.world_size = world_size
        self.transformer_load_w8a8_policy = transformer_load_w8a8_policy
        self.tokenizer = self._load_tokenizer() if load_tokenizer else None
        self.processor = self._load_processor() if load_tokenizer else None
        with use_parallel_context(parallel_context):
            self.text_encoder: MiniMaxH3TextEncoder | None = None
            self.text_weight_receipt: Any | None = None
            if not defer_text_encoder:
                self.load_text_encoder()
            self.transformer: MiniMaxH3DiT | None = None
            self.dit_weight_receipt: Any | None = None
            if not defer_transformer:
                self.load_transformer()
        if self.text_encoder is not None:
            self.text_encoder.eval()
        if self.transformer is not None:
            self.transformer.eval()
        self.video_vae: Any | None = None
        self.video_config: dict[str, Any] | None = None
        self.audio_vae: Any | None = None
        self.output_decoder: H3LatentDecoder | None = None
        self._output_decoder_lock = threading.Lock()
        self.last_video_decode_receipt: dict[str, Any] | None = None
        self._component_timer: Any | None = None
        self._video_vae_inference = {
            "fp8_linears": False,
            "fp8_attention": False,
            "exact_fusions": False,
            "batched_tiles": False,
            "balanced_cpu_output": False,
            "temporal_window_dp": False,
            "temporal_window_microbatch_size": 1,
            "gpu_rgb24_output": False,
            "keep_on_device_after_decode": False,
            "decoder_tile_size": None,
            "decoder_tile_overlap": None,
        }

    def load_transformer(
        self,
        *,
        device: torch.device | str | None = None,
        on_shard_progress: Any | None = None,
        lora_state: Any | None = None,
        num_workers: int | None = None,
    ) -> MiniMaxH3DiT:
        """Materialize the DiT on GPU or CPU (for block-level CPU offload)."""

        target_device = self.device if device is None else torch.device(device)
        if self.transformer is None:
            with use_parallel_context(self.parallel_context):
                transformer = MiniMaxH3DiT.allocate(
                    target_device,
                    parallel_context=self.parallel_context,
                    load_time_w8a8_policy=self.transformer_load_w8a8_policy,
                )
                receipt = load_minimax_h3_dit_weights(
                    transformer,
                    self.partition_root / "transformer",
                    on_shard_progress=on_shard_progress,
                    lora_state=lora_state,
                    num_workers=num_workers,
                )
            transformer.eval()
            self.transformer = transformer
            self.dit_weight_receipt = receipt
        return self.transformer

    def load_text_encoder(self) -> MiniMaxH3TextEncoder:
        if self.tokenizer is None:
            self.tokenizer = self._load_tokenizer()
        if self.processor is None:
            self.processor = self._load_processor()
        if self.text_encoder is None:
            with use_parallel_context(self.parallel_context):
                self.text_encoder = MiniMaxH3TextEncoder.allocate(
                    self.partition_root / "text_encoder",
                    device=self.device,
                    context=self.parallel_context,
                )
                self.text_weight_receipt = load_minimax_h3_text_weights(
                    self.text_encoder, self.partition_root / "text_encoder"
                )
            self.text_encoder.eval()
        return self.text_encoder

    def _load_tokenizer(self) -> Any:
        transformers = __import__("transformers", fromlist=["AutoTokenizer"])
        return transformers.AutoTokenizer.from_pretrained(
            str(self.partition_root / "tokenizer"), local_files_only=True
        )

    def _load_processor(self) -> Any:
        transformers = __import__("transformers", fromlist=["AutoProcessor"])
        return transformers.AutoProcessor.from_pretrained(
            str(self.partition_root / "processor"), local_files_only=True
        )

    def _move_text_encoder(self, device: torch.device | str) -> None:
        if self.text_encoder is None:
            raise RuntimeError("native H3 text encoder was released")
        if self.text_encoder.device != torch.device(device):
            self.text_encoder.to(device)

    def _encode_text(
        self,
        *,
        prompt: str,
        images: Sequence[Any],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._move_text_encoder(self.device)
        if not images:
            ids = minimax_h3_text_only_ids(self.tokenizer, prompt)
            tags = torch.ones(int(ids.shape[0]), dtype=torch.long)
            hidden = self.text_encoder.encode_ids(ids)
            return hidden, tags
        vision = self.processor.image_processor(images=list(images), return_tensors="pt")
        pixel_values = vision["pixel_values"]
        image_grid_thw = vision["image_grid_thw"]
        merge = int(self.processor.image_processor.merge_size) ** 2
        counts = [int(row.prod().item()) // merge for row in image_grid_thw]
        ids, tags = minimax_h3_multi_image_presentation(
            self.tokenizer, prompt=prompt, image_token_counts=counts
        )
        hidden = self.text_encoder.encode_ids(
            ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
        )
        return hidden, tags

    def _offload_text(self) -> None:
        if self.text_encoder is None or self.text_encoder.device.type == "cpu":
            return
        self.text_encoder.to("cpu")
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _collective_decode_error(self, error: str | None) -> str | None:
        if self.world_size == 1:
            return error
        errors: list[Any] = [None] * self.world_size
        torch.distributed.all_gather_object(errors, error)
        return next((str(item) for item in errors if item is not None), None)

    def attach_video_vae(self, video_vae: Any, video_config: dict[str, Any]) -> None:
        """Reuse an already-loaded CPU-resident Video VAE instead of reading it from disk again."""
        self.video_vae = video_vae
        self.video_config = video_config

    def _load_output_decoder(self, *, load_audio: bool | None = None) -> H3LatentDecoder:
        need_audio = (self.rank == 0) if load_audio is None else (load_audio and self.rank == 0)
        with self._output_decoder_lock:
            if self.output_decoder is None:
                self.output_decoder = H3LatentDecoder(
                    video_vae_root=self.partition_root / "video_vae",
                    audio_vae_root=self.partition_root / "audio_vae",
                    video_parallel_group=(
                        torch.distributed.group.WORLD
                        if self.world_size > 1
                        else None
                    ),
                    video_parallel_rank=self.rank,
                    video_parallel_world_size=self.world_size,
                    load_audio=need_audio,
                    video_vae=self.video_vae,
                    video_config=self.video_config,
                )
                self.output_decoder.enable_video_vae_cpu_temporal_output(
                    balanced_across_ranks=self._video_vae_inference["balanced_cpu_output"]
                )
            return self.output_decoder

    def _save_balanced_video_shards(
        self,
        *,
        frames: torch.Tensor,
        rank_receipts: Sequence[Mapping[str, Any]],
        output_path: Path,
        fps: int,
        video_filter: str | None,
        published_video_frames: int | None,
        video_crf: int,
        verify_video_decode: bool,
    ) -> Path:
        root_payload: list[Any] = [None]
        if self.rank == 0:
            try:
                shared_root = Path("/dev/shm")
                if not shared_root.is_dir():
                    raise RuntimeError(
                        "balanced Video VAE output requires local /dev/shm"
                    )
                root_payload[0] = {
                    "path": tempfile.mkdtemp(
                        prefix="digitalhuman-h3-balanced-vae-",
                        dir=shared_root,
                    ),
                    "error": None,
                }
            except Exception as exc:
                root_payload[0] = {
                    "path": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
        if self.world_size > 1:
            torch.distributed.broadcast_object_list(root_payload, src=0)
        root_result = root_payload[0]
        if not isinstance(root_result, dict) or root_result.get("error"):
            detail = (
                root_result.get("error")
                if isinstance(root_result, dict)
                else "invalid shared temporary directory receipt"
            )
            raise RuntimeError(str(detail))
        shard_root = Path(str(root_result["path"]))

        local_shard = None
        local_error = None
        try:
            local_receipt = rank_receipts[self.rank]
            local_shard = write_h3_rgb24_shard(
                shard_root / f"rank_{self.rank:05d}.rgb24",
                frames=frames,
                frame_start=int(local_receipt["retained_frame_start"]),
            )
        except Exception as exc:
            local_error = (
                f"rank {self.rank} Video VAE RGB24 shard: "
                f"{type(exc).__name__}: {exc}"
            )
        shard_error = self._collective_decode_error(local_error)

        gathered_shards: list[Any] = [None] * self.world_size
        if shard_error is None:
            if self.world_size > 1:
                torch.distributed.all_gather_object(gathered_shards, local_shard)
            else:
                gathered_shards[0] = local_shard

        saved = None
        publication_error = shard_error
        if self.rank == 0:
            try:
                if publication_error is None:
                    saved = save_h3_video_mp4_from_rgb24_shards(
                        output_path,
                        shards=gathered_shards,
                        fps=fps,
                        video_filter=video_filter,
                        published_frames=published_video_frames,
                        crf=video_crf,
                        verify_decode=verify_video_decode,
                    )
            except Exception as exc:
                publication_error = (
                    "rank 0 balanced Video VAE publication: "
                    f"{type(exc).__name__}: {exc}"
                )
            finally:
                shutil.rmtree(shard_root, ignore_errors=True)

        payload: list[Any] = [
            {
                "error": publication_error,
                "path": str(saved) if saved is not None else None,
            }
            if self.rank == 0
            else None
        ]
        if self.world_size > 1:
            torch.distributed.broadcast_object_list(payload, src=0)
        if payload[0]["error"] is not None:
            raise RuntimeError(str(payload[0]["error"]))
        return Path(str(payload[0]["path"]))

    def _decode_and_save_parallel(
        self,
        *,
        video_latents: torch.Tensor,
        audio_latents: torch.Tensor | None,
        output_path: Path | None,
        lossless_audio_path: Path | None = None,
        fps: int,
        error_prefix: str,
        decode_audio: bool = True,
        video_filter: str | None = None,
        published_video_frames: int | None = None,
        video_crf: int = 12,
        verify_video_decode: bool = True,
    ) -> Path:
        balanced_cpu_output = bool(
            self._video_vae_inference["balanced_cpu_output"]
        )
        if balanced_cpu_output and decode_audio:
            raise ValueError(
                "balanced Video VAE CPU output is available for video-only "
                "one-shot publication"
            )
        if balanced_cpu_output and output_path is None:
            raise ValueError("balanced Video VAE CPU output requires output_path")
        self.last_video_decode_receipt = None
        decoder = None
        local_error = None
        try:
            decoder = self._load_output_decoder(load_audio=decode_audio)
        except Exception as exc:
            local_error = (
                f"rank {self.rank} VAE initialization: "
                f"{type(exc).__name__}: {exc}"
            )
        decode_error = self._collective_decode_error(local_error)
        if decode_error is not None:
            raise RuntimeError(f"{error_prefix}: {decode_error}")
        assert decoder is not None

        frames = None
        local_error = None
        try:
            timer_context = (
                contextlib.nullcontext()
                if self._component_timer is None
                else self._component_timer.region("video_vae")
            )
            with timer_context:
                frames = decoder.decode_video(
                    video_latents=video_latents,
                    device=self.device,
                    offload_after_decode=not bool(
                        self._video_vae_inference[
                            "keep_on_device_after_decode"
                        ]
                    ),
                )
        except Exception as exc:
            local_error = (
                f"rank {self.rank} video VAE: {type(exc).__name__}: {exc}"
            )
        decode_error = self._collective_decode_error(local_error)
        if decode_error is not None:
            raise RuntimeError(f"{error_prefix}: {decode_error}")
        assert frames is not None

        local_receipt = decoder.last_video_decode_receipt
        if self.world_size > 1:
            rank_receipts: list[Any] = [None] * self.world_size
            torch.distributed.all_gather_object(rank_receipts, local_receipt)
        else:
            rank_receipts = [local_receipt]
        self.last_video_decode_receipt = (
            build_parallel_video_vae_temporal_output_receipt(rank_receipts)
        )

        if balanced_cpu_output:
            assert output_path is not None
            return self._save_balanced_video_shards(
                frames=frames,
                rank_receipts=rank_receipts,
                output_path=output_path,
                fps=fps,
                video_filter=video_filter,
                published_video_frames=published_video_frames,
                video_crf=video_crf,
                verify_video_decode=verify_video_decode,
            )

        saved = None
        local_error = None
        if self.rank == 0:
            try:
                if output_path is None:
                    raise ValueError("decoded inference requires output_path")
                if decode_audio:
                    if audio_latents is None:
                        raise ValueError(
                            "audio latents are required when decode_audio is enabled"
                        )
                    timer_context = (
                        contextlib.nullcontext()
                        if self._component_timer is None
                        else self._component_timer.region("audio_vae")
                    )
                    with timer_context:
                        waveform, sample_rate = decoder.decode_audio(
                            audio_latents=audio_latents,
                            device=self.device,
                            offload_after_decode=True,
                        )
                    saved = save_h3_mp4(
                        output_path,
                        frames=frames,
                        audio=waveform,
                        fps=fps,
                        sample_rate=sample_rate,
                        lossless_audio_path=lossless_audio_path,
                    )
                else:
                    saved = save_h3_video_mp4(
                        output_path,
                        frames=frames,
                        fps=fps,
                        video_filter=video_filter,
                        published_frames=published_video_frames,
                        crf=video_crf,
                        verify_decode=verify_video_decode,
                    )
            except Exception as exc:
                local_error = (
                    "rank 0 AV publication: "
                    f"{type(exc).__name__}: {exc}"
                )
        else:
            del frames

        payload: list[Any] = [
            {"error": local_error, "path": str(saved) if saved else None}
            if self.rank == 0
            else None
        ]
        if self.world_size > 1:
            torch.distributed.broadcast_object_list(payload, src=0)
        publication_error = payload[0]["error"]
        if publication_error is not None:
            raise RuntimeError(f"{error_prefix}: {publication_error}")
        return Path(payload[0]["path"])

    def release_text_encoder(self) -> None:
        """Release the prompt encoder after conditioning has been encoded."""

        self.text_encoder = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def configure_inference_video_vae(self, *, balanced_cpu_output=False):
        """Distribute complete decoded RGB frames over ranks before publication."""
        if self.output_decoder is not None:
            raise RuntimeError('Select the video decode mode before decoding')
        self._video_vae_inference['balanced_cpu_output'] = balanced_cpu_output
