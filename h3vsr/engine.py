"""Full-clip RAW restoration: one packed video sequence per Euler update."""

from contextlib import contextmanager
import time

import torch
from digitalhuman_h3.model.architecture import MINIMAX_H3_ADALN_MODALITY_NUM
from digitalhuman_h3.model.denoise import MiniMaxH3DenoiseBranch
from digitalhuman_h3.model.packed_sequence import minimax_h3_packed_sequence_ref2va
from digitalhuman_h3.model.packed_tokens import (
    minimax_h3_patchify_video_latent,
    minimax_h3_unpatchify_video_tokens,
)

PATCH_SIZE = (1, 2, 2)


@contextmanager
def full_precision_reductions():
    """Keep BF16 GEMM partial sums in FP32 across shape-dependent CUDA kernels."""
    backend = torch.backends.cuda.matmul
    previous = backend.allow_bf16_reduced_precision_reduction
    backend.allow_bf16_reduced_precision_reduction = False
    try:
        yield
    finally:
        backend.allow_bf16_reduced_precision_reduction = previous


def sigma_schedule(sigma, steps):
    """Euler states on H3's native time-shift-12 clock."""
    if steps not in (1, 2) or not 0 < sigma <= 1:
        raise ValueError("Choose one or two steps and a starting sigma in (0, 1].")
    start = sigma / (12.0 - 11.0 * sigma)
    clock = torch.linspace(start, 0.0, steps + 1, dtype=torch.float32)
    sigmas = 12.0 * clock / (1.0 + 11.0 * clock)
    sigmas[0], sigmas[-1] = sigma, 0.0
    return sigmas.tolist()


@torch.inference_mode()
def upscale_latents(lr_native, target_thw, upscaler_state, video_config, device):
    from .upscaler import LatentUpscaler
    model = LatentUpscaler(upscaler_state, video_config).eval().requires_grad_(False).to(device)
    return model(lr_native.to(device), tuple(target_thw))


class FullClipBranch:
    """Static references and an optional opening-frame prefix for the entire clip."""

    def __init__(self, transformer, shared, geometry, device, context):
        self.transformer = transformer
        target_t = geometry["video_latent_t"]
        height, width = geometry["video_latent_h"], geometry["video_latent_w"]
        prefix_t = 2 if shared.get("hd_anchor_rows") is not None else 0
        planes = target_t + prefix_t
        rows = (height // 2) * (width // 2)
        packed = minimax_h3_packed_sequence_ref2va(
            text_len=shared["text_hidden"].shape[0], latent_t=planes,
            latent_h=height, latent_w=width, audio_t=geometry["audio_latent_t"],
            ref_blocks=shared["ref_blocks"],
        )
        self.clean_positions = None
        if prefix_t:
            positions = packed["img_pos"][-planes * rows:].view(planes, rows)
            times = packed["img_position_ids"][positions.flatten(), 0].view(planes, rows)
            shifted = times[:target_t].clone() + 5 * 40 / 24
            packed["img_position_ids"][positions[prefix_t:].flatten(), 0] = shifted.flatten()
            packed["img_position_ids"][packed["audio_pos"], 0] += 5 * 40 / 24
            packed["update_mask"][-planes * rows:][:prefix_t * rows] = False
            self.clean_positions = positions[:prefix_t].flatten().to(device)
        packed["audio_update_mask"].zero_()
        packed["token_tags"][packed["text_pos"]] = shared["text_tags"]
        self.branch = MiniMaxH3DenoiseBranch(
            packed=packed, text_embeddings=shared["text_hidden"], token_tags=packed["token_tags"],
            device=device, parallel_context=context,
        )
        static = self.branch.static_kwargs
        pre_refined = shared.get("refined_prompt_embeds")
        if pre_refined is not None:
            static["prompt_embeds"] = pre_refined.to(device=device)
        else:
            static["prompt_embeds"] = transformer.refine_prompt_embeds(
                static["prompt_embeds"], static["refiner_packed_seq_params"]["cu_seqlens_q"], device=device,
            )
        static["refined_prompt_embeds_length"] = int(static["prompt_embeds"].shape[0])
        static["rope_cache"] = transformer.build_rope_cache(static["img_position_ids"], device=device)

    def velocity(self, refs, video, audio, sigma, hd=None):
        branch = self.branch
        unique, inverse, combined = branch.prepare_timestep_plan(
            video_timesteps=[1.0 - sigma], audio_timesteps=[1.0],
            imgvid_cond_noise_aug=0.999, audio_ref_cond_noise_aug=1.0,
        )[0]
        if self.clean_positions is not None:
            inverse = inverse.clone()
            clean_index = torch.nonzero(unique == 1.0, as_tuple=False).item()
            inverse.index_fill_(0, self.clean_positions, clean_index)
            combined = torch.add(branch.block_token_tags, inverse[branch.local_row_slice],
                                 alpha=MINIMAX_H3_ADALN_MODALITY_NUM)
        parts = (refs, video) if hd is None else (refs, hd, video)
        kwargs = branch.forward_kwargs(
            video_rows=torch.cat(parts), audio_rows=audio,
            step_timesteps=(unique, inverse, combined), refresh_all_media_rows=True,
        )
        # The audio conditions remain in attention. Only video velocity is consumed.
        velocity, _ = self.transformer(**kwargs, skip_audio_output_head=True)
        return velocity.reshape_as(video).float()


@torch.inference_mode()
def denoise_latents(transformer, clean_latents, shared, geometry, device, context, *,
                    sigma, steps, seed=42, on_progress=None, on_step_complete=None):
    """Denoise all input frames together, then return the full CPU video latent."""
    _, channels, target_t, height, width = clean_latents.shape
    if (target_t, height, width) != tuple(geometry[k] for k in
                                         ("video_latent_t", "video_latent_h", "video_latent_w")):
        raise ValueError("The upsampler output and requested video geometry differ.")
    clean = minimax_h3_patchify_video_latent(clean_latents.to(device=device, dtype=torch.float32),
                                            patch_size=PATCH_SIZE)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn(clean.shape, generator=rng, dtype=torch.float32).to(device)
    video = (1.0 - sigma) * clean + sigma * noise
    del clean, noise
    refs = shared["condition_rows"].to(device=device, dtype=torch.float32)
    audio = shared["audio_rows"].to(device=device, dtype=torch.float32)
    hd = shared.get("hd_anchor_rows")
    if hd is not None:
        hd = hd.to(device=device, dtype=torch.float32)
    branch = FullClipBranch(transformer, shared, geometry, device, context)
    schedule = sigma_schedule(sigma, steps)
    is_cuda = torch.device(device).type == "cuda"
    for step, (current, following) in enumerate(zip(schedule, schedule[1:]), 1):
        if on_step_complete is not None and is_cuda:
            torch.cuda.synchronize(device)
        t_step = time.perf_counter()
        velocity = branch.velocity(refs, video, audio, current, hd=hd)
        video.add_(velocity, alpha=current - following)
        del velocity
        if is_cuda and step < steps and getattr(transformer, "_block_offloader", None) is not None:
            # All block transfers are drained here. Return free segments once
            # between Euler passes, never within the per-block hot path.
            torch.cuda.empty_cache()
        if on_step_complete is not None:
            if is_cuda:
                torch.cuda.synchronize(device)
            on_step_complete(step, steps, time.perf_counter() - t_step)
        if on_progress is not None:
            on_progress(step, steps)
    return minimax_h3_unpatchify_video_tokens(
        video, latent_shape=(target_t, height // 2, width // 2, channels), patch_size=PATCH_SIZE,
    ).cpu()
