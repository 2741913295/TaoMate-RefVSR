"""MiniMax H3 source, reference-image, prompt and clean-audio conditioning."""

from contextlib import contextmanager
import gc
import json
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image, ImageOps
import torch

from digitalhuman_h3.distributed import current_parallel_context, use_parallel_context
from digitalhuman_h3.model.components import configure_bundled_video_vae_tile_parallel
from digitalhuman_h3.model.condition_noise import minimax_h3_imgvid_cond_noise_aug_rows
from digitalhuman_h3.model.output import (
    H3LatentDecoder,
    StreamingFFmpegVideoWriter,
    save_h3_video_mp4_single_pass,
)
from digitalhuman_h3.model.packed_tokens import minimax_h3_patchify_video_latent
from digitalhuman_h3.model.pipeline import MiniMaxH3NativePipeline
from digitalhuman_h3.codec import H3OnlineCodec, encode_audio_rows

from .prompt_cache import load_prompt_embeds


def _topology():
    dist = torch.distributed
    if dist.is_initialized():
        return dist.get_rank(), dist.get_world_size(), dist.group.WORLD
    return 0, 1, None


def _pipeline(model_root, device, context, *, load_tokenizer=True):
    rank, world, _ = _topology()
    return MiniMaxH3NativePipeline(
        model_root=model_root, variant="ref2va", device=device, parallel_context=context,
        rank=rank, world_size=world, defer_transformer=True, defer_text_encoder=True,
        load_tokenizer=load_tokenizer,
    )


@contextmanager
def _visual_rng(codec, wh, seed):
    vae = codec.video_vae
    h, w = vae.processor._align_to_total_patch_size(wh[1], wh[0])
    tiles = len(vae.split_tiles(h, False)[0]) * len(vae.split_tiles(w, False)[0])
    local_only = tiles < codec.video_parallel_world_size
    if local_only:
        configure_bundled_video_vae_tile_parallel(vae, group=None, rank=0, world_size=1)
    try:
        with torch.random.fork_rng(devices=[codec.device.index]):
            # Limit seeding to the CPU and the CUDA device assigned to this rank.
            torch.default_generator.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            yield
    finally:
        if local_only:
            codec.restore_video_parallel_state()


def _normalize(codec, latent):
    latent = latent.reshape(1, 24, *latent.shape[-3:]).float()
    mean = latent.new_tensor(codec.video_config["latents_mean"]).view(1, 24, 1, 1, 1)
    std = latent.new_tensor(codec.video_config["latents_std"]).view(1, 24, 1, 1, 1)
    return ((latent - mean) / std).cpu()


def _patch(latent):
    return minimax_h3_patchify_video_latent(latent, patch_size=(1, 2, 2))


def _encode_video(codec, frames, seed, prefix=False):
    count, h, w, _ = frames.shape
    vae = codec.video_vae
    pixels = torch.empty((1, 3, count, h, w), dtype=torch.float32, device=codec.device)
    for start in range(0, count, 16):
        block = vae.processor.convert_numpy_to_tensor(frames[start:start+16], codec.device)
        pixels[:, :, start:start+16].copy_(vae.processor.transform_tensor(block.unsqueeze(0)))
    with _visual_rng(codec, (w, h), seed):
        encoded = vae.encode_videos([pixels], transform_input=False, use_fp16_latent=True,
                                    encode_prefix=prefix)
    if prefix:
        latents, lead = encoded
        if lead != [0]:
            raise ValueError("Expected a five-frame temporal prefix with zero leading padding")
    else:
        latents = encoded
    return _normalize(codec, latents[0])


def _reference(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def _hd_canvas(hd_reference, media):
    """Fit the full-resolution reference to the visible target and extend its edge pixels."""
    image = _reference(hd_reference)
    x, y, w, h = media.crop_xywh
    scale = min(w / image.width, h / image.height)
    rw, rh = max(1, round(scale * image.width)), max(1, round(scale * image.height))
    img = np.asarray(image.resize((rw, rh), Image.Resampling.LANCZOS))
    left = x + (w - rw) // 2
    top = y + (h - rh) // 2
    right = media.geometry["width"] - left - rw
    bottom = media.geometry["height"] - top - rh
    return np.pad(img, ((top, bottom), (left, right), (0, 0)), mode="edge")


def _text_device(model_root, device, world):
    # The bundled single-rank Qwen weights alone exceed a 24 GiB card.
    # Use the same native BF16 CPU path as cache_prompt.py in that case.
    index = Path(model_root) / "Ref2VA" / "text_encoder" / "model.safetensors.index.json"
    if world == 1 and index.is_file():
        size = json.loads(index.read_text(encoding="utf-8")).get("metadata", {}).get("total_size", 0)
        if size > torch.cuda.mem_get_info(device)[0]:
            return torch.device("cpu")
    return device


def _text(pipe, prompt, images):
    """Encode the ordered image placeholders and user prompt with the H3 Qwen template."""
    pipe.load_text_encoder()
    try:
        tokenizer = pipe.tokenizer
        ids, tags = [], []

        def add_text(value):
            tokens = tokenizer(value, add_special_tokens=False)["input_ids"]
            ids.extend(tokens)
            tags.extend([1] * len(tokens))

        pixels = grid = None
        if images:
            processor = pipe.processor.image_processor
            batch = processor(images=images, return_tensors="pt")
            pixels, grid = batch["pixel_values"], batch["image_grid_thw"]
            merge = int(processor.merge_size) ** 2
            for number, size in enumerate(grid, 1):
                add_text(f"<Picture {number}>: ")
                count = int(size.prod()) // merge
                ids.append(tokenizer.convert_tokens_to_ids("<|vision_start|>"))
                ids.extend([tokenizer.convert_tokens_to_ids("<|image_pad|>")] * count)
                ids.append(tokenizer.convert_tokens_to_ids("<|vision_end|>"))
                tags.extend([0] * (count + 2))
        add_text(prompt)
        hidden = pipe.text_encoder.encode_ids(torch.tensor(ids, dtype=torch.long),
                                              pixel_values=pixels, image_grid_thw=grid)
        return hidden.cpu(), torch.tensor(tags, dtype=torch.long)
    finally:
        pipe.release_text_encoder()


@torch.inference_mode()
def encode_conditions(model_root, media, prompt, reference_images, hd_reference, *, device, seed=42,
                      context=None, prompt_embeds_path=None, return_video_vae=False, monitor=None,
                      video_vae=None, video_config=None, audio_vae=None, audio_config=None,
                      preloaded_prompt=None):
    """Return CPU conditions for the full-clip H3 denoiser on every rank."""
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("The H3 inference codec requires a CUDA device")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    context = context or current_parallel_context()
    rank, world, group = _topology()
    reference_images = list(reference_images)
    if (prompt_embeds_path is not None or preloaded_prompt is not None) and reference_images:
        raise ValueError("Cached prompt_embeds cannot be combined with reference images.")
    geom = media.geometry
    reusable_video_vae = None
    with use_parallel_context(context):
        if video_vae is not None and video_config is not None:
            class _ReusedCodec:
                def __init__(self):
                    self.device = device
                    self.video_vae = video_vae
                    self.video_config = video_config
                    self.audio_vae = audio_vae
                    self.audio_config = audio_config
                    self.video_parallel_group = group
                    self.video_parallel_rank = rank
                    self.video_parallel_world_size = world

                def restore_video_parallel_state(self):
                    configure_bundled_video_vae_tile_parallel(
                        self.video_vae,
                        group=self.video_parallel_group,
                        rank=self.video_parallel_rank,
                        world_size=self.video_parallel_world_size,
                    )

                def encode_audio(self, waveform, *, target_t):
                    return encode_audio_rows(
                        self.audio_vae,
                        self.audio_config,
                        waveform,
                        target_t=target_t,
                        device=self.device,
                    )

            codec = _ReusedCodec()
            codec.restore_video_parallel_state()
        else:
            codec = H3OnlineCodec(model_root, "ref2va", torch.device("cpu"),
                                  video_parallel_group=group, video_parallel_rank=rank,
                                  video_parallel_world_size=world, load_audio=True)
            codec.device = device
        codec.video_vae.encoder.to(device)
        codec.video_vae.quant_conv.to(device)
        source = np.load(media.pixels_path, mmap_mode="r", allow_pickle=False)
        try:
            native = _encode_video(codec, source, seed)
        finally:
            if hasattr(source, "_mmap") and source._mmap is not None:
                source._mmap.close()
            del source
        images, ref_blocks, rows = [], [], []
        for path in reference_images:
            image = _reference(path)
            scale = 768 / min(image.size)
            wh = tuple(max(32, round(v * scale / 32) * 32) for v in image.size)
            image = image.resize(wh, Image.Resampling.LANCZOS)
            images.append(image)
            with _visual_rng(codec, wh, seed):
                latent = _normalize(codec, codec.video_vae.encode_images(image, use_fp16_latent=True)[0])
            h, w = latent.shape[-2:]
            ref_blocks.append(dict(kind="image", latent_h=h, latent_w=w))
            rows.append(minimax_h3_imgvid_cond_noise_aug_rows(
                _patch(latent), condition_shapes=[(1, h, w)], target_latent_t=geom["video_latent_t"],
                imgvid_cond_num_frames=len(reference_images), generator=torch.Generator().manual_seed(seed),
                noise_aug=.999,
            ))
        hd_rows = None
        if hd_reference is not None:
            hd = _hd_canvas(hd_reference, media)
            prefix = _encode_video(codec, np.repeat(hd[None], 5, axis=0), seed, prefix=True)
            if tuple(prefix.shape[2:]) != (2, geom["video_latent_h"], geom["video_latent_w"]):
                raise ValueError("HD prefix is not aligned with the output latent grid")
            hd_rows = _patch(prefix)
            del hd, prefix
        codec.video_vae.encoder.cpu()
        codec.video_vae.quant_conv.cpu()
        codec.video_vae.cpu()
        if return_video_vae:
            reusable_video_vae = (codec.video_vae, codec.video_config)
        torch.cuda.empty_cache()

        samples = np.fromfile(media.pcm_path, dtype="<i2").reshape(-1, 2).copy()
        waveform = torch.from_numpy(samples).T.float().div_(32768.)
        codec.audio_vae.to(device)
        ticks = geom["audio_latent_t"]
        audio = codec.encode_audio(waveform, target_t=ticks)
        codec.audio_vae.cpu()
        del codec, waveform, samples
        gc.collect()
        torch.cuda.empty_cache()

        if preloaded_prompt is not None:
            text_hidden, text_tags, prompt_meta = preloaded_prompt
            if rank == 0:
                msg = (
                    f"Using memory-resident prompt embeddings ({prompt_meta['token_count']} tokens)"
                )
                if monitor is not None:
                    monitor.log(msg)
        elif prompt_embeds_path is not None:
            text_hidden, text_tags, prompt_meta = load_prompt_embeds(prompt_embeds_path)
            if rank == 0:
                msg = (
                    f"Loaded cached prompt embeddings ({prompt_meta['token_count']} tokens) "
                    f"from {prompt_embeds_path}"
                )
                if monitor is not None:
                    monitor.log(msg)
                else:
                    print(msg, flush=True)
        else:
            text_device = _text_device(model_root, device, world)
            if rank == 0:
                msg = f"Loading the text encoder on {text_device} and encoding the prompt"
                if monitor is not None:
                    monitor.log(msg)
                else:
                    print(msg, flush=True)
            pipe = _pipeline(model_root, text_device, context, load_tokenizer=True)
            text_hidden, text_tags = _text(pipe, prompt, images)
            del pipe
            gc.collect()
            torch.cuda.empty_cache()

    shared = dict(
        lr_native=native,
        hd_anchor_rows=hd_rows,
        text_hidden=text_hidden,
        text_tags=text_tags,
        ref_blocks=ref_blocks,
        audio_rows=audio,
        condition_rows=torch.cat(rows) if rows else torch.empty((0, 96), dtype=torch.float32),
    )
    if return_video_vae:
        return shared, reusable_video_vae
    return shared


@torch.inference_mode()
def decode_output(model_root, output_latent, media, output, *, device, context=None,
                  video_vae=None, video_config=None, encoder="libx264", deadline=None,
                  color_fix=True):
    """Decode the complete latent once, crop to the target and mux the input's original audio."""
    rank, world, _ = _topology()
    context = context or current_parallel_context()
    device = torch.device(device)
    output = Path(output).expanduser().resolve()
    x, y, w, h = media.crop_xywh
    color_info = getattr(media, "color_info", None)

    def _open_lr_color_fix():
        if not color_fix or not getattr(media, "pixels_path", None):
            return None, None
        pixels_p = Path(media.pixels_path)
        if not pixels_p.is_file():
            return None, None
        src_arr = np.load(pixels_p, mmap_mode="r", allow_pickle=False)
        left, top, _, _ = media.pad_ltrb
        src_w, src_h = media.source_wh

        def _get_lr(start_f: int, end_f: int, target_dev: torch.device) -> torch.Tensor:
            chunk = np.ascontiguousarray(src_arr[start_f:end_f, top : top + src_h, left : left + src_w, :])
            return (
                torch.from_numpy(chunk)
                .permute(0, 3, 1, 2)
                .to(device=target_dev, dtype=torch.float32)
                .div_(255.0)
            )

        return src_arr, _get_lr

    # Single-process fast path: GPU-side revert + crop + optional low-freq color fix + uint8
    # quantization and single-pass FFmpeg encode + audio mux.
    if world == 1:
        lr_mmap, color_fix_fn = _open_lr_color_fix()
        try:
            with use_parallel_context(context):
                root = Path(model_root)
                video_vae_root = (root / "Ref2VA" if (root / "Ref2VA").is_dir() else root) / "video_vae"
                decoder = H3LatentDecoder(
                    video_vae_root=None if video_vae is not None else video_vae_root,
                    video_vae=video_vae,
                    video_config=video_config,
                    video_parallel_group=None,
                    video_parallel_rank=0,
                    video_parallel_world_size=1,
                    load_audio=False,
                )
                decoder.enable_video_vae_cpu_temporal_output(balanced_across_ranks=False)
                if device.type == "cuda":
                    with StreamingFFmpegVideoWriter(
                        output,
                        width=w,
                        height=h,
                        fps=24,
                        target_frames=media.frame_count,
                        audio_source=media.source if media.has_audio else None,
                        crf=12,
                        encoder=encoder,
                        verify_decode=True,
                        color_info=color_info,
                    ) as writer:
                        decoder.decode_video(
                            video_latents=output_latent,
                            device=device,
                            offload_after_decode=True,
                            crop_xywh=(x, y, w, h),
                            output_uint8=True,
                            max_frames=media.frame_count,
                            frame_sink=writer.write_hwc_chunk,
                            deadline=deadline,
                            color_fix_fn=color_fix_fn,
                        )
                    del decoder
                else:
                    frames = decoder.decode_video(
                        video_latents=output_latent,
                        device=device,
                        offload_after_decode=True,
                        crop_xywh=(x, y, w, h),
                        output_uint8=False,
                        max_frames=media.frame_count,
                        deadline=deadline,
                        color_fix_fn=color_fix_fn,
                    )
                    save_h3_video_mp4_single_pass(
                        output,
                        frames=frames,
                        fps=24,
                        published_frames=media.frame_count,
                        audio_source=media.source if media.has_audio else None,
                        crf=12,
                        encoder=encoder,
                        verify_decode=True,
                        color_info=color_info,
                    )
                    del frames, decoder
            return output
        finally:
            if lr_mmap is not None and hasattr(lr_mmap, "_mmap") and lr_mmap._mmap is not None:
                lr_mmap._mmap.close()
            del lr_mmap

    silent = Path(media.work_dir) / "decoded_video.mp4"
    with use_parallel_context(context):
        pipe = _pipeline(model_root, device, context, load_tokenizer=False)
        if video_vae is not None and video_config is not None:
            pipe.attach_video_vae(video_vae, video_config)
        if world > 1 and media.frame_count >= 480:
            pipe.configure_inference_video_vae(balanced_cpu_output=True)
        pipe._decode_and_save_parallel(
            video_latents=output_latent, audio_latents=None, output_path=silent, fps=24,
            decode_audio=False, video_filter=f"crop={w}:{h}:{x}:{y}",
            published_video_frames=media.geometry["frame_count"], error_prefix="H3 video decode",
        )
    if rank == 0:
        output.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=output.parent, suffix=".mp4", delete=False) as f:
            tmp = Path(f.name)
        try:
            cmd = ["ffmpeg","-nostdin","-v","error","-y","-i",str(silent)]
            if media.has_audio:
                cmd += ["-i", media.source, "-map","0:v:0","-map","1:a:0","-c:a","aac",
                        "-b:a","192k","-af",f"atrim=duration={media.frame_count / 24}"]
            else:
                cmd += ["-map","0:v:0","-an"]
            # The native writer consumes every decoded shard. Trim the repeated tail
            # here so FFmpeg never closes the shard reader mid-write on long clips.
            cmd += ["-vf", f"trim=end_frame={media.frame_count},settb=1/24,setpts=N",
                    "-r", "24", "-c:v", "libx264", "-threads", "6", "-pix_fmt", "yuv420p",
                    "-preset", "veryfast", "-profile:v", "high", "-crf", "12",
                    "-video_track_timescale", "24000", "-movflags", "+faststart", str(tmp)]
            subprocess.run(cmd, check=True)
            tmp.replace(output)
        finally:
            tmp.unlink(missing_ok=True)
    return output
