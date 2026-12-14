"""Single-process and single-node distributed video restoration."""
import gc
import os
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from digitalhuman_h3.distributed import ParallelContext, use_parallel_context
from digitalhuman_h3.model.architecture import MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT, MiniMaxH3Architecture
from digitalhuman_h3.model.components import partition_root, read_component_config
from digitalhuman_h3.model.pipeline import MiniMaxH3NativePipeline

from .conditioning import decode_output, encode_conditions
from .engine import denoise_latents, upscale_latents
from .media import PreparedMedia, prepare_media
from .monitoring import InferenceMonitor, default_monitor_paths
from .offload import attach_dit_block_offloader, windows_vram_budget
from .weights import load_weights


def parallel_groups(tp, ulysses, rank):
    tensor = [dist.new_group(list(range(i * tp, (i + 1) * tp))) for i in range(ulysses)]
    sequence = [dist.new_group(list(range(i, tp * ulysses, tp))) for i in range(tp)]
    return ParallelContext(tp_world_size=tp, tp_rank=rank % tp, tp_group=tensor[rank // tp],
                           ulysses_world_size=ulysses, ulysses_rank=rank // tp,
                           ulysses_group=sequence[rank % tp])


def free_cached_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def select_attention_head_groups(
    tokens: int,
    budget: int,
    *,
    reserve_for_weights_bytes: int = int(4.5 * (1 << 30)),
) -> int:
    """Choose the fewest head groups that keep exact full-sequence attention inside budget."""
    arch = MiniMaxH3Architecture()
    num_heads = arch.num_attention_heads
    head_dim = arch.attention_head_dim
    divisors = tuple(g for g in range(1, num_heads + 1) if num_heads % g == 0)
    best_min = None
    for groups in divisors:
        group_inner = (num_heads // groups) * head_dim
        if groups == 1:
            # Modulated input is freed before SDPA; simultaneous buffers are residual + Q/K/V/O.
            # Monolithic Q/K/V/O tensors (>2.5 GiB each at >200k tokens) need extra fragmentation
            # headroom on Windows WDDM so 200k+ token clips step up cleanly to head_groups=2.
            activation_bytes = tokens * 2 * (arch.hidden_size + 4 * group_inner)
            needed_reserve = reserve_for_weights_bytes + int(2.0 * (1 << 30))
        else:
            # Head-grouped path fuses out_proj+gate directly into residual (no out_accum):
            # simultaneous buffers are residual + hidden + group Q/K/V/O.
            activation_bytes = tokens * 2 * (2 * arch.hidden_size + 4 * group_inner)
            needed_reserve = reserve_for_weights_bytes
        best_min = activation_bytes
        if activation_bytes + needed_reserve <= budget:
            return groups
    raise RuntimeError(
        f"Full attention for {tokens} tokens needs at least {best_min / (1 << 30):.2f} GiB "
        f"before weights (even with {num_heads} head groups), exceeding the "
        f"{budget / (1 << 30):.2f} GiB allocator budget. No frames or attention context were discarded."
    )


def check_attention_budget(tokens, budget, *, allow_head_grouping: bool = False):
    """Reject impossible full-context jobs before allocating the latent upscaler."""
    if allow_head_grouping:
        return select_attention_head_groups(tokens, budget)
    arch = MiniMaxH3Architecture()
    inner = arch.num_attention_heads * arch.attention_head_dim
    # Simultaneous BF16 residual, modulated input, Q, K, V and SDPA result.
    minimum = tokens * 2 * (2 * arch.hidden_size + 4 * inner)
    if minimum >= budget:
        raise RuntimeError(
            f"Full attention for {tokens} tokens needs at least {minimum / (1 << 30):.2f} GiB "
            f"before weights, exceeding the {budget / (1 << 30):.2f} GiB allocator budget. "
            "No frames or attention context were discarded."
        )
    return 1


def restore(args):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for TaoMate-RefVSR inference.")

    distributed = (args.tp * args.ulysses > 1) or ("LOCAL_RANK" in os.environ)
    if distributed:
        rank, local_rank, world = (int(os.environ[k]) for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE"))
        if world != args.tp * args.ulysses or int(os.environ["LOCAL_WORLD_SIZE"]) != world:
            raise ValueError("Use one node with TP × Ulysses CUDA devices.")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        dist.init_process_group("nccl", timeout=timedelta(hours=3))
    else:
        rank, local_rank, world = 0, 0, 1
        torch.cuda.set_device(0)
        device = torch.device("cuda", 0)

    dit_offload_flag = getattr(args, "dit_offload", None)
    use_dit_offload = (world == 1) if dit_offload_flag is None else bool(dit_offload_flag)
    prefetch_blocks = int(getattr(args, "dit_prefetch_blocks", 2))
    vram_reserve_gb = float(getattr(args, "vram_reserve_gb", 3.0))
    prompt_embeds_path = getattr(args, "prompt_embeds", None)

    default_metrics_path, default_log_path = default_monitor_paths(args.output)
    metrics_path = getattr(args, "metrics_json", None) or default_metrics_path
    log_path = getattr(args, "log_file", None) or default_log_path
    monitor = InferenceMonitor(
        device=device,
        metrics_path=metrics_path,
        log_path=log_path,
        enabled=(rank == 0),
    )

    try:
        monitor.start()
        monitor.set_metadata("input", str(Path(args.input).expanduser().resolve()))
        monitor.set_metadata("output", str(Path(args.output).expanduser().resolve()))
        monitor.set_metadata("model_root", str(Path(args.model_root).expanduser().resolve()))
        monitor.set_metadata("weights", str(Path(args.weights).expanduser().resolve()))
        monitor.set_metadata("scale", int(args.scale))
        monitor.set_metadata("steps", int(args.steps))
        monitor.set_metadata("sigma", float(args.sigma))
        monitor.set_metadata("seed", int(args.seed))
        monitor.set_metadata("tp", int(args.tp))
        monitor.set_metadata("ulysses", int(args.ulysses))
        monitor.set_metadata("distributed", bool(distributed))
        monitor.set_metadata(
            "prompt_source",
            str(Path(prompt_embeds_path).expanduser().resolve())
            if prompt_embeds_path is not None
            else "live_text_encoder",
        )
        monitor.set_metadata("video_vae_reused", True)

        context = parallel_groups(args.tp, args.ulysses, rank) if distributed else ParallelContext()
        with ExitStack() as stack, use_parallel_context(context):
            cap = None
            if os.name == "nt" and world == 1 and use_dit_offload:
                cap = stack.enter_context(windows_vram_budget(device, vram_reserve_gb))
                monitor.set_metadata("allocator_limit_gib", round(cap / (1 << 30), 3))
                monitor.log(f"Windows CUDA allocator limit: {cap / (1 << 30):.2f} GiB")
            directory = [None]
            with monitor.stage("prepare_media", "Preparing source video and audio"):
                tight_align = bool(getattr(args, "tight_align", False))
                monitor.set_metadata("tight_align", tight_align)
                if rank == 0:
                    if args.work_dir:
                        args.work_dir.mkdir(parents=True, exist_ok=True)
                    directory[0] = stack.enter_context(TemporaryDirectory(prefix="h3vsr-", dir=args.work_dir))
                    prepare_media(
                        args.input,
                        work_dir=Path(directory[0]),
                        scale=args.scale,
                        output_wh=args.size,
                        tight_align=tight_align,
                    )
                if distributed:
                    dist.broadcast_object_list(directory, src=0, device=device)
                media = PreparedMedia.load(Path(directory[0]))

            stack.enter_context(torch.inference_mode())
            sigma = args.sigma
            monitor.set_metadata("source_wh", list(media.source_wh))
            monitor.set_metadata("output_wh", list(media.output_wh))
            monitor.set_metadata("frame_count", int(media.frame_count))
            monitor.set_metadata("has_audio", bool(media.has_audio))
            monitor.log(
                f"Input frames: {media.frame_count}, source: {media.source_wh[0]}x{media.source_wh[1]}, "
                f"target: {media.output_wh[0]}x{media.output_wh[1]}, HD prefix frames: {5 if args.hd_reference else 0}"
            )

            geom = media.geometry
            target = tuple(geom[key] for key in ("video_latent_t", "video_latent_h", "video_latent_w"))
            t, h, w = target
            video_tokens = (t + (2 if args.hd_reference else 0)) * (h // 2) * (w // 2)
            head_groups = 1
            if cap is not None:
                head_groups = select_attention_head_groups(video_tokens, cap)
            with monitor.stage("encode_conditions", "Encoding video, audio and prompt conditions"):
                shared, video_vae_bundle = encode_conditions(
                    args.model_root,
                    media,
                    getattr(args, "prompt", None),
                    args.ref,
                    args.hd_reference,
                    device=device,
                    seed=args.seed,
                    context=context,
                    prompt_embeds_path=prompt_embeds_path,
                    return_video_vae=True,
                    monitor=monitor,
                )
                video_vae, video_config = video_vae_bundle
                del video_vae_bundle
                free_cached_memory()

            tokens = video_tokens + sum(len(shared[k]) for k in ("condition_rows", "audio_rows", "text_hidden"))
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
                if head_groups > 1:
                    monitor.log(
                        f"Adaptive head-grouped exact attention enabled: {head_groups} groups "
                        f"for {tokens} tokens"
                    )
            with monitor.stage("upscale_latents", "Upscaling the full video latent"):
                weights = load_weights(args.weights)
                config = video_config or read_component_config(partition_root(args.model_root, "ref2va") / "video_vae")
                clean = upscale_latents(shared.pop("lr_native"), target, weights.upscaler_state, config, device)
                free_cached_memory()

            offloader = None
            with monitor.stage(
                "load_dit_and_adapter",
                (
                    f"Loading H3 DiT backbone on CPU + RAW adapter "
                    f"(block offload: prefetch={prefetch_blocks}, reserve={vram_reserve_gb:.1f} GiB)"
                    if use_dit_offload
                    else "Loading the H3 backbone and RAW adapter on GPU"
                ),
            ):
                pipe = MiniMaxH3NativePipeline(
                    model_root=args.model_root,
                    variant="ref2va",
                    device=device,
                    parallel_context=context,
                    rank=rank,
                    world_size=world,
                    defer_transformer=True,
                    defer_text_encoder=True,
                    load_tokenizer=False,
                )
                transformer = pipe.load_transformer(
                    device=torch.device("cpu") if use_dit_offload else device,
                    on_shard_progress=(
                        (lambda i, n, name: monitor.log(f"  DiT shard [{i}/{n}] {name}"))
                        if rank == 0
                        else None
                    ),
                    lora_state=weights.generator_state if world == 1 else None,
                )
                weights.apply_generator(transformer)
                transformer._inference_attention_head_groups = head_groups
                del weights
                if use_dit_offload:
                    offloader = attach_dit_block_offloader(
                        transformer,
                        device=device,
                        prefetch_blocks=prefetch_blocks,
                        vram_reserve_gb=vram_reserve_gb,
                        allocator_capped=(cap is not None),
                    )
                    offloader.before_peak_reset = monitor.capture_cuda_peaks

            def on_step_complete(step, steps, elapsed_sec):
                monitor.record_step_time(step, elapsed_sec)
                monitor.log(f"Full clip: Euler step {step}/{steps}", to_console=True)
                monitor.log(f"Euler step {step}/{steps} finished in {elapsed_sec:.2f}s", to_console=False)

            with monitor.stage("denoise_latents", "Running full-clip DiT denoising"):
                result = denoise_latents(
                    transformer,
                    clean,
                    shared,
                    geom,
                    device,
                    context,
                    sigma=sigma,
                    steps=args.steps,
                    seed=args.seed,
                    on_step_complete=on_step_complete if rank == 0 else None,
                )
                if offloader is not None:
                    monitor.set_metadata("dit_offload", offloader.stats())
                    offloader.release()
                else:
                    monitor.set_metadata("dit_offload", {"enabled": False})
                del offloader, pipe, transformer, clean, shared
                free_cached_memory()

            with monitor.stage("decode_and_mux", "Decoding the full sequence and muxing audio"):
                if rank == 0:
                    args.output.parent.mkdir(parents=True, exist_ok=True)
                color_fix = bool(getattr(args, "color_fix", True))
                monitor.set_metadata("color_fix", color_fix)
                monitor.set_metadata("color_info", getattr(media, "color_info", None))
                decode_output(
                    args.model_root,
                    result,
                    media,
                    args.output,
                    device=device,
                    context=context,
                    video_vae=video_vae,
                    video_config=video_config,
                    encoder=getattr(args, "encoder", "libx264"),
                    color_fix=color_fix,
                )
                del video_vae, video_config, result
                free_cached_memory()
                if distributed:
                    dist.barrier()

            monitor.log(f"Saved {args.output}")
            monitor.finish()
    finally:
        monitor.close()
        if distributed:
            dist.destroy_process_group()
