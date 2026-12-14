"""TaoMate-RefVSR: full-clip restoration with H3 Ref2VA and a paired RAW adapter / upsampler."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def dimensions(value):
    try:
        width, height = (int(part) for part in value.lower().split("x"))
        if min(width, height) <= 0 or width % 2 or height % 2:
            raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError("Use two positive even dimensions, e.g. 1440x2560.")
    return width, height


_DEFAULT_WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "weights"
DEFAULT_PROMPT_CACHE_FILENAME = "prompt_embeds.pt"


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Source video")
    parser.add_argument("--output", required=True, type=Path, help="New output MP4")
    parser.add_argument("--model-root", type=Path, default=_DEFAULT_WEIGHTS_DIR,
                        help=f"MiniMax-H3 directory containing Ref2VA/ (default: {_DEFAULT_WEIGHTS_DIR})")
    parser.add_argument("--weights", type=Path, default=_DEFAULT_WEIGHTS_DIR,
                        help=f"Directory containing config.json, adapter shards and upsampler.safetensors (default: {_DEFAULT_WEIGHTS_DIR})")
    prompt = parser.add_mutually_exclusive_group(required=False)
    prompt.add_argument("--prompt", help="Restoration prompt")
    prompt.add_argument("--prompt-file", type=Path, help="UTF-8 text prompt")
    prompt.add_argument(
        "--prompt-embeds",
        type=Path,
        help=(
            f"Precomputed prompt embeddings .pt file (default: <weights>/{DEFAULT_PROMPT_CACHE_FILENAME} "
            "when --prompt/--prompt-file are omitted)"
        ),
    )
    parser.add_argument("--ref", action="append", type=Path, default=[], help="Static reference image, repeat in prompt order")
    parser.add_argument("--hd-reference", type=Path, help="Matching high-resolution opening frame, when available")
    parser.add_argument("--scale", type=int, default=2, choices=(2, 3, 4), help="Spatial latent upscale factor (default: 2)")
    parser.add_argument("--size", type=dimensions, help="Final center crop in pixels, e.g. 1440x2560")
    parser.add_argument("--steps", type=int, choices=(1, 2), default=2, help="Full-video Euler steps (default: 2)")
    parser.add_argument("--sigma", type=float, default=0.5, help="Initial noise strength (default: 0.5)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tp", type=int, default=1, help="Tensor parallel ranks (default: 1)")
    parser.add_argument("--ulysses", type=int, default=1, help="Sequence parallel ranks per TP group (default: 1)")
    parser.add_argument(
        "--dit-offload",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable block-level DiT CPU offload (default: enabled when tp*ulysses == 1)",
    )
    parser.add_argument(
        "--dit-prefetch-blocks",
        type=int,
        default=2,
        help="Max DiT blocks to async-prefetch ahead onto GPU when --dit-offload is active (default: 2)",
    )
    parser.add_argument(
        "--vram-reserve-gb",
        type=float,
        default=3.0,
        help="VRAM headroom in GiB for DiT prefetch and the Windows single-GPU offload allocator (default: 3.0)",
    )
    parser.add_argument("--metrics-json", type=Path, help="Path for JSON telemetry report (default: <output>.metrics.json)")
    parser.add_argument("--log-file", type=Path, help="Path for run log file (default: <output>.log)")
    parser.add_argument(
        "--encoder",
        choices=("libx264", "nvenc"),
        default="libx264",
        help="Video encoder for single-pass MP4 export (default: libx264)",
    )
    parser.add_argument(
        "--tight-align",
        action="store_true",
        default=False,
        help="Align input canvas to 16px (even scale) / 32px (odd scale) instead of 128px to eliminate wasted padding tokens with zero pixel shift",
    )
    parser.add_argument(
        "--color-fix",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply low-frequency color/luminance alignment to match the source video while preserving SR high-frequency details (default: True)",
    )
    parser.add_argument("--work-dir", type=Path, help="Parent directory for temporary decoded media")
    args = parser.parse_args(argv)
    if (args.sigma is not None and not 0 < args.sigma <= 1) or min(args.tp, args.ulysses) < 1:
        parser.error("Choose 0 < sigma <= 1 and positive parallel group sizes.")
    if args.dit_prefetch_blocks < 0 or args.vram_reserve_gb < 0:
        parser.error("--dit-prefetch-blocks and --vram-reserve-gb must be non-negative.")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if args.output.suffix.lower() != ".mp4":
        parser.error("--output must name an MP4 file.")

    if args.prompt_file is not None:
        if not args.prompt_file.is_file():
            parser.error(f"File not found: {args.prompt_file}")
        args.prompt = args.prompt_file.read_text(encoding="utf-8").strip()
        if not args.prompt:
            parser.error("Provide a non-empty prompt.")
    elif args.prompt is not None:
        args.prompt = args.prompt.strip()
        if not args.prompt:
            parser.error("Provide a non-empty prompt.")
    elif args.prompt_embeds is not None:
        if not args.prompt_embeds.is_file():
            parser.error(f"Prompt embeddings file not found: {args.prompt_embeds}")
    else:
        default_cache = args.weights / DEFAULT_PROMPT_CACHE_FILENAME
        if default_cache.is_file():
            args.prompt_embeds = default_cache
        else:
            parser.error(
                f"No prompt provided and default cache not found: {default_cache}. "
                "Run 'python cache_prompt.py' once to generate it, or pass --prompt / --prompt-file / --prompt-embeds."
            )

    if args.prompt_embeds is not None and args.ref:
        parser.error(
            "--prompt-embeds cannot be combined with --ref (text-only cached embeddings do not contain "
            "<Picture N> vision tokens). Pass --prompt or --prompt-file when using --ref."
        )

    config_path = args.weights / "config.json"
    if not config_path.is_file():
        parser.error(f"File not found: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    adapters = config.get("adapter_files", [config.get("adapter_file", "adapter.safetensors")])
    paths = [args.input, *(args.weights / name for name in adapters),
             args.weights / "upsampler.safetensors", *args.ref]
    if args.hd_reference is not None:
        paths.append(args.hd_reference)
    for path in paths:
        if not path.is_file():
            parser.error(f"File not found: {path}")
    if args.model_root.name == "Ref2VA":
        args.model_root = args.model_root.parent
    if not (args.model_root / "Ref2VA").is_dir():
        parser.error("--model-root must contain Ref2VA/.")

    world_size = args.tp * args.ulysses
    if world_size > 1 and "LOCAL_RANK" not in os.environ:
        subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone",
                        f"--nproc-per-node={world_size}", "--module", "h3vsr.cli", *argv],
                       check=True)
        return
    from .pipeline import restore
    restore(args)


if __name__ == "__main__":
    main()
