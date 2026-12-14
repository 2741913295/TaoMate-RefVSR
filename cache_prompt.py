"""Precompute generic (or custom) prompt embeddings once on CPU so inference skips the 62 GB text_encoder."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import torch

from digitalhuman_h3.distributed import ParallelContext, use_parallel_context
from digitalhuman_h3.model.components import partition_root
from digitalhuman_h3.model.text_encoder import MiniMaxH3TextEncoder, load_minimax_h3_text_weights
from h3vsr.monitoring import get_process_memory_bytes
from h3vsr.prompt_cache import (
    DEFAULT_GENERIC_PROMPT,
    DEFAULT_PROMPT_CACHE_FILENAME,
    save_prompt_embeds,
)

_DEFAULT_WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-root",
        type=Path,
        default=_DEFAULT_WEIGHTS_DIR,
        help=f"Directory containing Ref2VA/ (default: {_DEFAULT_WEIGHTS_DIR})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_DEFAULT_WEIGHTS_DIR / DEFAULT_PROMPT_CACHE_FILENAME,
        help=f"Output .pt path (default: {_DEFAULT_WEIGHTS_DIR / DEFAULT_PROMPT_CACHE_FILENAME})",
    )
    prompt_group = parser.add_mutually_exclusive_group()
    prompt_group.add_argument(
        "--prompt",
        help="Prompt text to cache (default: content-agnostic generic super-resolution prompt)",
    )
    prompt_group.add_argument(
        "--prompt-file",
        type=Path,
        help="UTF-8 file containing prompt text to cache",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Execution device for one-time encoding (default: cpu; safe for 24 GB GPU / 128 GB RAM)",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.prompt_file is not None:
        prompt = args.prompt_file.read_text(encoding="utf-8").strip()
    elif args.prompt is not None:
        prompt = args.prompt.strip()
    else:
        prompt = DEFAULT_GENERIC_PROMPT
    if not prompt:
        parser.error("Prompt text cannot be empty.")

    model_root = args.model_root
    if model_root.name == "Ref2VA":
        model_root = model_root.parent
    part_root = partition_root(model_root, "ref2va")
    device = torch.device(args.device)

    t0 = time.perf_counter()
    print(f"Loading tokenizer from {part_root / 'tokenizer'}", flush=True)
    transformers = __import__("transformers", fromlist=["AutoTokenizer"])
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        str(part_root / "tokenizer"), local_files_only=True
    )
    token_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if not token_ids:
        parser.error("Tokenizer produced zero tokens for the given prompt.")
    tags = torch.ones(len(token_ids), dtype=torch.long)

    print(
        f"Allocating MiniMaxH3TextEncoder (50 language layers) on {device} "
        f"({len(token_ids)} prompt tokens)...",
        flush=True,
    )
    context = ParallelContext()
    with torch.inference_mode(), use_parallel_context(context):
        encoder = MiniMaxH3TextEncoder.allocate(
            part_root / "text_encoder",
            device=device,
            context=context,
        )
        print(f"Allocation finished in {time.perf_counter() - t0:.1f}s. Loading weight shards...", flush=True)
        load_minimax_h3_text_weights(
            encoder,
            part_root / "text_encoder",
            on_shard_progress=lambda i, n, name: print(
                f"  [{i}/{n}] Loaded {name} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            ),
        )
        encoder.eval()
        t_load = time.perf_counter() - t0
        print(f"Text encoder loaded in {t_load:.2f}s. Encoding prompt on {device}...", flush=True)

        hidden = encoder.encode_ids(torch.tensor(token_ids, dtype=torch.long)).cpu()

    saved = save_prompt_embeds(
        args.output,
        hidden,
        tags,
        prompt=prompt,
        model_root=model_root,
    )
    elapsed = time.perf_counter() - t0
    _, peak_ram = get_process_memory_bytes()
    print(
        f"Saved prompt embeddings to {saved} | shape={tuple(hidden.shape)} "
        f"| elapsed={elapsed:.2f}s | peak RAM={peak_ram / (1024 ** 3):.2f} GB",
        flush=True,
    )


if __name__ == "__main__":
    main()
