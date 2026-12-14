"""Launch the persistent single-GPU TaoMate-RefVSR FastAPI service."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


def main(argv: list[str] | None = None) -> None:
    root = Path(__file__).resolve().parent
    default_weights = root / "weights"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--model-root", type=Path, default=default_weights, help="Directory containing Ref2VA/")
    parser.add_argument("--weights", type=Path, default=default_weights, help="Directory containing adapter/upsampler/prompt_embeds.pt")
    parser.add_argument("--prompt-embeds", type=Path, default=None, help="Optional custom cached prompt_embeds.pt")
    parser.add_argument("--storage-dir", type=Path, default=root / "outputs" / "service_jobs", help="Directory for queued uploads and outputs")
    parser.add_argument("--max-queue-size", type=int, default=20, help="Maximum waiting jobs in FIFO queue (default: 20)")
    parser.add_argument("--max-upload-mb", type=int, default=512, help="Maximum upload size per video in MiB (default: 512)")
    parser.add_argument("--job-ttl-sec", type=float, default=3600.0, help="Auto-cleanup TTL in seconds for finished jobs (default: 3600)")
    parser.add_argument("--vram-reserve-gb", type=float, default=3.0, help="Dedicated VRAM reserve in GiB (default: 3.0)")
    parser.add_argument("--dit-prefetch-blocks", type=int, default=1, help="DiT prefetch slots ahead (default: 1)")
    parser.add_argument("--device", default="cuda:0", help="Compute device (default: cuda:0)")
    args = parser.parse_args(argv)

    try:
        import uvicorn
        from h3vsr.server import create_app
    except ImportError as exc:
        print(
            "FastAPI service dependencies are missing. Install them with:\n"
            "  pip install fastapi uvicorn python-multipart",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    app = create_app(
        model_root=args.model_root,
        weights_dir=args.weights,
        prompt_embeds_path=args.prompt_embeds,
        storage_dir=args.storage_dir,
        max_queue_size=args.max_queue_size,
        max_upload_mb=args.max_upload_mb,
        job_ttl_sec=args.job_ttl_sec,
        vram_reserve_gb=args.vram_reserve_gb,
        prefetch_blocks=args.dit_prefetch_blocks,
        device=args.device,
        load_on_startup=True,
    )
    uvicorn.run(app, host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
