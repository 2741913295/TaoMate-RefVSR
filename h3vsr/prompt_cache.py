"""Save and load precomputed Qwen3-VL text prompt embeddings for zero-text-encoder inference."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from digitalhuman_h3.model.text_encoder import HIDDEN_SIZE

DEFAULT_PROMPT_CACHE_FILENAME = "prompt_embeds.pt"

# Content-agnostic, quality-focused super-resolution prompt for robust use on arbitrary videos.
DEFAULT_GENERIC_PROMPT = (
    "Restore fine details, sharp edges, and natural textures at high resolution. "
    "Faithfully preserve the input video's original subjects, appearance, colors, "
    "lighting, motion, camera movement, and background consistently across all frames. "
    "Produce clean, realistic, temporally consistent video without artifacts or "
    "exaggerated sharpening."
)


def save_prompt_embeds(
    path: str | Path,
    text_hidden: torch.Tensor,
    text_tags: torch.Tensor,
    *,
    prompt: str,
    model_root: str | Path | None = None,
) -> Path:
    """Persist validated prompt embeddings to disk."""
    hidden = text_hidden.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    tags = text_tags.detach().to(device="cpu", dtype=torch.long).contiguous()
    _validate_prompt_tensors(hidden, tags)

    output_path = Path(path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format": "taomate_refvsr_prompt_embeds_v1",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "prompt": str(prompt),
        "has_reference_images": False,
        "text_hidden": hidden,
        "text_tags": tags,
        "hidden_shape": list(hidden.shape),
        "model_root": str(model_root) if model_root is not None else None,
    }
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(output_path)
    return output_path


def _validate_prompt_tensors(text_hidden: torch.Tensor, text_tags: torch.Tensor) -> None:
    if not isinstance(text_hidden, torch.Tensor) or not isinstance(text_tags, torch.Tensor):
        raise ValueError("Prompt cache must contain torch.Tensor entries 'text_hidden' and 'text_tags'.")
    if text_hidden.ndim != 2 or int(text_hidden.shape[0]) <= 0 or int(text_hidden.shape[1]) != HIDDEN_SIZE:
        raise ValueError(
            f"Expected text_hidden shape (L, {HIDDEN_SIZE}) with L > 0, got {tuple(text_hidden.shape)}."
        )
    if text_tags.ndim != 1 or int(text_tags.shape[0]) != int(text_hidden.shape[0]):
        raise ValueError(
            f"Expected text_tags shape ({text_hidden.shape[0]},), got {tuple(text_tags.shape)}."
        )


def load_prompt_embeds(path: str | Path) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Load and validate cached prompt embeddings on CPU."""
    cache_path = Path(path).expanduser().resolve(strict=True)
    payload = torch.load(cache_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"Prompt cache {cache_path} must be a dict payload.")
    if "text_hidden" not in payload or "text_tags" not in payload:
        raise ValueError(f"Prompt cache {cache_path} is missing 'text_hidden' or 'text_tags'.")
    hidden = payload["text_hidden"].to(device="cpu", dtype=torch.bfloat16).contiguous()
    tags = payload["text_tags"].to(device="cpu", dtype=torch.long).contiguous()
    _validate_prompt_tensors(hidden, tags)
    meta = {
        "cache_path": str(cache_path),
        "format": payload.get("format", "unknown"),
        "prompt": payload.get("prompt", ""),
        "has_reference_images": bool(payload.get("has_reference_images", False)),
        "token_count": int(hidden.shape[0]),
    }
    return hidden, tags, meta
