"""Prepare a 24 fps RGB source on the H3 VAE grid and preserve its audio track."""

from __future__ import annotations

import json
import math
import subprocess
from bisect import bisect_left
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class PreparedMedia:
    source: str
    work_dir: str
    source_wh: tuple[int, int]
    scale: int
    output_wh: tuple[int, int]
    pad_ltrb: tuple[int, int, int, int]
    crop_xywh: tuple[int, int, int, int]
    frame_count: int
    has_audio: bool
    geometry: dict
    color_info: dict[str, str] | None = None

    @classmethod
    def load(cls, work_dir):
        data = json.loads((Path(work_dir) / "media.json").read_text(encoding="utf-8"))
        data.setdefault("color_info", None)
        return cls(**data)

    @property
    def pixels_path(self):
        return Path(self.work_dir) / "source_rgb.npy"

    @property
    def pcm_path(self):
        return Path(self.work_dir) / "stereo.s16le"


def _probe(source, *args):
    result = subprocess.check_output(
        ["ffprobe", "-v", "error", *args, "-of", "json", str(source)]
    )
    return json.loads(result)


def resolve_color_info(video_stream: dict, width: int, height: int) -> dict[str, str]:
    """Preserve explicit source color tags; fall back to BT.709 (HD >=720p) or BT.601 (SD)."""
    is_hd = max(int(width), int(height)) >= 1280 or min(int(width), int(height)) >= 720
    default_cs = "bt709" if is_hd else "smpte170m"

    def _clean(val: object) -> str | None:
        if not isinstance(val, str):
            return None
        v = val.strip().lower()
        if not v or v in {"unknown", "unspecified", "reserved"}:
            return None
        return v

    color_space = _clean(video_stream.get("color_space")) or default_cs
    color_primaries = _clean(video_stream.get("color_primaries")) or (
        "bt709" if color_space == "bt709" else default_cs
    )
    color_transfer = _clean(video_stream.get("color_transfer")) or (
        "bt709" if color_space == "bt709" else default_cs
    )
    raw_range = _clean(video_stream.get("color_range"))
    color_range = "pc" if raw_range in {"pc", "full", "jpeg"} else "tv"
    return {
        "color_space": color_space,
        "color_primaries": color_primaries,
        "color_transfer": color_transfer,
        "color_range": color_range,
    }


def _nearest_index(timestamps, time):
    right = bisect_left(timestamps, time)
    if right == 0:
        return 0
    if right == len(timestamps):
        return right - 1
    return right if timestamps[right] - time <= time - timestamps[right - 1] + 1e-9 else right - 1


def prepare_media(source, *, work_dir, scale=2, output_wh=None, tight_align=False):
    """Stage source frames once on rank zero. Other ranks call PreparedMedia.load."""
    import av
    import numpy as np

    source = Path(source).expanduser().resolve(strict=True)
    work_dir = Path(work_dir).expanduser().resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    if not isinstance(scale, int) or scale < 1:
        raise ValueError("scale must be a positive integer")

    streams = _probe(source, "-show_streams")["streams"]
    video = next(s for s in streams if s["codec_type"] == "video")
    w, h = int(video["width"]), int(video["height"])
    has_audio = any(s["codec_type"] == "audio" for s in streams)
    frame_info = _probe(
        source, "-select_streams", "v:0", "-show_frames",
        "-show_entries", "frame=best_effort_timestamp_time,pkt_duration_time,duration_time",
    )["frames"]
    if not frame_info:
        raise ValueError(f"No video frames in {source}")
    times = [float(f["best_effort_timestamp_time"]) for f in frame_info]
    if video.get("duration") not in (None, "N/A"):
        duration = float(video["duration"])
    else:
        last = frame_info[-1]
        last_duration = last.get("duration_time") or last.get("pkt_duration_time")
        dt = times[-1] - times[-2] if len(times) > 1 else 1 / 24
        duration = times[-1] - times[0] + (float(last_duration) if last_duration else dt)
    count = max(1, round(duration * 24))
    selected = [_nearest_index(times, times[0] + i / 24) for i in range(count)]
    ow, oh = map(int, output_wh or (scale * w // 2 * 2, scale * h // 2 * 2))
    if min(ow, oh) < 2 or ow % 2 or oh % 2:
        raise ValueError("Output width and height must be positive even integers")
    # The VAE and 2x2 patch packing share an aligned canvas. The final crop can
    # include edge padding, e.g. when reproducing a published target aspect.
    align = (16 if scale % 2 == 0 else 32) if tight_align else 128
    cw = align * math.ceil(max(w, ow / scale) / align)
    ch = align * math.ceil(max(h, oh / scale) / align)
    left, top = (cw - w) // 2, (ch - h) // 2
    right, bottom = cw - w - left, ch - h - top
    native_frames = max(5, count + (5 - count) % 17)
    width, height = cw * scale, ch * scale
    if output_wh is None and ow == w * scale and oh == h * scale:
        # Exact scale-aligned crop origin guarantees zero sub-pixel shift even if cw-w were odd.
        crop_x, crop_y = left * scale, top * scale
    else:
        crop_x, crop_y = (width - ow) // 2, (height - oh) // 2
    geometry = dict(width=width, height=height, frame_count=native_frames, fps=24,
                    video_latent_t=5 * ((native_frames - 5) // 17) + 2,
                    video_latent_h=height // 16, video_latent_w=width // 16,
                    audio_latent_t=round(native_frames * 40 / 24))
    media = PreparedMedia(
        str(source), str(work_dir), (w, h), scale, (ow, oh), (left, top, right, bottom),
        (crop_x, crop_y, ow, oh), count, has_audio, geometry,
        color_info=resolve_color_info(video, w, h),
    )
    pixels = np.lib.format.open_memmap(
        media.pixels_path, mode="w+", dtype=np.uint8, shape=(native_frames, ch, cw, 3)
    )
    try:
        pos = 0
        with av.open(str(source)) as container:
            for i, frame in enumerate(container.decode(video=0)):
                if i != selected[pos]:
                    continue
                padded = np.pad(frame.to_ndarray(format="rgb24"),
                                ((top, bottom), (left, right), (0, 0)), mode="edge")
                while pos < count and selected[pos] == i:
                    pixels[pos] = padded
                    pos += 1
                if pos == count:
                    break
        if pos != count:
            raise ValueError(f"Decoded {pos} of {count} requested frames")
        pixels[count:] = pixels[count - 1]
        pixels.flush()
    finally:
        pixels._mmap.close()

    length = round(native_frames * 32_000 / 24) * 4
    with media.pcm_path.open("wb") as f:
        if has_audio:
            subprocess.run(
                ["ffmpeg", "-nostdin", "-v", "error", "-i", str(source), "-map", "0:a:0",
                 "-t", str(count / 24), "-ac", "2", "-ar", "32000", "-f", "s16le", "pipe:1"],
                stdout=f, check=True,
            )
        f.truncate(length)
    (work_dir / "media.json").write_text(
        json.dumps(asdict(media), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return media
