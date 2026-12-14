"""Persistent memory-resident dual-phase batch video restoration with watchdog supervision.

Architecture:
- Supervisor process launches a single persistent worker process that loads the 62 GB H3 DiT
  (FP32-merged LoRA), Video/Audio VAEs, latent upsampler, and pre-refined prompt embeddings into
  host RAM ONCE, then executes all feasible videos in Phase 1 (One_step, steps=1) followed
  seamlessly by Phase 2 (Two_step, steps=2) with zero model reload between clips or phases.
- Fastest-first scheduling: videos within each phase are sorted by estimated runtime ascending.
- Output layout per video `a.mp4`:
    <output_root>/One_step/a/a.mp4
    <output_root>/One_step/a/a.metrics.json
    <output_root>/One_step/a/a.log
    <output_root>/Two_step/a/a.mp4
    <output_root>/Two_step/a/a.metrics.json
    <output_root>/Two_step/a/a.log
  plus `<output_root>/batch_summary.json` and `<output_root>/batch_supervisor.log`.
- Dual-layer per-video timeout protection (default 3600s soft + 180s hard grace):
  1. Cooperative soft timeout checks at every DiT block and VAE decode chunk boundary abort
     an overtime video cleanly without reloading the 62 GB model.
  2. External watchdog supervisor hard-kills (`taskkill /F /T`) the worker tree if a task ever
     deadlocks past `timeout + grace`, cleans partial MP4s, records `hard_timeout`, and
     automatically restarts the worker at the next pending video.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import torch

from digitalhuman_h3.model.architecture import (
    MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT,
    MiniMaxH3Architecture,
)
from h3vsr.offload import InferenceTimeoutError
from h3vsr.pipeline import select_attention_head_groups
from h3vsr.session import RefVSRSession

_VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".ts", ".flv"})
_DEFAULT_WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
_DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parent / "outputs"

_PHASE_SPEC: dict[str, tuple[str, int]] = {
    "one": ("One_step", 1),
    "two": ("Two_step", 2),
}


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _split_tiles_count(length: int, tile_size: int = 256, overlap_min: int = 64) -> int:
    if tile_size >= length:
        return 1
    n = math.ceil(length / tile_size)
    while tile_size * n - overlap_min * (n - 1) - length < 0:
        n += 1
    return n


def _probe_video(path: Path) -> dict[str, Any]:
    raw = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]
    )
    info = json.loads(raw)
    streams = info.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise ValueError(f"No video stream found in {path}")
    w = int(video["width"])
    h = int(video["height"])
    dur_val = video.get("duration")
    if dur_val in (None, "N/A"):
        dur_val = info.get("format", {}).get("duration")
    duration = float(dur_val) if dur_val not in (None, "N/A") else 0.0
    if duration <= 0.0:
        frames = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_frames",
                    "-show_entries",
                    "frame=best_effort_timestamp_time,pkt_duration_time,duration_time",
                    "-of",
                    "json",
                    str(path),
                ]
            )
        ).get("frames", [])
        if not frames:
            raise ValueError(f"No video frames found in {path}")
        times = [float(f["best_effort_timestamp_time"]) for f in frames]
        last = frames[-1]
        last_dur = last.get("duration_time") or last.get("pkt_duration_time")
        dt = times[-1] - times[-2] if len(times) > 1 else 1.0 / 24.0
        duration = times[-1] - times[0] + (float(last_dur) if last_dur else dt)
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    return {"width": w, "height": h, "duration_sec": duration, "has_audio": has_audio}


def _preflight_video(
    meta: dict[str, Any],
    *,
    scale: int,
    tight_align: bool,
    budget_bytes: int | None,
    prompt_tokens: int = 58,
) -> dict[str, Any]:
    w, h = meta["width"], meta["height"]
    duration = meta["duration_sec"]
    count = max(1, round(duration * 24.0))
    align = (16 if scale % 2 == 0 else 32) if tight_align else 128
    cw = align * math.ceil(w / align)
    ch = align * math.ceil(h / align)
    native_frames = max(5, count + (5 - count) % 17)
    width, height = cw * scale, ch * scale
    lat_t = 5 * ((native_frames - 5) // 17) + 2
    lat_h, lat_w = height // 16, width // 16
    audio_t = round(native_frames * 40 / 24)
    video_tokens = lat_t * (lat_h // 2) * (lat_w // 2)
    used = video_tokens + audio_t * 2 + prompt_tokens
    alignment = MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT
    packed_tokens = (used + alignment - 1) // alignment * alignment

    arch = MiniMaxH3Architecture()
    feasible = True
    head_groups = 1
    skip_reason = None
    if budget_bytes is not None:
        try:
            head_groups = select_attention_head_groups(packed_tokens, budget_bytes)
        except RuntimeError as exc:
            feasible = False
            head_groups = 0
            skip_reason = str(exc)

    if feasible:
        group_inner = (arch.num_attention_heads // max(1, head_groups)) * arch.attention_head_dim
        if head_groups <= 1:
            act_gb = packed_tokens * 2 * (arch.hidden_size + 4 * group_inner) / (1 << 30)
        else:
            act_gb = packed_tokens * 2 * (2 * arch.hidden_size + 4 * group_inner) / (1 << 30)
        est_peak_gb = round(act_gb + 3.6, 2)
    else:
        est_peak_gb = round(packed_tokens * 2 * (2 * arch.hidden_size + 4 * 128) / (1 << 30) + 3.6, 2)

    # Calibrated RTX 4090 D runtime estimate (green-light persistent mode, seconds)
    enc_chunks = math.ceil(native_frames / 17)
    enc_tiles = _split_tiles_count(cw) * _split_tiles_count(ch)
    t_enc = enc_chunks * enc_tiles * 0.215 + 1.5
    t_up = 5.2 * (lat_t * lat_h * lat_w) / (37 * 96 * 176)
    r = packed_tokens / 156800.0
    hg_overhead = 1.0 if head_groups <= 1 else (1.03 if head_groups == 2 else (1.08 if head_groups == 4 else 1.18))
    t_denoise_2 = (515.0 * (r ** 2) + 85.0 * r) * hg_overhead
    t_denoise_1 = t_denoise_2 * 0.5
    dec_chunks = max(1, (lat_t + 3) // 5 - 1) if lat_t > 7 else 1
    dec_tiles = _split_tiles_count(width) * _split_tiles_count(height)
    t_dec = dec_chunks * dec_tiles * 0.115 + 2.0
    est_1step_sec = round(1.5 + t_enc + t_up + t_denoise_1 + t_dec, 1)
    est_2step_sec = round(1.5 + t_enc + t_up + t_denoise_2 + t_dec, 1)

    return {
        "source_wh": [w, h],
        "output_wh": [scale * w // 2 * 2, scale * h // 2 * 2],
        "canvas_wh": [cw, ch],
        "duration_sec": round(duration, 3),
        "frame_count": count,
        "has_audio": bool(meta["has_audio"]),
        "latent_thw": [lat_t, lat_h, lat_w],
        "packed_tokens": packed_tokens,
        "head_groups": head_groups,
        "feasible": feasible,
        "est_peak_vram_gb": est_peak_gb,
        "est_1step_sec": est_1step_sec,
        "est_2step_sec": est_2step_sec,
        "skip_reason": skip_reason,
    }


def _estimate_windows_budget_bytes(device: torch.device, vram_reserve_gb: float) -> int | None:
    if os.name != "nt" or device.type != "cuda" or not torch.cuda.is_available():
        return None
    free, total = torch.cuda.mem_get_info(device)
    reserved = torch.cuda.memory_reserved(device)
    prev = torch.cuda.get_per_process_memory_fraction(device)
    return min(int(prev * total), free + reserved - int(vram_reserve_gb * (1 << 30)))


def _parse_phases(raw: str) -> list[tuple[str, int]]:
    parts = [p.strip().lower() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("--phases must specify at least one of: one, two")
    result: list[tuple[str, int]] = []
    seen: set[str] = set()
    for p in parts:
        if p not in _PHASE_SPEC:
            raise ValueError(f"Unsupported phase {p!r}; choose from 'one', 'two' (e.g. 'one,two')")
        if p not in seen:
            seen.add(p)
            result.append(_PHASE_SPEC[p])
    return result


def _task_paths(output_root: Path, phase_dir: str, stem: str) -> tuple[Path, Path, Path, Path]:
    sub = output_root / phase_dir / stem
    mp4 = sub / f"{stem}.mp4"
    metrics = sub / f"{stem}.metrics.json"
    log = sub / f"{stem}.log"
    return sub, mp4, metrics, log


def _cleanup_partial_mp4(mp4_path: Path) -> None:
    mp4_path.unlink(missing_ok=True)
    if mp4_path.parent.is_dir():
        for tmp in mp4_path.parent.glob(f".{mp4_path.name}.*"):
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass


def _load_prior_task_index(summary_path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    data = _read_json_safe(summary_path)
    if not data:
        return {}
    index: dict[tuple[str, str], dict[str, Any]] = {}
    for item in data.get("tasks", []):
        if isinstance(item, dict) and "phase" in item and "stem" in item:
            index[(str(item["phase"]), str(item["stem"]))] = item
    return index


def _build_task_plan(
    *,
    candidates: list[Path],
    output_root: Path,
    phases: list[tuple[str, int]],
    scale: int,
    tight_align: bool,
    budget_bytes: int | None,
    timeout_sec: float,
    resume: bool,
    skip_oversized: bool,
    preskip_over_timeout: bool,
    skip_previous_timeouts: bool,
    limit: int,
    summary_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    prior_index = _load_prior_task_index(summary_path)
    probed: list[tuple[Path, dict[str, Any]]] = []
    probe_errors: list[dict[str, Any]] = []
    seen_stems: set[str] = set()

    for src in candidates:
        if src.stem in seen_stems:
            raise ValueError(
                f"Duplicate video stem {src.stem!r} in {src.parent}; rename colliding extensions."
            )
        seen_stems.add(src.stem)
        try:
            meta = _probe_video(src)
            pf = _preflight_video(
                meta,
                scale=scale,
                tight_align=tight_align,
                budget_bytes=budget_bytes,
            )
            probed.append((src, pf))
        except Exception as exc:
            probe_errors.append(
                {
                    "name": src.name,
                    "stem": src.stem,
                    "input": str(src),
                    "status": "probe_failed",
                    "error": str(exc),
                }
            )

    all_tasks: list[dict[str, Any]] = []
    pending_tasks: list[dict[str, Any]] = []

    for phase_dir, steps in phases:
        est_key = "est_1step_sec" if steps == 1 else "est_2step_sec"
        # Fastest-first ordering within each phase!
        ordered = sorted(
            probed,
            key=lambda pair: (
                not pair[1]["feasible"],
                pair[1][est_key],
                pair[1]["packed_tokens"],
                pair[0].name.lower(),
            ),
        )
        phase_pending: list[dict[str, Any]] = []
        for src, pf in ordered:
            sub_dir, mp4_path, metrics_path, log_path = _task_paths(output_root, phase_dir, src.stem)
            prior = prior_index.get((phase_dir, src.stem))
            prior_metrics = _read_json_safe(metrics_path)
            task: dict[str, Any] = {
                "phase": phase_dir,
                "steps": steps,
                "name": src.name,
                "stem": src.stem,
                "input": str(src),
                "output_dir": str(sub_dir),
                "output_mp4": str(mp4_path),
                "metrics_json": str(metrics_path),
                "log_file": str(log_path),
                "est_sec": pf[est_key],
                **pf,
            }

            if resume and mp4_path.is_file() and mp4_path.stat().st_size > 0:
                if prior and prior.get("status") == "succeeded":
                    task.update(
                        {
                            k: prior[k]
                            for k in (
                                "status",
                                "started_at",
                                "finished_at",
                                "elapsed_sec",
                                "peak_vram_allocated_gb",
                                "peak_vram_reserved_gb",
                                "peak_ram_gb",
                                "denoise_sec",
                                "decode_sec",
                                "ping_pong_slots",
                            )
                            if k in prior
                        }
                    )
                else:
                    task["status"] = "skipped_existing"
                    if prior_metrics:
                        task["elapsed_sec"] = prior_metrics.get("total_inference_sec")
            elif skip_oversized and not pf["feasible"]:
                task["status"] = "skipped_oversized_vram"
            elif (
                preskip_over_timeout
                and timeout_sec > 0
                and pf["est_1step_sec"] > timeout_sec
            ):
                task["status"] = "skipped_est_timeout"
                task["skip_reason"] = (
                    f"Estimated even 1-step ({pf['est_1step_sec']/60:.1f} min) exceeds "
                    f"per-video timeout ({timeout_sec/60:.1f} min)"
                )
            elif skip_previous_timeouts and (
                (prior_metrics and prior_metrics.get("status") in {"timeout", "hard_timeout"})
                or (prior and prior.get("status") in {"timeout", "hard_timeout", "crashed"})
            ):
                prev_st = (
                    prior_metrics.get("status")
                    if (prior_metrics and prior_metrics.get("status") in {"timeout", "hard_timeout"})
                    else prior.get("status")
                )
                task["status"] = prev_st
                task["error"] = (
                    (prior_metrics or {}).get("error")
                    or (prior or {}).get("error")
                    or f"Previously ended with {prev_st}"
                )
            else:
                task["status"] = "pending"
                phase_pending.append(task)
            all_tasks.append(task)

        if limit > 0 and len(phase_pending) > limit:
            for extra in phase_pending[limit:]:
                extra["status"] = "skipped_limit"
            phase_pending = phase_pending[:limit]
        pending_tasks.extend(phase_pending)

    return all_tasks, pending_tasks, probe_errors


def _summarize_counts(all_tasks: list[dict[str, Any]], probe_errors: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {
        "total_tasks": len(all_tasks),
        "probe_failed": len(probe_errors),
    }
    for task in all_tasks:
        st = str(task.get("status", "unknown"))
        counts[st] = counts.get(st, 0) + 1
    return counts


def _make_session(args: argparse.Namespace, device: torch.device) -> Any:
    override = os.environ.get("H3VSR_BATCH_TEST_SESSION", "").strip()
    if override:
        mod_name, _, func_name = override.partition(":")
        mod = importlib.import_module(mod_name)
        factory = getattr(mod, func_name)
        return factory(args, device)
    return RefVSRSession(
        model_root=args.model_root,
        weights_dir=args.weights,
        prompt_embeds_path=args.prompt_embeds,
        device=device,
        vram_reserve_gb=args.vram_reserve_gb,
        prefetch_blocks=args.prefetch_blocks,
        eager_load=True,
    )


def _run_worker(args: argparse.Namespace) -> int:
    input_dir = args.input_dir.expanduser().resolve(strict=True)
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    phases = _parse_phases(args.phases)
    for phase_dir, _ in phases:
        (output_root / phase_dir).mkdir(parents=True, exist_ok=True)

    summary_path = output_root / "batch_summary.json"
    heartbeat_path = Path(args.heartbeat_file).expanduser().resolve() if args.heartbeat_file else None

    def write_hb(state: str, **extra: Any) -> None:
        if heartbeat_path is None:
            return
        payload = {"state": state, "pid": os.getpid(), "updated_at": time.time(), "updated_iso": _now_iso(), **extra}
        try:
            _atomic_write_json(heartbeat_path, payload)
        except OSError:
            pass

    candidates = sorted(
        p for p in input_dir.glob(args.pattern)
        if p.is_file() and p.suffix.lower() in _VIDEO_EXTENSIONS
    )
    if not candidates:
        print(f"[Batch] No video files matched {args.pattern!r} in {input_dir}", flush=True)
        write_hb("completed")
        return 1

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    budget_bytes = (
        None
        if os.environ.get("H3VSR_BATCH_TEST_SESSION")
        else _estimate_windows_budget_bytes(device, args.vram_reserve_gb)
    )

    all_tasks, pending_tasks, probe_errors = _build_task_plan(
        candidates=candidates,
        output_root=output_root,
        phases=phases,
        scale=args.scale,
        tight_align=args.tight_align,
        budget_bytes=budget_bytes,
        timeout_sec=args.timeout_sec,
        resume=args.resume,
        skip_oversized=args.skip_oversized,
        preskip_over_timeout=args.preskip_over_timeout,
        skip_previous_timeouts=args.skip_previous_timeouts,
        limit=args.limit,
        summary_path=summary_path,
    )

    if args.dry_run:
        budget_gib = (budget_bytes / (1 << 30)) if budget_bytes is not None else None
        print(
            f"[Batch] Found {len(candidates)} videos in {input_dir} | "
            f"phases={[p[0] for p in phases]} scale={args.scale}x tight_align={args.tight_align} "
            f"timeout={args.timeout_sec:.0f}s encoder={args.encoder} "
            f"vram_budget={f'{budget_gib:.2f} GiB' if budget_gib else 'uncapped'}",
            flush=True,
        )
        print(f"[Batch] Counts: {_summarize_counts(all_tasks, probe_errors)}", flush=True)
        for phase_dir, _ in phases:
            p_tasks = [t for t in all_tasks if t["phase"] == phase_dir]
            p_run = [t for t in p_tasks if t["status"] == "pending"]
            p_skip = [t for t in p_tasks if t["status"] != "pending"]
            est_hr = sum(t["est_sec"] for t in p_run) / 3600.0
            print(f"\n=== Phase {phase_dir}: to_run={len(p_run)} (est {est_hr:.2f} hr), skipped={len(p_skip)} ===", flush=True)
            for idx, t in enumerate(p_run, 1):
                print(
                    f"  [{idx:02d}/{len(p_run):02d}] {t['name']:42s} "
                    f"{t['source_wh'][0]:4d}x{t['source_wh'][1]:<4d} {t['duration_sec']:5.2f}s "
                    f"| tok={t['packed_tokens']:7,d} hg={t['head_groups']:2d} "
                    f"| est={t['est_sec']/60:5.1f}m -> {phase_dir}/{t['stem']}/{t['stem']}.mp4",
                    flush=True,
                )
            if p_skip:
                print(f"  Skipped in {phase_dir}:", flush=True)
                for t in p_skip:
                    print(f"    - {t['name']} [{t['status']}] ({t.get('skip_reason') or t.get('error') or ''})", flush=True)
        return 0

    existing_summary = _read_json_safe(summary_path)
    summary: dict[str, Any] = {
        "started_at": (existing_summary or {}).get("started_at") or _now_iso(),
        "updated_at": _now_iso(),
        "finished_at": None,
        "input_dir": str(input_dir),
        "output_root": str(output_root),
        "config": {
            "phases": [p[0] for p in phases],
            "scale": args.scale,
            "sigma": args.sigma,
            "seed": args.seed,
            "encoder": args.encoder,
            "tight_align": bool(args.tight_align),
            "color_fix": bool(args.color_fix),
            "vram_reserve_gb": float(args.vram_reserve_gb),
            "prefetch_blocks": int(args.prefetch_blocks),
            "timeout_sec": float(args.timeout_sec),
            "hard_grace_sec": float(args.hard_grace_sec),
        },
        "model_load_sec": (existing_summary or {}).get("model_load_sec"),
        "counts": _summarize_counts(all_tasks, probe_errors),
        "probe_errors": probe_errors,
        "tasks": all_tasks,
    }
    _atomic_write_json(summary_path, summary)

    if not pending_tasks:
        print("[Batch] Nothing left to run; all eligible tasks are complete or skipped.", flush=True)
        summary["finished_at"] = _now_iso()
        summary["updated_at"] = _now_iso()
        _atomic_write_json(summary_path, summary)
        write_hb("completed")
        return 0

    write_hb("loading_model", total_pending=len(pending_tasks))
    print(f"[Batch Worker PID={os.getpid()}] Loading models into RAM once for {len(pending_tasks)} pending tasks...", flush=True)
    session = _make_session(args, device)
    summary["model_load_sec"] = round(float(getattr(session, "load_elapsed_sec", 0.0)), 2)
    summary["updated_at"] = _now_iso()
    _atomic_write_json(summary_path, summary)
    write_hb("between_tasks")

    batch_t0 = time.perf_counter()
    try:
        for idx, task in enumerate(pending_tasks, 1):
            src = Path(task["input"])
            sub_dir = Path(task["output_dir"])
            mp4_path = Path(task["output_mp4"])
            metrics_path = Path(task["metrics_json"])
            log_path = Path(task["log_file"])
            sub_dir.mkdir(parents=True, exist_ok=True)
            _cleanup_partial_mp4(mp4_path)

            print(
                f"\n[Batch {idx}/{len(pending_tasks)}] [{task['phase']}] {src.name} "
                f"({task['source_wh'][0]}x{task['source_wh'][1]} -> {task['output_wh'][0]}x{task['output_wh'][1]}, "
                f"{task['duration_sec']:.2f}s, tok={task['packed_tokens']:,}, hg={task['head_groups']}, "
                f"est={task['est_sec']/60:.1f}m, timeout={args.timeout_sec:.0f}s)",
                flush=True,
            )
            task["status"] = "running"
            task["started_at"] = _now_iso()
            summary["counts"] = _summarize_counts(all_tasks, probe_errors)
            summary["updated_at"] = _now_iso()
            _atomic_write_json(summary_path, summary)

            task_started_epoch = time.time()
            write_hb(
                "running_task",
                phase=task["phase"],
                stem=task["stem"],
                name=task["name"],
                steps=task["steps"],
                started_at=task_started_epoch,
                output_dir=str(sub_dir),
                mp4_path=str(mp4_path),
                metrics_path=str(metrics_path),
                log_path=str(log_path),
                stage="starting",
            )

            def on_stage(stage: str, detail: str) -> None:
                write_hb(
                    "running_task",
                    phase=task["phase"],
                    stem=task["stem"],
                    name=task["name"],
                    steps=task["steps"],
                    started_at=task_started_epoch,
                    output_dir=str(sub_dir),
                    mp4_path=str(mp4_path),
                    metrics_path=str(metrics_path),
                    log_path=str(log_path),
                    stage=stage,
                    detail=detail,
                )

            t0 = time.perf_counter()
            try:
                report = session.restore_video(
                    src,
                    mp4_path,
                    scale=args.scale,
                    steps=int(task["steps"]),
                    sigma=args.sigma,
                    seed=args.seed,
                    encoder=args.encoder,
                    tight_align=args.tight_align,
                    color_fix=args.color_fix,
                    work_dir=args.work_dir,
                    metrics_path=metrics_path,
                    log_path=log_path,
                    stage_callback=on_stage,
                    timeout_sec=args.timeout_sec if args.timeout_sec > 0 else None,
                )
                elapsed = time.perf_counter() - t0
                mem = report.get("memory", {})
                stages = report.get("stages", {})
                task["status"] = "succeeded"
                task["elapsed_sec"] = round(elapsed, 2)
                task["peak_vram_allocated_gb"] = mem.get("peak_vram_allocated_gb")
                task["peak_vram_reserved_gb"] = mem.get("peak_vram_reserved_gb")
                task["peak_ram_gb"] = mem.get("peak_ram_gb")
                task["denoise_sec"] = stages.get("denoise_latents", {}).get("elapsed_sec")
                task["decode_sec"] = stages.get("decode_and_mux", {}).get("elapsed_sec")
                task["ping_pong_slots"] = report.get("metadata", {}).get("dit_offload", {}).get("ping_pong_slots")
                total_min = (time.perf_counter() - batch_t0) / 60.0
                print(
                    f"[Batch {idx}/{len(pending_tasks)}] DONE [{task['phase']}] {src.name} in {elapsed:.1f}s "
                    f"(peak VRAM {task['peak_vram_allocated_gb']} GiB, RAM {task['peak_ram_gb']} GiB | "
                    f"worker elapsed {total_min:.1f}m)",
                    flush=True,
                )
            except InferenceTimeoutError as exc:
                elapsed = time.perf_counter() - t0
                _cleanup_partial_mp4(mp4_path)
                task["status"] = "timeout"
                task["elapsed_sec"] = round(elapsed, 2)
                task["error"] = str(exc)
                print(
                    f"[Batch {idx}/{len(pending_tasks)}] TIMEOUT [{task['phase']}] {src.name} after {elapsed:.1f}s: {exc}",
                    flush=True,
                )
            except Exception as exc:
                elapsed = time.perf_counter() - t0
                _cleanup_partial_mp4(mp4_path)
                task["status"] = "failed"
                task["elapsed_sec"] = round(elapsed, 2)
                task["error"] = f"{type(exc).__name__}: {exc}"
                print(
                    f"[Batch {idx}/{len(pending_tasks)}] FAILED [{task['phase']}] {src.name} after {elapsed:.1f}s: {task['error']}",
                    flush=True,
                )
            task["finished_at"] = _now_iso()
            summary["counts"] = _summarize_counts(all_tasks, probe_errors)
            summary["updated_at"] = _now_iso()
            _atomic_write_json(summary_path, summary)
            write_hb("between_tasks")
    finally:
        try:
            session.close()
        except Exception:
            pass
        summary["counts"] = _summarize_counts(all_tasks, probe_errors)
        summary["updated_at"] = _now_iso()
        if all(t.get("status") != "pending" and t.get("status") != "running" for t in all_tasks):
            summary["finished_at"] = _now_iso()
        _atomic_write_json(summary_path, summary)

    write_hb("completed")
    print(f"\n[Batch Worker] Finished. Counts: {summary['counts']} | summary: {summary_path}", flush=True)
    return 0


def _kill_process_tree(proc: subprocess.Popen[Any]) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    try:
        proc.kill()
    except OSError:
        pass
    try:
        proc.wait(timeout=10.0)
    except subprocess.TimeoutExpired:
        pass


def _record_supervisor_termination(
    *,
    summary_path: Path,
    hb: dict[str, Any],
    status: str,
    reason: str,
    elapsed_sec: float,
) -> None:
    mp4_str = hb.get("mp4_path")
    metrics_str = hb.get("metrics_path")
    log_str = hb.get("log_path")
    if mp4_str:
        _cleanup_partial_mp4(Path(mp4_str))
    if log_str:
        log_path = Path(log_str)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] [Supervisor] {status}: {reason}\n")
    if metrics_str:
        metrics_path = Path(metrics_str)
        existing = _read_json_safe(metrics_path) or {}
        if existing.get("status") not in {"succeeded", "timeout", "failed"}:
            payload = {
                "status": status,
                "error": reason,
                "started_at": existing.get("started_at"),
                "finished_at": _now_iso(),
                "total_inference_sec": round(elapsed_sec, 4),
                "memory": existing.get("memory", {}),
                "stages": existing.get("stages", {}),
                "denoise_steps_sec": existing.get("denoise_steps_sec", {}),
                "metadata": {
                    **existing.get("metadata", {}),
                    "phase": hb.get("phase"),
                    "video": hb.get("name"),
                    "steps": hb.get("steps"),
                    "terminated_by": "supervisor_watchdog",
                },
            }
            _atomic_write_json(metrics_path, payload)

    summary = _read_json_safe(summary_path)
    if summary and isinstance(summary.get("tasks"), list):
        phase = hb.get("phase")
        stem = hb.get("stem")
        for task in summary["tasks"]:
            if task.get("phase") == phase and task.get("stem") == stem:
                task["status"] = status
                task["elapsed_sec"] = round(elapsed_sec, 2)
                task["error"] = reason
                task["finished_at"] = _now_iso()
                break
        summary["counts"] = _summarize_counts(summary["tasks"], summary.get("probe_errors", []))
        summary["updated_at"] = _now_iso()
        _atomic_write_json(summary_path, summary)


def _run_supervisor(args: argparse.Namespace, raw_argv: list[str]) -> int:
    output_root = args.output_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / "batch_summary.json"
    heartbeat_path = output_root / ".batch_heartbeat.json"
    sup_log_path = output_root / "batch_supervisor.log"

    def slog(msg: str) -> None:
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with sup_log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    worker_cmd = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        *raw_argv,
        "--worker",
        "--heartbeat-file",
        str(heartbeat_path),
    ]
    hard_limit_sec = (args.timeout_sec + args.hard_grace_sec) if args.timeout_sec > 0 else None
    load_limit_sec = max(600.0, args.timeout_sec) if args.timeout_sec > 0 else None
    poll_sec = max(0.05, float(args.watchdog_poll_sec))
    max_restarts = max(1, int(args.max_restarts))
    restart_cooldown = max(0.1, float(args.restart_cooldown_sec))

    restarts = 0
    consecutive_no_progress = 0
    proc: subprocess.Popen[Any] | None = None

    try:
        while True:
            heartbeat_path.unlink(missing_ok=True)
            slog(f"[Supervisor] Launching worker (attempt #{restarts + 1})")
            proc = subprocess.Popen(worker_cmd)
            launch_mono = time.monotonic()
            active_key: tuple[str, str] | None = None
            active_start_mono = launch_mono
            last_hb: dict[str, Any] = {}
            progressed_this_run = False
            hard_killed = False

            while proc.poll() is None:
                time.sleep(poll_sec)
                hb = _read_json_safe(heartbeat_path)
                if hb and hb.get("pid") == proc.pid:
                    last_hb = hb
                    state = hb.get("state")
                    if state == "running_task":
                        key = (str(hb.get("phase", "")), str(hb.get("stem", "")))
                        if key != active_key:
                            if active_key is not None:
                                progressed_this_run = True
                            active_key = key
                            active_start_mono = time.monotonic()
                        elapsed = time.monotonic() - active_start_mono
                        if hard_limit_sec is not None and elapsed > hard_limit_sec:
                            reason = (
                                f"Hard-killed by watchdog after {elapsed:.1f}s "
                                f"(limit={args.timeout_sec:.0f}s + grace={args.hard_grace_sec:.0f}s)"
                            )
                            slog(
                                f"[Supervisor] HARD TIMEOUT on {key[0]}/{key[1]} "
                                f"(PID={proc.pid}, {elapsed:.1f}s) -> killing worker tree"
                            )
                            _kill_process_tree(proc)
                            _record_supervisor_termination(
                                summary_path=summary_path,
                                hb=hb,
                                status="hard_timeout",
                                reason=reason,
                                elapsed_sec=elapsed,
                            )
                            hard_killed = True
                            progressed_this_run = True
                            break
                    elif state in {"between_tasks", "completed"}:
                        if active_key is not None:
                            progressed_this_run = True
                        active_key = None
                    elif state == "loading_model":
                        load_elapsed = time.monotonic() - launch_mono
                        if load_limit_sec is not None and load_elapsed > load_limit_sec:
                            slog(
                                f"[Supervisor] Model load exceeded {load_limit_sec:.0f}s -> killing worker"
                            )
                            _kill_process_tree(proc)
                            hard_killed = True
                            break

            rc = proc.poll()
            if hard_killed:
                restarts += 1
                slog(f"[Supervisor] Waiting {restart_cooldown:.1f}s before auto-restarting worker for next video...")
                time.sleep(restart_cooldown)
                continue

            if rc == 0:
                slog("[Supervisor] Worker exited cleanly (rc=0). Batch complete.")
                heartbeat_path.unlink(missing_ok=True)
                return 0

            # Unexpected crash
            slog(f"[Supervisor] Worker exited unexpectedly with rc={rc}")
            if last_hb.get("state") == "running_task":
                elapsed = time.monotonic() - active_start_mono
                _record_supervisor_termination(
                    summary_path=summary_path,
                    hb=last_hb,
                    status="crashed",
                    reason=f"Worker process crashed unexpectedly (rc={rc}) after {elapsed:.1f}s",
                    elapsed_sec=elapsed,
                )
                progressed_this_run = True

            if progressed_this_run:
                consecutive_no_progress = 0
            else:
                consecutive_no_progress += 1

            restarts += 1
            if consecutive_no_progress >= max_restarts:
                slog(
                    f"[Supervisor] Aborting after {consecutive_no_progress} consecutive crashes without progress."
                )
                return rc if rc is not None else 1
            slog(f"[Supervisor] Restarting worker in {restart_cooldown:.1f}s to continue remaining videos...")
            time.sleep(restart_cooldown)
    except KeyboardInterrupt:
        slog("[Supervisor] KeyboardInterrupt received; terminating worker cleanly...")
        if proc is not None:
            _kill_process_tree(proc)
        return 130


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path, help="Folder of input videos")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=_DEFAULT_OUTPUT_ROOT,
        help=f"Root output folder containing One_step/ and Two_step/ (default: {_DEFAULT_OUTPUT_ROOT})",
    )
    parser.add_argument(
        "--phases",
        type=str,
        default="one,two",
        help="Comma-separated phases to run in order: 'one,two' (default), 'one', or 'two'",
    )
    parser.add_argument("--model-root", type=Path, default=_DEFAULT_WEIGHTS_DIR, help="Path to MiniMax-H3 weights/")
    parser.add_argument("--weights", type=Path, default=_DEFAULT_WEIGHTS_DIR, help="Path to RAW adapter/upsampler dir")
    parser.add_argument("--prompt-embeds", type=Path, default=None, help="Cached prompt_embeds.pt path")
    parser.add_argument("--scale", type=int, default=2, choices=(2, 3, 4), help="Super-resolution scale (default: 2)")
    parser.add_argument("--sigma", type=float, default=0.5, help="Initial noise sigma in (0, 1] (default: 0.5)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--encoder", choices=("libx264", "nvenc"), default="libx264", help="MP4 video encoder")
    parser.add_argument(
        "--tight-align",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use 16px (even scale) / 32px (odd scale) canvas alignment (default: True)",
    )
    parser.add_argument(
        "--color-fix",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply low-frequency color/luminance alignment to match the source video (default: True)",
    )
    parser.add_argument(
        "--vram-reserve-gb",
        type=float,
        default=3.0,
        help="Windows VRAM allocator headroom in GiB (default: 3.0)",
    )
    parser.add_argument("--prefetch-blocks", type=int, default=1, help="DiT async prefetch depth (default: 1)")
    parser.add_argument(
        "--timeout-sec",
        type=float,
        default=3600.0,
        help="Per-video soft timeout in seconds; 0 disables timeout (default: 3600 = 1 hour)",
    )
    parser.add_argument(
        "--hard-grace-sec",
        type=float,
        default=180.0,
        help="Extra grace seconds after --timeout-sec before watchdog hard-kills a deadlocked worker (default: 180)",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip tasks whose output MP4 already exists (default: True)",
    )
    parser.add_argument(
        "--skip-oversized",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pre-skip videos exceeding 24 GiB VRAM budget (default: True)",
    )
    parser.add_argument(
        "--preskip-over-timeout",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pre-skip videos whose estimated 1-step time already exceeds --timeout-sec (default: True)",
    )
    parser.add_argument(
        "--skip-previous-timeouts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Do not retry tasks that previously timed out or crashed (default: True)",
    )
    parser.add_argument(
        "--watchdog",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run under supervisor watchdog process for hard-kill + auto-restart recovery (default: True)",
    )
    parser.add_argument("--pattern", type=str, default="*", help="Optional filename glob inside --input-dir")
    parser.add_argument("--limit", type=int, default=0, help="Optional max pending tasks per phase (0=all)")
    parser.add_argument("--dry-run", action="store_true", help="Print fastest-first schedule without loading models")
    parser.add_argument("--work-dir", type=Path, default=None, help="Optional parent directory for temp media staging")
    # Internal supervisor/worker plumbing flags
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--heartbeat-file", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--watchdog-poll-sec", type=float, default=2.0, help=argparse.SUPPRESS)
    parser.add_argument("--restart-cooldown-sec", type=float, default=3.0, help=argparse.SUPPRESS)
    parser.add_argument("--max-restarts", type=int, default=5, help=argparse.SUPPRESS)
    return parser


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(raw_argv)
    if args.dry_run or args.worker or not args.watchdog:
        return _run_worker(args)
    return _run_supervisor(args, raw_argv)


if __name__ == "__main__":
    raise SystemExit(main())
