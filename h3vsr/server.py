"""Async single-GPU FIFO FastAPI service for persistent TaoMate-RefVSR inference."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import queue
import shutil
import threading
import time
from typing import Any, Callable
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
import torch

from .cli import dimensions as parse_dimensions
from .monitoring import get_cuda_memory_bytes, get_process_memory_bytes
from .session import RefVSRSession


_ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".ts", ".flv"}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class JobRecord:
    job_id: str
    original_filename: str
    input_path: Path
    output_path: Path
    job_dir: Path
    params: dict[str, Any]
    status: str = "queued"
    stage: str = "queued"
    stage_detail: str = "Waiting in single-GPU FIFO queue"
    created_at: str = field(default_factory=_utc_now_iso)
    started_at: str | None = None
    finished_at: str | None = None
    finished_monotonic: float | None = None
    error: str | None = None
    metrics: dict[str, Any] | None = None
    cancelled: bool = False

    def to_dict(self, *, queue_position: int | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "job_id": self.job_id,
            "status": self.status,
            "stage": self.stage,
            "stage_detail": self.stage_detail,
            "original_filename": self.original_filename,
            "params": dict(self.params),
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "queue_position": queue_position,
            "error": self.error,
            "result_url": f"/v1/jobs/{self.job_id}/result" if self.status == "succeeded" else None,
        }
        if self.metrics is not None:
            payload["metrics"] = self.metrics
        return payload


class JobManager:
    """Single-GPU FIFO worker queue with bounded capacity, error isolation, and TTL cleanup."""

    def __init__(
        self,
        *,
        session: RefVSRSession | Any,
        storage_dir: Path,
        max_queue_size: int = 20,
        max_upload_bytes: int = 512 * 1024 * 1024,
        job_ttl_sec: float = 3600.0,
    ) -> None:
        if max_queue_size < 1:
            raise ValueError("max_queue_size must be >= 1")
        self.session = session
        self.storage_dir = Path(storage_dir).expanduser().resolve()
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.max_queue_size = int(max_queue_size)
        self.max_upload_bytes = int(max_upload_bytes)
        self.job_ttl_sec = float(job_ttl_sec)

        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}
        self._queued_order: list[str] = []
        self._running_job_id: str | None = None
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

    def start(self) -> None:
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._stop_event.clear()
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            name="h3vsr-gpu-worker",
            daemon=True,
        )
        self._worker_thread.start()

    def stop(self, *, timeout: float = 5.0) -> None:
        self._stop_event.set()
        self._queue.put(None)
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=timeout)
            self._worker_thread = None

    def cleanup_expired(self) -> int:
        if self.job_ttl_sec <= 0:
            return 0
        now = time.monotonic()
        expired_dirs: list[Path] = []
        with self._lock:
            expired_ids = [
                jid
                for jid, rec in self._jobs.items()
                if rec.status in ("succeeded", "failed", "cancelled")
                and rec.finished_monotonic is not None
                and (now - rec.finished_monotonic) >= self.job_ttl_sec
            ]
            for jid in expired_ids:
                rec = self._jobs.pop(jid)
                expired_dirs.append(rec.job_dir)
        for job_dir in expired_dirs:
            shutil.rmtree(job_dir, ignore_errors=True)
        return len(expired_dirs)

    def submit_file(
        self,
        *,
        original_filename: str,
        save_upload: Callable[[Path, int], int],
        scale: int = 2,
        steps: int = 2,
        sigma: float = 0.5,
        seed: int = 42,
        size: tuple[int, int] | None = None,
        encoder: str = "libx264",
        tight_align: bool = False,
    ) -> dict[str, Any]:
        self.cleanup_expired()
        suffix = Path(original_filename or "input.mp4").suffix.lower()
        if not suffix:
            suffix = ".mp4"
        if suffix not in _ALLOWED_VIDEO_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported video extension {suffix!r}. Allowed: {sorted(_ALLOWED_VIDEO_EXTENSIONS)}",
            )

        with self._lock:
            if len(self._queued_order) >= self.max_queue_size:
                raise HTTPException(
                    status_code=429,
                    detail=f"Queue is full ({self.max_queue_size} waiting jobs). Please retry later.",
                )

        job_id = uuid.uuid4().hex
        job_dir = self.storage_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        input_path = job_dir / f"input{suffix}"
        output_path = job_dir / "output.mp4"

        try:
            written = save_upload(input_path, self.max_upload_bytes)
            if written <= 0:
                raise HTTPException(status_code=400, detail="Uploaded video file is empty.")
        except BaseException:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise

        record = JobRecord(
            job_id=job_id,
            original_filename=Path(original_filename or "input.mp4").name,
            input_path=input_path,
            output_path=output_path,
            job_dir=job_dir,
            params={
                "scale": int(scale),
                "steps": int(steps),
                "sigma": float(sigma),
                "seed": int(seed),
                "size": list(size) if size is not None else None,
                "encoder": encoder,
                "tight_align": bool(tight_align),
            },
        )

        with self._lock:
            if len(self._queued_order) >= self.max_queue_size:
                shutil.rmtree(job_dir, ignore_errors=True)
                raise HTTPException(
                    status_code=429,
                    detail=f"Queue is full ({self.max_queue_size} waiting jobs). Please retry later.",
                )
            self._jobs[job_id] = record
            self._queued_order.append(job_id)
            position = len(self._queued_order)
            self._queue.put(job_id)
            return record.to_dict(queue_position=position)

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        self.cleanup_expired()
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return None
            pos = self._queue_position_locked(job_id)
            return rec.to_dict(queue_position=pos)

    def list_jobs(self) -> list[dict[str, Any]]:
        self.cleanup_expired()
        with self._lock:
            records = list(self._jobs.values())
            records.reverse()
            return [
                rec.to_dict(queue_position=self._queue_position_locked(rec.job_id))
                for rec in records
            ]

    def get_result_info(self, job_id: str) -> tuple[Path, str]:
        self.cleanup_expired()
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
            if rec.status == "failed":
                raise HTTPException(status_code=409, detail=f"Job failed: {rec.error}")
            if rec.status != "succeeded":
                raise HTTPException(
                    status_code=409,
                    detail=f"Job is not complete yet (status={rec.status}, stage={rec.stage})",
                )
            if not rec.output_path.is_file():
                raise HTTPException(status_code=410, detail="Result file is no longer available.")
            stem = Path(rec.original_filename).stem or job_id
            return rec.output_path, f"restored_{stem}.mp4"

    def delete_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
            if rec.status == "running":
                raise HTTPException(
                    status_code=409,
                    detail="Cannot delete a job while it is actively executing on GPU.",
                )
            if rec.status == "queued":
                rec.cancelled = True
                rec.status = "cancelled"
                rec.stage = "cancelled"
                rec.stage_detail = "Cancelled before execution"
                rec.finished_at = _utc_now_iso()
                rec.finished_monotonic = time.monotonic()
                if job_id in self._queued_order:
                    self._queued_order.remove(job_id)
            self._jobs.pop(job_id, None)
            job_dir = rec.job_dir
        shutil.rmtree(job_dir, ignore_errors=True)
        return {"deleted": True, "job_id": job_id}

    def health_snapshot(self) -> dict[str, Any]:
        self.cleanup_expired()
        with self._lock:
            queued = len(self._queued_order)
            running_id = self._running_job_id
            total_tracked = len(self._jobs)
        device = getattr(self.session, "device", None)
        cuda_mem = get_cuda_memory_bytes(device if isinstance(device, torch.device) else None)
        ram_cur, ram_peak = get_process_memory_bytes()
        return {
            "status": "ready" if getattr(self.session, "is_loaded", False) else "loading",
            "model_loaded": bool(getattr(self.session, "is_loaded", False)),
            "device": str(device) if device is not None else "unknown",
            "queued_jobs": queued,
            "max_queue_size": self.max_queue_size,
            "running_job_id": running_id,
            "tracked_jobs": total_tracked,
            "vram_allocated_gb": round(cuda_mem["allocated"] / (1024 ** 3), 3),
            "vram_reserved_gb": round(cuda_mem["reserved"] / (1024 ** 3), 3),
            "ram_gb": round(ram_cur / (1024 ** 3), 3),
            "ram_peak_gb": round(ram_peak / (1024 ** 3), 3),
        }

    def _queue_position_locked(self, job_id: str) -> int | None:
        try:
            return self._queued_order.index(job_id) + 1
        except ValueError:
            return None

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job_id = self._queue.get(timeout=0.5)
            except queue.Empty:
                self.cleanup_expired()
                continue
            if job_id is None:
                break

            with self._lock:
                rec = self._jobs.get(job_id)
                if job_id in self._queued_order:
                    self._queued_order.remove(job_id)
                if rec is None or rec.cancelled:
                    continue
                rec.status = "running"
                rec.stage = "starting"
                rec.stage_detail = "Starting inference on GPU"
                rec.started_at = _utc_now_iso()
                self._running_job_id = job_id

            def on_stage(stage: str, detail: str) -> None:
                with self._lock:
                    cur = self._jobs.get(job_id)
                    if cur is not None and cur.status == "running":
                        cur.stage = stage
                        cur.stage_detail = detail

            try:
                size_param = rec.params.get("size")
                size_tuple = tuple(size_param) if size_param is not None else None
                metrics = self.session.restore_video(
                    rec.input_path,
                    rec.output_path,
                    scale=int(rec.params["scale"]),
                    steps=int(rec.params["steps"]),
                    sigma=float(rec.params["sigma"]),
                    seed=int(rec.params["seed"]),
                    size=size_tuple,
                    encoder=str(rec.params["encoder"]),
                    tight_align=bool(rec.params.get("tight_align", False)),
                    work_dir=rec.job_dir,
                    stage_callback=on_stage,
                )
                with self._lock:
                    cur = self._jobs.get(job_id)
                    if cur is not None:
                        cur.status = "succeeded"
                        cur.stage = "succeeded"
                        cur.stage_detail = "Completed"
                        cur.metrics = metrics
                        cur.finished_at = _utc_now_iso()
                        cur.finished_monotonic = time.monotonic()
            except Exception as exc:
                with self._lock:
                    cur = self._jobs.get(job_id)
                    if cur is not None:
                        cur.status = "failed"
                        cur.stage = "failed"
                        cur.stage_detail = "Failed"
                        cur.error = f"{type(exc).__name__}: {exc}"
                        cur.finished_at = _utc_now_iso()
                        cur.finished_monotonic = time.monotonic()
            finally:
                # Reclaim raw uploaded input immediately after job finishes.
                try:
                    rec.input_path.unlink(missing_ok=True)
                except OSError:
                    pass
                with self._lock:
                    if self._running_job_id == job_id:
                        self._running_job_id = None
                self.cleanup_expired()


def create_app(
    *,
    session: RefVSRSession | Any | None = None,
    model_root: Path | None = None,
    weights_dir: Path | None = None,
    prompt_embeds_path: Path | None = None,
    storage_dir: Path = Path("outputs/service_jobs"),
    max_queue_size: int = 20,
    max_upload_mb: int = 512,
    job_ttl_sec: float = 3600.0,
    vram_reserve_gb: float = 3.0,
    prefetch_blocks: int = 1,
    device: str = "cuda:0",
    load_on_startup: bool = True,
) -> FastAPI:
    """Build the FastAPI application with persistent RefVSRSession and FIFO GPU queue."""
    default_weights = Path(__file__).resolve().parent.parent / "weights"
    resolved_session = session or RefVSRSession(
        model_root=model_root or default_weights,
        weights_dir=weights_dir or default_weights,
        prompt_embeds_path=prompt_embeds_path,
        device=device,
        vram_reserve_gb=vram_reserve_gb,
        prefetch_blocks=prefetch_blocks,
        eager_load=False,
    )
    manager = JobManager(
        session=resolved_session,
        storage_dir=storage_dir,
        max_queue_size=max_queue_size,
        max_upload_bytes=max(1, int(max_upload_mb)) * 1024 * 1024,
        job_ttl_sec=job_ttl_sec,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if load_on_startup and not getattr(resolved_session, "is_loaded", False):
            resolved_session.load()
        manager.start()
        try:
            yield
        finally:
            manager.stop()
            if session is None and hasattr(resolved_session, "close"):
                resolved_session.close()

    app = FastAPI(
        title="TaoMate-RefVSR Production Service",
        version="1.0.0",
        description="Persistent single-GPU lossless full-clip video super-resolution API.",
        lifespan=lifespan,
    )
    app.state.session = resolved_session
    app.state.job_manager = manager

    @app.get("/health")
    def health() -> dict[str, Any]:
        return manager.health_snapshot()

    @app.post("/v1/jobs", status_code=202)
    def create_job(
        file: UploadFile = File(...),
        scale: int = Form(2),
        steps: int = Form(2),
        sigma: float = Form(0.5),
        seed: int = Form(42),
        size: str | None = Form(None),
        encoder: str = Form("libx264"),
        tight_align: bool = Form(False),
    ) -> dict[str, Any]:
        if scale not in (2, 3, 4):
            raise HTTPException(status_code=422, detail="scale must be 2, 3, or 4")
        if steps not in (1, 2):
            raise HTTPException(status_code=422, detail="steps must be 1 or 2")
        if not 0.0 < sigma <= 1.0:
            raise HTTPException(status_code=422, detail="sigma must be in (0, 1]")
        if encoder not in ("libx264", "nvenc"):
            raise HTTPException(status_code=422, detail="encoder must be 'libx264' or 'nvenc'")
        parsed_size = None
        if size is not None and size.strip():
            try:
                parsed_size = parse_dimensions(size.strip())
            except Exception as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

        def _save_upload(dest: Path, max_bytes: int) -> int:
            total = 0
            chunk_size = 4 * 1024 * 1024
            try:
                with dest.open("wb") as out:
                    while True:
                        chunk = file.file.read(chunk_size)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > max_bytes:
                            raise HTTPException(
                                status_code=413,
                                detail=f"Uploaded file exceeds max limit of {max_bytes // (1024 * 1024)} MiB",
                            )
                        out.write(chunk)
            finally:
                file.file.close()
            return total

        return manager.submit_file(
            original_filename=file.filename or "input.mp4",
            save_upload=_save_upload,
            scale=scale,
            steps=steps,
            sigma=sigma,
            seed=seed,
            size=parsed_size,
            encoder=encoder,
            tight_align=tight_align,
        )

    @app.get("/v1/jobs")
    def list_jobs() -> dict[str, Any]:
        return {"jobs": manager.list_jobs()}

    @app.get("/v1/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        job = manager.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return job

    @app.get("/v1/jobs/{job_id}/result")
    def download_result(job_id: str) -> FileResponse:
        path, filename = manager.get_result_info(job_id)
        return FileResponse(path=str(path), media_type="video/mp4", filename=filename)

    @app.delete("/v1/jobs/{job_id}")
    def delete_job(job_id: str) -> dict[str, Any]:
        return manager.delete_job(job_id)

    return app
