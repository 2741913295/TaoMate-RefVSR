"""Engineering telemetry for inference: per-stage timings, VRAM/RAM peaks, log & JSON output."""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from datetime import datetime
import json
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any

import torch


def _bytes_to_gb(num_bytes: int | float) -> float:
    return round(float(num_bytes) / (1024.0 ** 3), 4)


def get_process_memory_bytes() -> tuple[int, int]:
    """Return (current_rss_bytes, peak_rss_bytes) without third-party dependencies."""
    if os.name == "nt":
        class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_ulong,
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return int(counters.WorkingSetSize), int(counters.PeakWorkingSetSize)
        return 0, 0

    current_rss = 0
    peak_rss = 0
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        try:
            for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmRSS:"):
                    current_rss = int(line.split()[1]) * 1024
                elif line.startswith("VmHWM:"):
                    peak_rss = int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            pass
    if peak_rss == 0:
        try:
            import resource

            maxrss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            peak_rss = maxrss if sys.platform == "darwin" else maxrss * 1024
        except Exception:
            pass
    if current_rss == 0:
        current_rss = peak_rss
    return current_rss, peak_rss


def get_cuda_memory_bytes(device: torch.device | None) -> dict[str, int]:
    if device is None or device.type != "cuda" or not torch.cuda.is_available():
        return {
            "allocated": 0,
            "reserved": 0,
            "peak_allocated": 0,
            "peak_reserved": 0,
            "total": 0,
        }
    return {
        "allocated": int(torch.cuda.memory_allocated(device)),
        "reserved": int(torch.cuda.memory_reserved(device)),
        "peak_allocated": int(torch.cuda.max_memory_allocated(device)),
        "peak_reserved": int(torch.cuda.max_memory_reserved(device)),
        "total": int(torch.cuda.get_device_properties(device).total_memory),
    }


def default_monitor_paths(output_path: Path) -> tuple[Path, Path]:
    """Derive sibling `<stem>.metrics.json` and `<stem>.log` paths from an output MP4."""
    resolved = Path(output_path).expanduser()
    metrics_path = resolved.with_suffix(".metrics.json")
    log_path = resolved.with_suffix(".log")
    return metrics_path, log_path


class InferenceMonitor:
    """Collect per-stage timings, peak VRAM/RAM, write log/JSON files, and print a concise summary."""

    def __init__(
        self,
        *,
        device: torch.device | None = None,
        metrics_path: Path | None = None,
        log_path: Path | None = None,
        enabled: bool = True,
    ) -> None:
        self.device = device
        self.metrics_path = Path(metrics_path).expanduser() if metrics_path is not None else None
        self.log_path = Path(log_path).expanduser() if log_path is not None else None
        self.enabled = enabled
        self._start_perf: float | None = None
        self._end_perf: float | None = None
        self._start_iso: str | None = None
        self._end_iso: str | None = None
        self._log_file = None
        self.stages: dict[str, dict[str, Any]] = {}
        self.step_timings_sec: dict[str, float] = {}
        self.metadata: dict[str, Any] = {}
        self._observed_peak_ram_bytes = 0
        self._observed_peak_vram_allocated_bytes = 0
        self._observed_peak_vram_reserved_bytes = 0
        self._stage_alloc = 0
        self._stage_reserved = 0

    def start(self) -> None:
        self._start_perf = time.perf_counter()
        self._start_iso = datetime.now().isoformat(timespec="seconds")
        if self.device is not None and self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        if self.enabled and self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = self.log_path.open("w", encoding="utf-8")
        self._sample_peaks()
        self.log("Inference started")

    def close(self) -> None:
        if self._log_file is not None:
            self._log_file.flush()
            self._log_file.close()
            self._log_file = None

    def _sample_peaks(self) -> tuple[dict[str, int], tuple[int, int]]:
        cuda_mem = get_cuda_memory_bytes(self.device)
        current_ram, peak_ram = get_process_memory_bytes()
        self._observed_peak_ram_bytes = max(self._observed_peak_ram_bytes, current_ram, peak_ram)
        self._observed_peak_vram_allocated_bytes = max(
            self._observed_peak_vram_allocated_bytes,
            cuda_mem["allocated"],
            cuda_mem["peak_allocated"],
        )
        self._observed_peak_vram_reserved_bytes = max(
            self._observed_peak_vram_reserved_bytes,
            cuda_mem["reserved"],
            cuda_mem["peak_reserved"],
        )
        return cuda_mem, (current_ram, peak_ram)

    def log(self, message: str, *, to_console: bool = True) -> None:
        if not self.enabled:
            return
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{stamp}] {message}"
        if self._log_file is not None:
            self._log_file.write(line + "\n")
            self._log_file.flush()
        if to_console:
            print(message, flush=True)

    def set_metadata(self, key: str, value: Any) -> None:
        self.metadata[key] = value

    def record_step_time(self, step: int, elapsed_sec: float) -> None:
        self.step_timings_sec[f"step_{step}"] = round(float(elapsed_sec), 4)
        self._sample_peaks()

    def capture_cuda_peaks(self) -> None:
        """Preserve the stage high-water marks before block-local calibration."""
        mem, _ = self._sample_peaks()
        self._stage_alloc = max(self._stage_alloc, mem["peak_allocated"])
        self._stage_reserved = max(self._stage_reserved, mem["peak_reserved"])

    @contextmanager
    def stage(self, name: str, description: str | None = None):
        if description:
            self.log(description)
        if self.device is not None and self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
            stage_start_alloc = int(torch.cuda.memory_allocated(self.device))
            torch.cuda.reset_peak_memory_stats(self.device)
        else:
            stage_start_alloc = 0
        t0 = time.perf_counter()
        self._stage_alloc = self._stage_reserved = 0
        # Only finish and sample a successful stage. A failed CUDA context
        # cannot safely synchronize or report its peak during unwinding.
        yield
        if self.device is not None and self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - t0
        cuda_mem, (current_ram, peak_ram) = self._sample_peaks()
        cuda_mem["peak_allocated"] = max(self._stage_alloc, cuda_mem["peak_allocated"])
        cuda_mem["peak_reserved"] = max(self._stage_reserved, cuda_mem["peak_reserved"])
        entry = {
            "elapsed_sec": round(elapsed, 4),
            "vram_start_allocated_gb": _bytes_to_gb(stage_start_alloc),
            "vram_end_allocated_gb": _bytes_to_gb(cuda_mem["allocated"]),
            "vram_stage_peak_allocated_gb": _bytes_to_gb(cuda_mem["peak_allocated"]),
            "vram_stage_peak_reserved_gb": _bytes_to_gb(cuda_mem["peak_reserved"]),
            "ram_end_gb": _bytes_to_gb(current_ram),
            "ram_peak_gb": _bytes_to_gb(max(peak_ram, self._observed_peak_ram_bytes)),
        }
        self.stages[name] = entry
        self.log(
            f"Stage [{name}] finished in {elapsed:.2f}s | "
            f"stage peak VRAM={entry['vram_stage_peak_allocated_gb']:.2f} GiB "
            f"(reserved {entry['vram_stage_peak_reserved_gb']:.2f} GiB) | "
            f"RAM={entry['ram_end_gb']:.2f} GiB (peak {entry['ram_peak_gb']:.2f} GiB)",
            to_console=False,
        )

    def finish(self) -> dict[str, Any]:
        if self.device is not None and self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        self._end_perf = time.perf_counter()
        self._end_iso = datetime.now().isoformat(timespec="seconds")
        cuda_mem, (current_ram, _) = self._sample_peaks()
        total_sec = 0.0 if self._start_perf is None else (self._end_perf - self._start_perf)

        gpu_name = None
        if self.device is not None and self.device.type == "cuda" and torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(self.device)

        report: dict[str, Any] = {
            "status": "succeeded",
            "started_at": self._start_iso,
            "finished_at": self._end_iso,
            "total_inference_sec": round(total_sec, 4),
            "memory": {
                "gpu_name": gpu_name,
                "vram_total_gb": _bytes_to_gb(cuda_mem["total"]),
                "peak_vram_allocated_gb": _bytes_to_gb(self._observed_peak_vram_allocated_bytes),
                "peak_vram_reserved_gb": _bytes_to_gb(self._observed_peak_vram_reserved_bytes),
                "end_ram_gb": _bytes_to_gb(current_ram),
                "peak_ram_gb": _bytes_to_gb(self._observed_peak_ram_bytes),
            },
            "stages": self.stages,
            "denoise_steps_sec": self.step_timings_sec,
            "metadata": self.metadata,
            "environment": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "torch": torch.__version__,
            },
        }

        if self.enabled and self.metrics_path is not None:
            self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
            self.metrics_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

        summary_lines = self.format_terminal_summary(report)
        if self.enabled:
            self.log("Inference finished", to_console=False)
            for line in summary_lines:
                self.log(line, to_console=True)
        self.close()
        return report

    def finish_with_error(self, status: str, error: str) -> dict[str, Any]:
        """Persist partial stage timings, peak VRAM/RAM, and failure/timeout reason without CUDA sync."""
        self._end_perf = time.perf_counter()
        self._end_iso = datetime.now().isoformat(timespec="seconds")
        total_sec = 0.0 if self._start_perf is None else (self._end_perf - self._start_perf)
        current_ram, peak_ram = get_process_memory_bytes()
        self._observed_peak_ram_bytes = max(self._observed_peak_ram_bytes, current_ram, peak_ram)

        gpu_name = None
        vram_total = 0
        try:
            if self.device is not None and self.device.type == "cuda" and torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(self.device)
                cuda_mem = get_cuda_memory_bytes(self.device)
                vram_total = cuda_mem["total"]
                self._observed_peak_vram_allocated_bytes = max(
                    self._observed_peak_vram_allocated_bytes,
                    cuda_mem["allocated"],
                    cuda_mem["peak_allocated"],
                )
                self._observed_peak_vram_reserved_bytes = max(
                    self._observed_peak_vram_reserved_bytes,
                    cuda_mem["reserved"],
                    cuda_mem["peak_reserved"],
                )
        except Exception:
            pass

        report: dict[str, Any] = {
            "status": status,
            "error": error,
            "started_at": self._start_iso,
            "finished_at": self._end_iso,
            "total_inference_sec": round(total_sec, 4),
            "memory": {
                "gpu_name": gpu_name,
                "vram_total_gb": _bytes_to_gb(vram_total),
                "peak_vram_allocated_gb": _bytes_to_gb(self._observed_peak_vram_allocated_bytes),
                "peak_vram_reserved_gb": _bytes_to_gb(self._observed_peak_vram_reserved_bytes),
                "end_ram_gb": _bytes_to_gb(current_ram),
                "peak_ram_gb": _bytes_to_gb(self._observed_peak_ram_bytes),
            },
            "stages": self.stages,
            "denoise_steps_sec": self.step_timings_sec,
            "metadata": self.metadata,
            "environment": {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "torch": torch.__version__,
            },
        }
        if self.enabled and self.metrics_path is not None:
            self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
            self.metrics_path.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        if self.enabled:
            self.log(f"Inference ended with status={status}: {error}", to_console=True)
        self.close()
        return report

    def format_terminal_summary(self, report: dict[str, Any]) -> list[str]:
        """Concise terminal summary: total inference time only (no per-stage timings), plus peaks."""
        mem = report["memory"]
        lines = [
            "================ Inference Summary ================",
            f"Total Inference Time : {report['total_inference_sec']:.2f} s",
            (
                f"Peak VRAM            : {mem['peak_vram_allocated_gb']:.2f} GiB allocated / "
                f"{mem['peak_vram_reserved_gb']:.2f} GiB reserved"
                + (f" (total {mem['vram_total_gb']:.2f} GiB)" if mem["vram_total_gb"] > 0 else "")
            ),
            f"Peak Host RAM        : {mem['peak_ram_gb']:.2f} GiB",
        ]
        if self.metadata.get("output"):
            lines.append(f"Output Video         : {self.metadata['output']}")
        if self.metrics_path is not None:
            lines.append(f"Metrics JSON         : {self.metrics_path}")
        if self.log_path is not None:
            lines.append(f"Log File             : {self.log_path}")
        lines.append("===================================================")
        return lines
