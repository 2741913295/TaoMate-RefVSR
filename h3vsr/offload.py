"""Zero-D2H block-level CPU offload with async H2D prefetch window and VRAM watermark guard."""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
import time
from typing import Any

import torch
import torch.nn as nn


class InferenceTimeoutError(TimeoutError):
    """Raised when a single video restoration exceeds its configured wall-clock budget."""


@dataclass(frozen=True)
class _TensorSlot:
    module: nn.Module
    attr_name: str
    cpu_tensor: torch.Tensor
    cpu_param: nn.Parameter | None
    is_parameter: bool


@dataclass
class _GpuBlockSlot:
    gpu_tensors: list[torch.Tensor]
    free_event: torch.cuda.Event | None = None


@dataclass
class _StagedBlock:
    index: int
    gpu_tensors: list[torch.Tensor]
    ready_event: torch.cuda.Event | None
    slot: _GpuBlockSlot | None = None


def _collect_block_slots(block: nn.Module) -> list[_TensorSlot]:
    """Snapshot every parameter and buffer in a DiT block as immutable CPU master tensors."""
    slots: list[_TensorSlot] = []
    for _, submodule in block.named_modules():
        for name, param in submodule._parameters.items():
            if param is None:
                continue
            cpu_tensor = param.detach().to(device="cpu").contiguous()
            cpu_param = nn.Parameter(cpu_tensor, requires_grad=False)
            submodule._parameters[name] = cpu_param
            slots.append(_TensorSlot(submodule, name, cpu_tensor, cpu_param, True))
        for name, buf in submodule._buffers.items():
            if buf is None:
                continue
            cpu_tensor = buf.detach().to(device="cpu").contiguous()
            submodule._buffers[name] = cpu_tensor
            slots.append(_TensorSlot(submodule, name, cpu_tensor, None, False))
    return slots


def _block_nbytes(slots: list[_TensorSlot]) -> int:
    return sum(slot.cpu_tensor.numel() * slot.cpu_tensor.element_size() for slot in slots)


def _bind_block_tensors(slots: list[_TensorSlot], tensors: list[torch.Tensor]) -> None:
    """Rebind a block's parameters and buffers to staged device tensors."""
    for slot, tensor in zip(slots, tensors):
        if slot.is_parameter:
            slot.module._parameters[slot.attr_name] = nn.Parameter(tensor, requires_grad=False)
        else:
            slot.module._buffers[slot.attr_name] = tensor


def _restore_block_cpu(slots: list[_TensorSlot]) -> None:
    """Restore a block's parameters and buffers back to its CPU master tensors (Zero-D2H)."""
    for slot in slots:
        if slot.is_parameter:
            assert slot.cpu_param is not None
            slot.module._parameters[slot.attr_name] = slot.cpu_param
        else:
            slot.module._buffers[slot.attr_name] = slot.cpu_tensor


def _available_cuda_bytes(device: torch.device) -> int:
    """Exclude cross-stream pending frees and stranded split fragments."""
    driver_free, total = torch.cuda.mem_get_info(device)
    stats = torch.cuda.memory_stats(device)
    active = max(stats.get("active_bytes.all.current", 0), torch.cuda.memory_allocated(device))
    unavailable = active + stats.get("inactive_split_bytes.all.current", 0)
    reusable = max(0, torch.cuda.memory_reserved(device) - unavailable)
    limit = int(total * torch.cuda.get_per_process_memory_fraction(device))
    return max(0, min(driver_free + reusable, limit - unavailable))


@contextmanager
def windows_vram_budget(device, reserve_gb):
    """Scope the allocator ceiling to this inference, respecting a tighter caller cap."""
    previous = torch.cuda.get_per_process_memory_fraction(device)
    free, total = torch.cuda.mem_get_info(device)
    reserved = torch.cuda.memory_reserved(device)
    budget = min(int(previous * total), free + reserved - int(reserve_gb * (1 << 30)))
    if budget <= reserved:
        raise RuntimeError("Insufficient free dedicated VRAM for the requested reserve")
    torch.cuda.set_per_process_memory_fraction(budget / total, device)
    completed = False
    try:
        yield budget
        completed = True
    finally:
        try:
            torch.cuda.set_per_process_memory_fraction(previous, device)
        except Exception:
            if completed:
                raise


class DiTBlockOffloader:
    """Stream MiniMaxH3DiT blocks from CPU to GPU with bounded async prefetch and VRAM protection.

    Design invariants:
    - Inference weights and LoRA buffers are read-only.
    - Master weights stay in CPU RAM; finished GPU copies are simply unreferenced after
      `record_stream(compute_stream)`, eliminating D2H traffic completely.
    - At most `prefetch_blocks` blocks ahead of the executing block are staged onto GPU on a
      dedicated transfer stream, and ahead-of-time prefetching automatically pauses whenever
      estimated available VRAM would drop below `vram_reserve_gb`.
    - Uses a single reusable pinned CPU staging template (~1 block size, ~1.25 GB) so H2D
      transfers are truly asynchronous on Windows/Linux without pinning all 62 GB of RAM.
    """

    def __init__(
        self,
        transformer: nn.Module,
        *,
        device: torch.device,
        prefetch_blocks: int = 2,
        vram_reserve_gb: float = 3.0,
        use_pinned_staging: bool = True,
        allocator_capped: bool = False,
        prefetch_headroom_gb: float = 0.75,
    ) -> None:
        if prefetch_blocks < 0:
            raise ValueError("prefetch_blocks must be >= 0")
        if vram_reserve_gb < 0:
            raise ValueError("vram_reserve_gb must be >= 0")
        if prefetch_headroom_gb < 0:
            raise ValueError("prefetch_headroom_gb must be >= 0")

        self.transformer = transformer
        self.device = torch.device(device)
        self.prefetch_blocks = int(prefetch_blocks)
        self.vram_reserve_bytes = int(float(vram_reserve_gb) * (1024 ** 3))
        self.allocator_capped = bool(allocator_capped)
        self._prefetch_headroom_bytes = int(float(prefetch_headroom_gb) * (1024 ** 3))
        self.use_pinned_staging = bool(use_pinned_staging)

        blocks = list(transformer.blocks)
        if not blocks:
            raise ValueError("DiTBlockOffloader requires a transformer with non-empty blocks")

        # Keep small non-block modules (projections, time_embedder, rope, token_refiner, final_layer)
        # resident on the compute device; keep all 50 transformer blocks on CPU.
        for name, child in transformer.named_children():
            if name != "blocks":
                child.to(self.device)

        self.block_slots: list[list[_TensorSlot]] = [_collect_block_slots(b) for b in blocks]
        self.block_bytes: list[int] = [_block_nbytes(slots) for slots in self.block_slots]
        self.num_blocks = len(blocks)

        self._is_cuda = self.device.type == "cuda"
        self.transfer_stream = (
            torch.cuda.Stream(device=self.device) if self._is_cuda else None
        )
        self._pinned_template: list[torch.Tensor] | None = None
        self._staging_free_event: torch.cuda.Event | None = None
        self._pinned_staging_active = False

        if self._is_cuda and self.use_pinned_staging:
            self._init_pinned_template()

        # Runtime telemetry
        self.total_blocks_run = 0
        self.total_prefetch_hits = 0
        self.total_watermark_pauses = 0
        self._observed_activation_bytes = 0
        self._activation_measured = False
        self._measured_seq_len: int | None = None
        self.before_peak_reset = None
        self._start_retries = self._allocation_retries()
        self._ping_pong_active = False
        self._max_ping_pong_slots = 0
        self._deadline: float | None = None

    def _allocation_retries(self) -> int:
        if not self._is_cuda:
            return 0
        return int(torch.cuda.memory_stats(self.device).get("num_alloc_retries", 0))

    def _init_pinned_template(self) -> None:
        """Allocate ONE reusable pinned CPU staging buffer matching a single block if uniform."""
        first = self.block_slots[0]
        signature = [(s.cpu_tensor.shape, s.cpu_tensor.dtype) for s in first]
        uniform = all(
            len(slots) == len(first)
            and all(
                s.cpu_tensor.shape == shape and s.cpu_tensor.dtype == dtype
                for s, (shape, dtype) in zip(slots, signature)
            )
            for slots in self.block_slots[1:]
        )
        if not uniform:
            return
        try:
            self._pinned_template = [
                torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
                for shape, dtype in signature
            ]
            self._staging_free_event = torch.cuda.Event()
            self._pinned_staging_active = True
        except RuntimeError:
            # Graceful fallback if OS refuses pinned allocation.
            self._pinned_template = None
            self._staging_free_event = None
            self._pinned_staging_active = False

    def _stage_block_to_device(
        self,
        index: int,
        *,
        reuse_slot: _GpuBlockSlot | None = None,
    ) -> _StagedBlock:
        slots = self.block_slots[index]
        if not self._is_cuda:
            gpu_tensors = [slot.cpu_tensor.to(self.device) for slot in slots]
            return _StagedBlock(index=index, gpu_tensors=gpu_tensors, ready_event=None)

        assert self.transfer_stream is not None
        if self._pinned_template is not None and self._staging_free_event is not None:
            # Wait only for the previous H2D from the single staging template to finish.
            self._staging_free_event.synchronize()
            for stage_t, slot in zip(self._pinned_template, slots):
                stage_t.copy_(slot.cpu_tensor)
            with torch.cuda.stream(self.transfer_stream):
                if reuse_slot is not None:
                    if reuse_slot.free_event is not None:
                        self.transfer_stream.wait_event(reuse_slot.free_event)
                    gpu_tensors = reuse_slot.gpu_tensors
                    for gpu_t, stage_t in zip(gpu_tensors, self._pinned_template):
                        gpu_t.copy_(stage_t, non_blocking=True)
                    slot_obj = reuse_slot
                else:
                    gpu_tensors = []
                    for stage_t in self._pinned_template:
                        gpu_t = torch.empty(stage_t.shape, dtype=stage_t.dtype, device=self.device)
                        gpu_t.copy_(stage_t, non_blocking=True)
                        gpu_tensors.append(gpu_t)
                    slot_obj = _GpuBlockSlot(gpu_tensors=gpu_tensors)
                self._staging_free_event.record(self.transfer_stream)
                ready_event = torch.cuda.Event()
                ready_event.record(self.transfer_stream)
            return _StagedBlock(
                index=index,
                gpu_tensors=gpu_tensors,
                ready_event=ready_event,
                slot=slot_obj,
            )

        with torch.cuda.stream(self.transfer_stream):
            gpu_tensors = [
                slot.cpu_tensor.to(self.device, non_blocking=True) for slot in slots
            ]
            ready_event = torch.cuda.Event()
            ready_event.record(self.transfer_stream)

        return _StagedBlock(index=index, gpu_tensors=gpu_tensors, ready_event=ready_event)

    def _effective_prefetch_reserve_bytes(self) -> int:
        # When windows_vram_budget has already subtracted vram_reserve_gb from
        # per_process_memory_fraction, avoid subtracting the full reserve a second
        # time; keep only a smaller fragmentation safety margin inside the cap.
        if self.allocator_capped:
            return min(self.vram_reserve_bytes, self._prefetch_headroom_bytes)
        return self.vram_reserve_bytes

    def _can_prefetch_next(
        self,
        next_index: int,
        *,
        has_free_slot: bool = False,
    ) -> bool:
        if not self._is_cuda:
            return True
        avail = _available_cuda_bytes(self.device)
        extra_weight_bytes = 0 if has_free_slot else self.block_bytes[next_index]
        needed = (
            extra_weight_bytes
            + self._observed_activation_bytes
            + self._effective_prefetch_reserve_bytes()
        )
        return avail >= needed

    def run_blocks(
        self,
        blocks: nn.ModuleList,
        hidden: torch.Tensor | list[torch.Tensor],
        **block_kwargs: Any,
    ) -> torch.Tensor:
        """Execute all DiT blocks sequentially while overlapping H2D prefetch with GPU compute."""
        if isinstance(hidden, list):
            hidden = hidden.pop()  # consume the DiT caller's only reference
        if len(blocks) != self.num_blocks:
            raise ValueError(
                f"DiTBlockOffloader expected {self.num_blocks} blocks, got {len(blocks)}"
            )
        seq_len = int(hidden.shape[0]) if hidden.ndim >= 1 else 0
        compute_stream = torch.cuda.current_stream(self.device) if self._is_cuda else None
        staged_queue: deque[_StagedBlock] = deque()
        # Reusable GPU weight slots (ping-pong buffers) eliminate per-block CUDA
        # allocations and cross-stream fragmentation on uniform DiT blocks.
        free_slots: deque[_GpuBlockSlot] = deque()
        use_ping_pong = self._is_cuda and self._pinned_template is not None
        if use_ping_pong:
            self._ping_pong_active = True
        # Under a capped single-GPU allocator, 1 prefetched block ahead already
        # hides 100% of PCIe H2D (~0.14s << 5s+ compute) with a 2-slot Ping-Pong pool.
        effective_max_ahead = (
            min(self.prefetch_blocks, 1)
            if (self.allocator_capped and self.prefetch_blocks >= 1)
            else self.prefetch_blocks
        )
        max_pool_slots = (1 + max(0, effective_max_ahead)) if use_ping_pong else 0
        allocated_slots = 0
        next_to_stage = 0
        # Keep references to just-finished non-pooled blocks until compute_stream
        # finishes their kernels when we need to reclaim VRAM under pressure.
        draining_events: deque[torch.cuda.Event] = deque()

        def _slot_is_ready(slot: _GpuBlockSlot) -> bool:
            return slot.free_event is None or bool(slot.free_event.query())

        def pop_ready_slot() -> _GpuBlockSlot | None:
            if not (use_ping_pong and free_slots):
                return None
            for _ in range(len(free_slots)):
                cand = free_slots[0]
                if _slot_is_ready(cand):
                    return free_slots.popleft()
                free_slots.rotate(-1)
            return None

        def pop_oldest_slot() -> _GpuBlockSlot | None:
            return free_slots.popleft() if (use_ping_pong and free_slots) else None

        def stage_index(index: int, *, reuse_slot: _GpuBlockSlot | None = None) -> _StagedBlock:
            nonlocal allocated_slots
            if reuse_slot is not None:
                return self._stage_block_to_device(index, reuse_slot=reuse_slot)
            staged = self._stage_block_to_device(index)
            if use_ping_pong and getattr(staged, "slot", None) is not None:
                allocated_slots += 1
                self._max_ping_pong_slots = max(self._max_ping_pong_slots, allocated_slots)
            return staged

        def try_fill_prefetch_window(current_index: int) -> None:
            nonlocal next_to_stage
            if effective_max_ahead <= 0:
                return
            next_to_stage = max(next_to_stage, current_index + 1)
            while next_to_stage < self.num_blocks and len(staged_queue) < effective_max_ahead:
                ready_slot = pop_ready_slot()
                if ready_slot is not None:
                    if not self._can_prefetch_next(next_to_stage, has_free_slot=True):
                        free_slots.appendleft(ready_slot)
                        self.total_watermark_pauses += 1
                        break
                    staged_queue.append(stage_index(next_to_stage, reuse_slot=ready_slot))
                    next_to_stage += 1
                    continue

                if use_ping_pong and allocated_slots < max_pool_slots:
                    # Allocate a distinct Ping-Pong GPU slot while compute_stream still
                    # owns the previous slot, enabling true concurrent H2D + compute.
                    if not self._can_prefetch_next(next_to_stage, has_free_slot=False):
                        self.total_watermark_pauses += 1
                        break
                    staged_queue.append(stage_index(next_to_stage))
                    next_to_stage += 1
                    continue

                if use_ping_pong:
                    busy_slot = pop_oldest_slot()
                    if busy_slot is not None:
                        if not self._can_prefetch_next(next_to_stage, has_free_slot=True):
                            free_slots.appendleft(busy_slot)
                            self.total_watermark_pauses += 1
                            break
                        staged_queue.append(stage_index(next_to_stage, reuse_slot=busy_slot))
                        next_to_stage += 1
                        continue

                if not self._can_prefetch_next(next_to_stage, has_free_slot=False):
                    self.total_watermark_pauses += 1
                    break
                staged_queue.append(stage_index(next_to_stage))
                next_to_stage += 1

        completed = False
        try:
            for idx, block in enumerate(blocks):
                if self._deadline is not None and time.monotonic() > self._deadline:
                    raise InferenceTimeoutError(
                        f"DiT block {idx}/{self.num_blocks} exceeded per-video time limit"
                    )
                if staged_queue and staged_queue[0].index == idx:
                    staged = staged_queue.popleft()
                    self.total_prefetch_hits += 1
                else:
                    # First block, prefetch_blocks == 0, or watermark paused earlier:
                    # drain completed compute events first so PyTorch reclaims freed blocks.
                    while draining_events:
                        draining_events.popleft().synchronize()
                    reuse = pop_ready_slot() or pop_oldest_slot()
                    staged = stage_index(idx, reuse_slot=reuse)
                    next_to_stage = max(next_to_stage, idx + 1)

                if self._is_cuda and staged.ready_event is not None and compute_stream is not None:
                    compute_stream.wait_event(staged.ready_event)

                slots = self.block_slots[idx]
                _bind_block_tensors(slots, staged.gpu_tensors)
                staged_slot = getattr(staged, "slot", None)
                if compute_stream is not None and staged.gpu_tensors and staged_slot is None:
                    # Non-pooled fallback tensors rely on record_stream for safe cross-stream free.
                    for tensor in staged.gpu_tensors:
                        tensor.record_stream(compute_stream)
                    del tensor

                block_failed = False
                seq_changed = (
                    self._measured_seq_len is not None and self._measured_seq_len != seq_len
                )
                measure_activation = self._is_cuda and (
                    not self._activation_measured or seq_changed
                )
                before_alloc = 0
                if measure_activation:
                    torch.cuda.synchronize(self.device)
                    before_alloc = int(torch.cuda.memory_allocated(self.device))
                    if self.before_peak_reset is not None:
                        self.before_peak_reset()
                    torch.cuda.reset_peak_memory_stats(self.device)
                try:
                    # Submit current block kernels to compute_stream, then opportunistically
                    # prefetch future blocks while GPU executes block `idx`.
                    hidden = block(hidden, **block_kwargs)
                    if measure_activation:
                        torch.cuda.synchronize(self.device)
                        peak_alloc = int(torch.cuda.max_memory_allocated(self.device))
                        self._observed_activation_bytes = max(0, peak_alloc - before_alloc)
                        self._activation_measured = True
                        self._measured_seq_len = seq_len
                except BaseException:
                    block_failed = True
                    raise
                finally:
                    done_event: torch.cuda.Event | None = None
                    if not block_failed and self._is_cuda and compute_stream is not None:
                        done_event = torch.cuda.Event()
                        done_event.record(compute_stream)
                    _restore_block_cpu(slots)
                    if staged_slot is not None and not block_failed:
                        staged_slot.free_event = done_event
                        free_slots.append(staged_slot)
                    else:
                        if done_event is not None:
                            draining_events.append(done_event)
                        staged.gpu_tensors.clear()
                        if not block_failed:
                            while len(draining_events) > 1:
                                draining_events.popleft().synchronize()

                self.total_blocks_run += 1
                # Prefetch future blocks (> idx) only when available VRAM exceeds watermark.
                try_fill_prefetch_window(idx)

            if self._is_cuda:
                while draining_events:
                    draining_events.popleft().synchronize()
                for slot in free_slots:
                    if slot.free_event is not None:
                        slot.free_event.synchronize()
            completed = True
            return hidden
        finally:
            try:
                if self.transfer_stream is not None:
                    self.transfer_stream.synchronize()
            except Exception:
                if completed:
                    raise
            finally:
                while staged_queue:
                    item = staged_queue.popleft()
                    item.gpu_tensors.clear()
                while free_slots:
                    free_slots.popleft().gpu_tensors.clear()
                for slots in self.block_slots:
                    _restore_block_cpu(slots)

    def stats(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "num_blocks": self.num_blocks,
            "prefetch_blocks": self.prefetch_blocks,
            "vram_reserve_gb": round(self.vram_reserve_bytes / (1024 ** 3), 2),
            "allocator_capped": self.allocator_capped,
            "ping_pong_active": self._ping_pong_active,
            "ping_pong_slots": self._max_ping_pong_slots,
            "observed_activation_gb": round(self._observed_activation_bytes / (1024 ** 3), 2),
            "pinned_staging_active": self._pinned_staging_active,
            "total_blocks_run": self.total_blocks_run,
            "total_prefetch_hits": self.total_prefetch_hits,
            "total_watermark_pauses": self.total_watermark_pauses,
            "allocator_retries": self._allocation_retries() - self._start_retries,
        }

    def reset_run_stats(self) -> None:
        """Reset per-inference telemetry counters while preserving persistent CPU master slots."""
        self.total_blocks_run = 0
        self.total_prefetch_hits = 0
        self.total_watermark_pauses = 0
        self._max_ping_pong_slots = 0
        self._start_retries = self._allocation_retries()

    def release(self) -> None:
        """Release staging buffers and references."""
        # run_blocks drains the transfer stream on both exits.
        self._pinned_template = None
        self._staging_free_event = None
        self.block_slots.clear()


def attach_dit_block_offloader(
    transformer: nn.Module,
    *,
    device: torch.device,
    prefetch_blocks: int = 2,
    vram_reserve_gb: float = 3.0,
    use_pinned_staging: bool = True,
    allocator_capped: bool = False,
    prefetch_headroom_gb: float = 0.75,
) -> DiTBlockOffloader:
    """Attach a DiTBlockOffloader to a MiniMaxH3DiT instance."""
    offloader = DiTBlockOffloader(
        transformer,
        device=device,
        prefetch_blocks=prefetch_blocks,
        vram_reserve_gb=vram_reserve_gb,
        use_pinned_staging=use_pinned_staging,
        allocator_capped=allocator_capped,
        prefetch_headroom_gb=prefetch_headroom_gb,
    )
    transformer._block_offloader = offloader
    return offloader
