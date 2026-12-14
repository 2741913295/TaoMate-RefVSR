"""Unit tests for single-GPU DiT offload, prompt cache, VAE reuse, monitoring, and CLI defaults."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
import torch.nn as nn

from digitalhuman_h3.model.output import H3LatentDecoder
from digitalhuman_h3.model.text_encoder import HIDDEN_SIZE
from h3vsr.cli import main as cli_main
from h3vsr.conditioning import _text_device
from h3vsr.pipeline import check_attention_budget
from h3vsr.monitoring import InferenceMonitor, default_monitor_paths
from h3vsr.offload import (DiTBlockOffloader, attach_dit_block_offloader, _available_cuda_bytes,
                           windows_vram_budget)
from h3vsr.prompt_cache import (
    DEFAULT_GENERIC_PROMPT,
    DEFAULT_PROMPT_CACHE_FILENAME,
    load_prompt_embeds,
    save_prompt_embeds,
)


class _ToyLoRALinear(nn.Module):
    """Mimics _InferenceLoRA with non-persistent buffers lora_a / lora_b alongside nn.Parameter."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.base = nn.Linear(dim, dim, bias=True)
        self.register_buffer("lora_a", torch.randn(4, dim) * 0.05, persistent=False)
        self.register_buffer("lora_b", torch.randn(dim, 4) * 0.05, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.lora_a.T) @ self.lora_b.T


class _ToyBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.proj = _ToyLoRALinear(dim)

    def forward(self, x: torch.Tensor, *, scale: float = 1.0) -> torch.Tensor:
        return x + scale * self.proj(self.norm(x))


class _ToyDiT(nn.Module):
    def __init__(self, dim: int = 32, num_blocks: int = 6) -> None:
        super().__init__()
        self.in_proj = nn.Linear(dim, dim)
        self.blocks = nn.ModuleList([_ToyBlock(dim) for _ in range(num_blocks)])
        self.out_proj = nn.Linear(dim, dim)
        self._block_offloader = None

    def forward(self, x: torch.Tensor, *, scale: float = 0.5) -> torch.Tensor:
        h = self.in_proj(x)
        if self._block_offloader is not None:
            h = self._block_offloader.run_blocks(self.blocks, h, scale=scale)
        else:
            for block in self.blocks:
                h = block(h, scale=scale)
        return self.out_proj(h)


class DiTBlockOffloaderTests(unittest.TestCase):
    def test_headroom_excludes_pending_split_and_over_cap(self):
        stats = {"active_bytes.all.current": 40, "inactive_split_bytes.all.current": 7}
        with patch("torch.cuda.memory_stats", return_value=stats), patch(
                "torch.cuda.memory_allocated", return_value=32), patch(
                "torch.cuda.memory_reserved", return_value=60), patch(
                "torch.cuda.mem_get_info", return_value=(30, 100)), patch(
                "torch.cuda.get_per_process_memory_fraction", side_effect=[1., .8]):
            self.assertEqual(_available_cuda_bytes("cuda"), 43)
            self.assertEqual(_available_cuda_bytes("cuda"), 33)

    def test_windows_allocator_limit_and_unwind(self):
        with patch("torch.cuda.get_per_process_memory_fraction", return_value=.75), patch(
                "torch.cuda.mem_get_info", return_value=(20 << 30, 24 << 30)), patch(
                "torch.cuda.memory_reserved", return_value=0), patch(
                "torch.cuda.set_per_process_memory_fraction") as change:
            with windows_vram_budget("cuda", 3.) as cap:
                self.assertEqual(cap, 17 << 30)
            change.assert_called_with(.75, "cuda")
            change.side_effect = [None, RuntimeError("secondary")]
            with self.assertRaisesRegex(ValueError, "primary"):
                with windows_vram_budget("cuda", 0.) as cap:
                    self.assertEqual(cap, 18 << 30)
                    raise ValueError("primary")
            with self.assertRaisesRegex(RuntimeError, "Insufficient"):
                with windows_vram_budget("cuda", 21.):
                    self.fail()

    def test_attention_lower_bound_and_live_prompt_device(self):
        check_attention_budget(156800, 19 << 30)
        for n in (351648, 625152, 916608):
            with self.assertRaisesRegex(RuntimeError, "Full attention"):
                check_attention_budget(n, 19 << 30)
        with TemporaryDirectory() as tmp, patch("torch.cuda.mem_get_info", return_value=(20, 24)):
            root = Path(tmp)/"Ref2VA"/"text_encoder"
            root.mkdir(parents=True)
            dev = torch.device("cuda:0")
            for size, expected in ((62, "cpu"), (12, "cuda")):
                (root/"model.safetensors.index.json").write_text(
                    json.dumps({"metadata": {"total_size": size}}))
                self.assertEqual(_text_device(tmp, dev, 1).type, expected)
                self.assertEqual(_text_device(tmp, dev, 2), dev)

    def test_watermark_includes_activation_at_exact_boundary(self):
        off = DiTBlockOffloader(_ToyDiT(), device=torch.device("cpu"))
        self.assertEqual(off.prefetch_blocks, 2)
        self.assertEqual(off.vram_reserve_bytes, 3 << 30)
        off._is_cuda = True
        off._observed_activation_bytes = 9 << 30
        threshold = (12 << 30) + off.block_bytes[1]
        with patch("h3vsr.offload._available_cuda_bytes", side_effect=[threshold-1, threshold]):
            self.assertFalse(off._can_prefetch_next(1))
            self.assertTrue(off._can_prefetch_next(1))
        off._is_cuda = False
        self.assertEqual(off.stats()["observed_activation_gb"], 9.)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_100_blocks_one_measurement_and_prior_stage_peak(self):
        device = torch.device("cuda", 0)
        model = _ToyDiT(num_blocks=50).eval()
        monitor = InferenceMonitor(device=device, enabled=False)
        off = attach_dit_block_offloader(model, device=device)
        off.before_peak_reset = monitor.capture_cuda_peaks
        with torch.inference_mode(), monitor.stage("denoise"):
            prior = torch.empty(16 << 20, device=device, dtype=torch.uint8)
            del prior
            x = torch.randn(4, 32, device=device)
            with patch.object(torch.cuda, "reset_peak_memory_stats",
                              wraps=torch.cuda.reset_peak_memory_stats) as reset:
                model(x)
                measured = off._observed_activation_bytes
                model(x)
                reset.assert_called_once()
                self.assertEqual(measured, off._observed_activation_bytes)
                self.assertGreater(measured, 0)
        self.assertGreaterEqual(monitor.stages["denoise"]["vram_stage_peak_allocated_gb"], .015)
        self.assertEqual(off.stats()["total_blocks_run"], 100)
        off.release()

    def test_transfer_failure_only_suppressed_during_unwind(self):
        model = _ToyDiT(num_blocks=1)
        off = DiTBlockOffloader(model, device=torch.device("cpu"))
        off._is_cuda = True
        off.transfer_stream = Mock()
        off.transfer_stream.synchronize.side_effect = RuntimeError("transfer")
        with patch("torch.cuda.current_stream", return_value=None):
            with patch.object(off, "_stage_block_to_device", side_effect=ValueError("primary")):
                with self.assertRaisesRegex(ValueError, "primary"):
                    off.run_blocks(model.blocks, torch.ones(1, 32))
            off._activation_measured = True
            staged = SimpleNamespace(ready_event=None,
                                     gpu_tensors=[s.cpu_tensor.clone() for s in off.block_slots[0]])
            with patch.object(off, "_stage_block_to_device", return_value=staged):
                with self.assertRaisesRegex(RuntimeError, "transfer"):
                    off.run_blocks(model.blocks, torch.ones(1, 32))
        self.assertIs(model.blocks[0].norm.weight, off.block_slots[0][0].cpu_param)

    def test_offloader_consumes_initial_embedding(self):
        model = _ToyDiT(num_blocks=2).eval()
        initial = [torch.randn(4, 32)]
        with torch.no_grad():
            expected = model.blocks[1](model.blocks[0](initial[0]))
            off = DiTBlockOffloader(model, device=torch.device("cpu"))
            actual = off.run_blocks(model.blocks, initial)
            self.assertEqual(initial, [])
            torch.testing.assert_close(actual, expected)

    def _verify_equivalence(self, device: torch.device, prefetch_blocks: int) -> None:
        torch.manual_seed(123)
        ref_model = _ToyDiT(dim=32, num_blocks=6).eval().to(device)
        offload_model = _ToyDiT(dim=32, num_blocks=6).eval()
        # Copy both parameters and non-persistent LoRA buffers
        for p_ref, p_off in zip(ref_model.parameters(), offload_model.parameters()):
            p_off.data.copy_(p_ref.data.cpu())
        for b_ref, b_off in zip(ref_model.buffers(), offload_model.buffers()):
            b_off.data.copy_(b_ref.data.cpu())

        offloader = attach_dit_block_offloader(
            offload_model,
            device=device,
            prefetch_blocks=prefetch_blocks,
            vram_reserve_gb=0.0,
        )
        # Non-block modules on compute device; all block params & buffers on CPU
        self.assertEqual(offload_model.in_proj.weight.device.type, device.type)
        self.assertEqual(offload_model.out_proj.weight.device.type, device.type)
        for block in offload_model.blocks:
            for p in block.parameters():
                self.assertEqual(p.device.type, "cpu")
            for b in block.buffers():
                self.assertEqual(b.device.type, "cpu")

        x = torch.randn(4, 32, device=device)
        with torch.inference_mode():
            y_ref = ref_model(x, scale=0.25)
            # Run two steps to verify repeated forward passes & zero-D2H master integrity
            y_off_1 = offload_model(x, scale=0.25)
            y_off_2 = offload_model(x, scale=0.25)

        torch.testing.assert_close(y_off_1, y_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(y_off_2, y_ref, atol=1e-5, rtol=1e-5)
        # After forward, every block parameter and buffer must be back on CPU
        for block in offload_model.blocks:
            for p in block.parameters():
                self.assertEqual(p.device.type, "cpu")
            for b in block.buffers():
                self.assertEqual(b.device.type, "cpu")
        self.assertEqual(offloader.stats()["total_blocks_run"], 12)
        if prefetch_blocks > 0:
            self.assertGreater(offloader.stats()["total_prefetch_hits"], 0)
        offloader.release()

    def test_offloader_cpu_equivalence(self) -> None:
        for prefetch in (0, 1, 3):
            with self.subTest(prefetch=prefetch):
                self._verify_equivalence(torch.device("cpu"), prefetch)

    def test_offloader_cuda_equivalence_and_watermark(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        device = torch.device("cuda", 0)
        for prefetch in (0, 2, 3):
            with self.subTest(prefetch=prefetch):
                self._verify_equivalence(device, prefetch)

        # Verify watermark pause triggers gracefully when reserve exceeds total VRAM
        model = _ToyDiT(dim=32, num_blocks=4).eval()
        offloader = attach_dit_block_offloader(
            model,
            device=device,
            prefetch_blocks=3,
            vram_reserve_gb=10_000.0,
        )
        x = torch.randn(2, 32, device=device)
        with torch.inference_mode():
            out = model(x)
        self.assertEqual(out.shape, (2, 32))
        self.assertGreater(offloader.stats()["total_watermark_pauses"], 0)
        self.assertEqual(offloader.stats()["total_prefetch_hits"], 0)
        offloader.release()


class PromptCacheTests(unittest.TestCase):
    def test_save_and_load_prompt_embeds_roundtrip(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / DEFAULT_PROMPT_CACHE_FILENAME
            hidden = torch.randn(17, HIDDEN_SIZE, dtype=torch.bfloat16)
            tags = torch.ones(17, dtype=torch.long)
            saved = save_prompt_embeds(path, hidden, tags, prompt=DEFAULT_GENERIC_PROMPT)
            self.assertTrue(saved.is_file())

            loaded_hidden, loaded_tags, meta = load_prompt_embeds(saved)
            torch.testing.assert_close(loaded_hidden, hidden)
            torch.testing.assert_close(loaded_tags, tags)
            self.assertEqual(meta["token_count"], 17)
            self.assertEqual(meta["prompt"], DEFAULT_GENERIC_PROMPT)
            self.assertFalse(meta["has_reference_images"])

    def test_rejects_malformed_shapes(self) -> None:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.pt"
            with self.assertRaises(ValueError):
                save_prompt_embeds(
                    path,
                    torch.randn(5, 16, dtype=torch.bfloat16),
                    torch.ones(5, dtype=torch.long),
                    prompt="bad",
                )


class MonitoringTests(unittest.TestCase):
    def test_failed_sync_and_sampling_cannot_hide_root_error(self):
        monitor = InferenceMonitor(device=torch.device("cuda:0"), enabled=False)
        with patch("torch.cuda.is_available", return_value=True), patch(
                "torch.cuda.memory_allocated", return_value=0), patch(
                "torch.cuda.reset_peak_memory_stats"), patch(
                "torch.cuda.synchronize", side_effect=[None, RuntimeError("sync")]), patch.object(
                monitor, "_sample_peaks", side_effect=RuntimeError("sampling")):
            with self.assertRaisesRegex(ValueError, "root"):
                with monitor.stage("failure"):
                    raise ValueError("root")

    def test_json_log_and_concise_terminal_summary(self) -> None:
        with TemporaryDirectory() as tmp:
            out_mp4 = Path(tmp) / "restored.mp4"
            metrics_path, log_path = default_monitor_paths(out_mp4)
            self.assertEqual(metrics_path.name, "restored.metrics.json")
            self.assertEqual(log_path.name, "restored.log")

            monitor = InferenceMonitor(
                device=torch.device("cpu"),
                metrics_path=metrics_path,
                log_path=log_path,
                enabled=True,
            )
            monitor.start()
            monitor.set_metadata("output", str(out_mp4))
            with monitor.stage("prepare_media", "Preparing media"):
                pass
            with monitor.stage("denoise_latents", "Denoising"):
                monitor.record_step_time(1, 0.1234)
                monitor.record_step_time(2, 0.2345)
            report = monitor.finish()

            self.assertTrue(metrics_path.is_file())
            self.assertTrue(log_path.is_file())
            saved = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.assertIn("prepare_media", saved["stages"])
            self.assertIn("denoise_latents", saved["stages"])
            self.assertEqual(saved["denoise_steps_sec"]["step_1"], 0.1234)
            self.assertGreaterEqual(saved["total_inference_sec"], 0.0)
            self.assertGreater(saved["memory"]["peak_ram_gb"], 0.0)

            summary = "\n".join(monitor.format_terminal_summary(report))
            self.assertIn("Total Inference Time", summary)
            self.assertIn("Peak VRAM", summary)
            self.assertIn("Peak Host RAM", summary)
            # Terminal summary must NOT dump per-stage timings
            self.assertNotIn("prepare_media", summary)
            self.assertNotIn("denoise_latents", summary)


class DecoderReuseTests(unittest.TestCase):
    def test_decoder_only_device_move_and_no_audio_load(self) -> None:
        class SplitFakeVAE(nn.Module):
            vae_ratio = 16
            processor = SimpleNamespace(revert_tensor=lambda x: x)

            def __init__(self) -> None:
                super().__init__()
                self.encoder = nn.Linear(4, 4)
                self.quant_conv = nn.Linear(4, 4)
                self.decoder = nn.Linear(4, 4)
                self.post_quant_conv = nn.Linear(4, 4)
                self.moved = []

            def split_tiles(self, length, is_decoder):
                return [0], [], []

            def decode_base(self, visual):
                return torch.zeros(1, 3, 5, 8, 8)

        vae = SplitFakeVAE()
        with patch("digitalhuman_h3.model.output.configure_bundled_video_vae_tile_parallel"):
            decoder = H3LatentDecoder(
                video_vae=vae,
                video_config={"latents_mean": [0.0] * 24, "latents_std": [1.0] * 24},
                load_audio=False,
            )
            self.assertIsNone(decoder.audio_vae)
            self.assertIsNone(decoder.audio_config)
            frames = decoder.decode_video(
                video_latents=torch.zeros(1, 24, 2, 16, 16),
                device=torch.device("cpu"),
            )
            self.assertEqual(tuple(frames.shape), (1, 3, 5, 8, 8))


class SingleProcessCLITests(unittest.TestCase):
    def test_cli_defaults_to_prompt_cache_and_single_process(self) -> None:
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights_dir = root / "weights"
            (weights_dir / "Ref2VA").mkdir(parents=True)
            (weights_dir / "config.json").write_text(
                json.dumps({"adapter_file": "adapter.safetensors"}), encoding="utf-8"
            )
            (weights_dir / "adapter.safetensors").write_bytes(b"")
            (weights_dir / "upsampler.safetensors").write_bytes(b"")
            (weights_dir / DEFAULT_PROMPT_CACHE_FILENAME).write_bytes(b"stub")
            input_mp4 = root / "in.mp4"
            input_mp4.write_bytes(b"")
            output_mp4 = root / "out.mp4"

            captured = {}

            def fake_restore(args):
                captured["args"] = args

            with patch("h3vsr.pipeline.restore", side_effect=fake_restore), patch(
                "h3vsr.cli.subprocess.run"
            ) as mock_subproc:
                cli_main(
                    [
                        "--input",
                        str(input_mp4),
                        "--output",
                        str(output_mp4),
                        "--model-root",
                        str(weights_dir),
                        "--weights",
                        str(weights_dir),
                    ]
                )
            # tp=1, ulysses=1 must NOT invoke torch.distributed.run
            mock_subproc.assert_not_called()
            args = captured["args"]
            self.assertEqual(args.scale, 2)
            self.assertEqual(args.dit_prefetch_blocks, 2)
            self.assertEqual(args.vram_reserve_gb, 3.0)
            self.assertEqual(args.tp, 1)
            self.assertEqual(args.ulysses, 1)
            self.assertEqual(args.prompt_embeds, weights_dir / DEFAULT_PROMPT_CACHE_FILENAME)
            self.assertIsNone(args.prompt)


if __name__ == "__main__":
    unittest.main()
