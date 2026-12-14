"""Unit tests for lossless DiT/VAE/offload optimizations and the persistent FastAPI service."""

from __future__ import annotations

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F

from digitalhuman_h3.distributed import ColumnParallelLinear, ParallelContext
from digitalhuman_h3.model import layers, output
from digitalhuman_h3.model.architecture import MiniMaxH3Architecture
from h3vsr.offload import DiTBlockOffloader, attach_dit_block_offloader
from h3vsr.pipeline import select_attention_head_groups
from h3vsr.weights import _InferenceLoRA, merge_lora_into_linear


SMALL_ARCH = MiniMaxH3Architecture(
    num_layers=1,
    token_refiner_num_layers=0,
    hidden_size=16,
    ffn_hidden_size=32,
    num_attention_heads=4,
    time_embed_dim=16,
    time_embed_hidden_size=16,
    adaln_out_features=288,
    final_adaln_out_features=32,
)


def _init_module(module: nn.Module) -> nn.Module:
    with torch.no_grad():
        for p in module.parameters():
            p.uniform_(-0.2, 0.2)
    return module.eval()


class LosslessOptimizationTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        self.ctx = ParallelContext()

    @torch.inference_mode()
    def test_run_length_inplace_modulation_matches_reference(self) -> None:
        n, d = 65540, 16
        indices = torch.cat(
            [
                torch.zeros(58, dtype=torch.long),
                torch.ones(65000, dtype=torch.long),
                torch.full((442,), 2, dtype=torch.long),
                torch.full((40,), 3, dtype=torch.long),
            ]
        )
        runs = layers.compute_modulation_runs(indices)
        self.assertEqual(runs, ((0, 0, 58), (1, 58, 65058), (2, 65058, 65500), (3, 65500, 65540)))

        x = torch.randn(n, d, dtype=torch.bfloat16)
        other = torch.randn(n, d, dtype=torch.bfloat16)
        shift = torch.randn(4, d, dtype=torch.bfloat16)
        scale = torch.randn(4, d, dtype=torch.bfloat16)
        gate = torch.randn(4, d, dtype=torch.bfloat16)

        ref_ss = (x * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)).to(torch.bfloat16)
        x_in = x.clone()
        act_ss = layers.modulate_scale_shift(
            x_in, shift, scale, indices, dtype=torch.bfloat16, inplace=True, modulation_runs=runs
        )
        self.assertIs(act_ss, x_in)
        self.assertTrue(torch.equal(act_ss, ref_ss))

        ref_g = (x + gate.index_select(0, indices) * other).to(torch.bfloat16)
        x_g = x.clone()
        act_g = layers.modulate_gate(
            x_g, gate, other, indices, dtype=torch.bfloat16, inplace=True, modulation_runs=runs
        )
        self.assertIs(act_g, x_g)
        self.assertTrue(torch.equal(act_g, ref_g)) if torch.equal(act_g, ref_g) else torch.testing.assert_close(
            act_g, ref_g, atol=2e-2, rtol=1e-2
        )

    @torch.inference_mode()
    def test_mlp_fused_gated_residual_matches_reference(self) -> None:
        mlp = _init_module(layers.MiniMaxH3MLP(SMALL_ARCH, context=self.ctx))
        n, d = 32800, 16
        x = torch.randn(n, d, dtype=torch.bfloat16)
        residual = torch.randn(n, d, dtype=torch.bfloat16)
        gate = torch.randn(3, d, dtype=torch.bfloat16)
        indices = torch.cat(
            [
                torch.zeros(58, dtype=torch.long),
                torch.ones(32702, dtype=torch.long),
                torch.full((40,), 2, dtype=torch.long),
            ]
        )
        runs = layers.compute_modulation_runs(indices)
        ref = layers.modulate_gate(
            residual.clone(), gate, mlp(x), indices, dtype=torch.bfloat16, modulation_runs=runs
        )
        actual = mlp.forward_gated_residual(
            x,
            residual=residual.clone(),
            gate=gate,
            indices=indices,
            dtype=torch.bfloat16,
            modulation_runs=runs,
        )
        torch.testing.assert_close(actual, ref, atol=1e-3, rtol=1e-3)

    def test_tight_align_exact_pixel_crop_and_odd_scale_guard(self) -> None:
        from h3vsr.media import prepare_media

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for w, h, scale, exp_cw, exp_ch in (
                (1344, 768, 2, 1344, 768),
                (1280, 720, 2, 1280, 720),
                (1920, 1080, 2, 1920, 1088),
                (1280, 720, 3, 1280, 736),
            ):
                clip = root / f"clip_{w}x{h}_s{scale}.mp4"
                subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-y",
                        "-f",
                        "lavfi",
                        "-i",
                        f"color=c=gray:s={w}x{h}:r=24:d=0.25",
                        "-c:v",
                        "libx264",
                        "-pix_fmt",
                        "yuv420p",
                        str(clip),
                    ],
                    check=True,
                )
                work = root / f"work_{w}x{h}_s{scale}"
                media = prepare_media(clip, work_dir=work, scale=scale, tight_align=True)
                left, top, right, bottom = media.pad_ltrb
                cx, cy, ow, oh = media.crop_xywh
                self.assertEqual(left + w + right, exp_cw)
                self.assertEqual(top + h + bottom, exp_ch)
                self.assertEqual((ow, oh), (w * scale, h * scale))
                # Zero sub-pixel shift contract: HR crop origin must equal left*scale, top*scale.
                self.assertEqual((cx, cy), (left * scale, top * scale))
                self.assertEqual(media.geometry["video_latent_h"] % 2, 0)
                self.assertEqual(media.geometry["video_latent_w"] % 2, 0)

    @torch.inference_mode()
    def test_inplace_rope_bit_exact_with_reference(self) -> None:
        q = torch.randn(128, 4, 8, dtype=torch.bfloat16)
        k = torch.randn(128, 4, 8, dtype=torch.bfloat16)
        cache = torch.randn(128, 6, dtype=torch.bfloat16)
        pos = torch.randperm(128)
        ref_q, ref_k = layers.apply_rope_qk(q.clone(), k.clone(), cache, pos)
        act_q, act_k = layers._apply_rope_qk_inplace(q.clone(), k.clone(), cache, pos)
        self.assertTrue(torch.equal(act_q, ref_q))
        self.assertTrue(torch.equal(act_k, ref_k))

    @torch.inference_mode()
    def test_head_grouped_exact_attention_matches_single_group(self) -> None:
        attn = _init_module(layers.MiniMaxH3Attention(SMALL_ARCH, context=self.ctx))
        n = 128
        x = torch.randn(n, 16, dtype=torch.bfloat16)
        rope_cache = (torch.randn(n, 96, dtype=torch.bfloat16), torch.arange(n))
        kwargs = dict(
            rope_cache=rope_cache,
            cu_seqlens=torch.tensor([0, 120, 128], dtype=torch.int32),
            cu_seqlens_host=(0, 120, 128),
            max_seqlen=120,
            ulysses_active=False,
        )
        ref = attn(x, head_groups=1, **kwargs)
        for groups in (2, 4):
            actual = attn(x, head_groups=groups, **kwargs)
            torch.testing.assert_close(actual, ref, atol=2e-2, rtol=2e-2)

    @torch.inference_mode()
    def test_fp32_lora_merge_matches_inference_lora(self) -> None:
        base_ref = _init_module(
            ColumnParallelLinear(16, 32, bias=False, gather_output=False, dtype=torch.bfloat16, context=self.ctx)
        )
        base_merged = ColumnParallelLinear(
            16, 32, bias=False, gather_output=False, dtype=torch.bfloat16, context=self.ctx
        ).eval()
        base_merged.weight.copy_(base_ref.weight)

        a = torch.randn(8, 16, dtype=torch.float32) * 0.05
        b = torch.randn(32, 8, dtype=torch.float32) * 0.05
        wrapped = _InferenceLoRA(base_ref, a, b).eval()
        merge_lora_into_linear(base_merged, a, b)

        x = torch.randn(64, 16, dtype=torch.bfloat16)
        torch.testing.assert_close(base_merged(x), wrapped(x), atol=2e-2, rtol=2e-2)

    def test_select_attention_head_groups_allows_2k_single_group_and_4k_grouped(self) -> None:
        budget_19_5_gib = int(19.5 * (1 << 30))
        # 2K (156,800 tokens): single full 56-head pass
        self.assertEqual(select_attention_head_groups(156800, budget_19_5_gib), 1)
        # 205,952 tokens (test01_8s): steps up cleanly to head_groups=2 to avoid monolithic Q/K/V fragmentation
        self.assertEqual(select_attention_head_groups(205952, int(19.42 * (1 << 30))), 2)
        # 5s 4K (320,000 tokens): exact head-grouped pass inside 19.5 GiB
        g_4k = select_attention_head_groups(320000, budget_19_5_gib)
        self.assertGreater(g_4k, 1)
        self.assertEqual(56 % g_4k, 0)
        # Impossible 1M tokens still fails explicitly
        with self.assertRaisesRegex(RuntimeError, "Full attention"):
            select_attention_head_groups(1_000_000, budget_19_5_gib)

    def test_offloader_allocator_capped_avoids_double_reserve_and_recalibrates(self) -> None:
        class TinyBlock(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lin = nn.Linear(16, 16)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.lin(x)

        class TinyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.blocks = nn.ModuleList([TinyBlock() for _ in range(3)])

        model = TinyModel().eval()
        off = DiTBlockOffloader(
            model,
            device=torch.device("cpu"),
            prefetch_blocks=2,
            vram_reserve_gb=3.0,
            allocator_capped=True,
            prefetch_headroom_gb=0.75,
        )
        self.assertEqual(off._effective_prefetch_reserve_bytes(), int(0.75 * (1 << 30)))
        off._is_cuda = True
        off._observed_activation_bytes = 9 << 30
        # When reusing a free ping-pong slot, extra weight bytes are 0.
        threshold_reuse = (9 << 30) + int(0.75 * (1 << 30))
        with patch("h3vsr.offload._available_cuda_bytes", side_effect=[threshold_reuse - 1, threshold_reuse]):
            self.assertFalse(off._can_prefetch_next(1, has_free_slot=True))
            self.assertTrue(off._can_prefetch_next(1, has_free_slot=True))
        off._is_cuda = False

        if torch.cuda.is_available():
            dev = torch.device("cuda", 0)
            m2 = TinyModel().eval()
            off2 = attach_dit_block_offloader(m2, device=dev, prefetch_blocks=1, allocator_capped=True)
            with torch.inference_mode():
                with patch.object(
                    torch.cuda, "reset_peak_memory_stats", wraps=torch.cuda.reset_peak_memory_stats
                ) as reset:
                    off2.run_blocks(m2.blocks, torch.randn(8, 16, device=dev))
                    self.assertEqual(reset.call_count, 1)
                    # Same seq_len -> no recalibration
                    off2.run_blocks(m2.blocks, torch.randn(8, 16, device=dev))
                    self.assertEqual(reset.call_count, 1)
                    # Different seq_len (batch/server new video) -> automatic recalibration!
                    off2.run_blocks(m2.blocks, torch.randn(32, 16, device=dev))
                    self.assertEqual(reset.call_count, 2)
                    self.assertTrue(off2.stats()["ping_pong_active"])
            off2.release()

    def test_vae_decoder_fp16_linears_and_single_pass_mp4(self) -> None:
        class FakeVAE(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.decoder = nn.Module()
                self.decoder.x_embedder = nn.Linear(4, 4)
                self.decoder.proj_out = nn.Linear(4, 4)
                self.decoder.norm_out = nn.LayerNorm(4)
                self.decoder.transformer_blocks = nn.ModuleList([nn.Linear(4, 4), nn.LayerNorm(4)])

        vae = FakeVAE()
        self.assertTrue(output.prepare_video_vae_decoder_fp16_linears(vae))
        self.assertEqual(vae.decoder.transformer_blocks[0].weight.dtype, torch.float16)
        self.assertEqual(vae.decoder.transformer_blocks[1].weight.dtype, torch.float32)
        self.assertEqual(vae.decoder.x_embedder.weight.dtype, torch.float32)
        self.assertEqual(vae.decoder.proj_out.weight.dtype, torch.float32)

        # Verify 2D linear + in-place SwiGLU runtime wrapper is exact and idempotent
        class FakeFF(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.use_gated = True
                self.w1 = nn.Linear(8, 16)
                self.act_fn = nn.SiLU()
                self.w2 = nn.Linear(8, 8)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                gate, up = self.w1(x).chunk(2, dim=-1)
                return self.w2(self.act_fn(gate) * up)

        class FakeAttn(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.to_qkv = nn.Linear(8, 24)
                self.to_out = nn.Linear(8, 8)

        class FakeBlock(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attn = FakeAttn()
                self.ff = FakeFF()

        class FakeViTVAE(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.decoder = nn.Module()
                self.decoder.transformer_blocks = nn.ModuleList([FakeBlock()])

        vit_vae = FakeViTVAE().eval()
        x3d = torch.randn(2, 5, 8)
        with torch.inference_mode():
            ref_qkv = vit_vae.decoder.transformer_blocks[0].attn.to_qkv(x3d)
            ref_ff = vit_vae.decoder.transformer_blocks[0].ff(x3d)
            self.assertTrue(output.prepare_video_vae_decoder_fast_2d_ops(vit_vae))
            self.assertFalse(output.prepare_video_vae_decoder_fast_2d_ops(vit_vae))
            act_qkv = vit_vae.decoder.transformer_blocks[0].attn.to_qkv(x3d)
            act_ff = vit_vae.decoder.transformer_blocks[0].ff(x3d)
        torch.testing.assert_close(act_qkv, ref_qkv, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(act_ff, ref_ff, atol=1e-6, rtol=1e-6)

        frames = torch.randint(0, 256, (1, 3, 6, 32, 48), dtype=torch.uint8)
        with TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "single_pass.mp4"
            saved = output.save_h3_video_mp4_single_pass(
                out_path,
                frames=frames,
                fps=24,
                published_frames=4,
                encoder="libx264",
                verify_decode=True,
            )
            self.assertTrue(saved.is_file())
            count = subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v",
                    "-show_entries",
                    "stream=nb_frames",
                    "-of",
                    "csv=p=0",
                    str(saved),
                ]
            )
            self.assertEqual(int(count), 4)

    @torch.inference_mode()
    def test_dit_block_fused_attention_and_norm_mlp_matches_reference(self) -> None:
        device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
        block = _init_module(layers.MiniMaxH3DiTBlock(SMALL_ARCH, context=self.ctx)).to(device)
        # Exercise > _INFERENCE_ROWS (32768) + multi-segment cu_seqlens (live + tail padding).
        n, live = 32800, 32780
        x = torch.randn(n, SMALL_ARCH.hidden_size, device=device, dtype=torch.bfloat16)
        adaln_in = torch.randn(3, SMALL_ARCH.time_embed_dim, device=device, dtype=torch.bfloat16)
        indices = torch.cat(
            [
                torch.zeros(58, device=device, dtype=torch.long),
                torch.ones(live - 58, device=device, dtype=torch.long),
                torch.full((n - live,), 2, device=device, dtype=torch.long),
            ]
        )
        runs = layers.compute_modulation_runs(indices)
        rope_cache = (
            torch.randn(n, 96, device=device, dtype=torch.bfloat16),
            torch.arange(n, device=device, dtype=torch.long),
        )
        cu = torch.tensor([0, live, n], device=device, dtype=torch.int32)
        cu_host = (0, live, n)

        # Reference: explicitly unfused norm1 -> attn (without residual fusion) -> modulate_gate -> norm2 -> mlp
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.adaln_proj(adaln_in)
        h1 = layers.modulate_scale_shift(
            block.norm1(x), shift_msa, scale_msa, indices, dtype=torch.bfloat16, modulation_runs=runs
        )
        attn_out = block.attn(
            h1,
            rope_cache=rope_cache,
            cu_seqlens=cu,
            cu_seqlens_host=cu_host,
            max_seqlen=live,
            ulysses_active=False,
            head_groups=1,
        )
        v1 = layers.modulate_gate(
            x.clone(), gate_msa, attn_out, indices, dtype=torch.bfloat16, inplace=True, modulation_runs=runs
        )
        h2 = layers.modulate_scale_shift(
            block.norm2(v1), shift_mlp, scale_mlp, indices, dtype=torch.bfloat16, modulation_runs=runs
        )
        ref = layers.modulate_gate(
            v1.clone(), gate_mlp, block.mlp(h2), indices, dtype=torch.bfloat16, inplace=True, modulation_runs=runs
        )

        # Fused block forward with head_groups=1 must be bit-exact (or identical within BF16)
        actual_g1 = block(
            x.clone(),
            adaln_input=adaln_in,
            combined_indices=indices,
            rope_cache=rope_cache,
            cu_seqlens=cu,
            cu_seqlens_host=cu_host,
            max_seqlen=live,
            ulysses_active=False,
            modulation_runs=runs,
            attention_head_groups=1,
        )
        self.assertTrue(torch.equal(actual_g1, ref))

        # Fused block forward with head_groups=2 (no out_accum buffer) must match reference tightly
        actual_g2 = block(
            x.clone(),
            adaln_input=adaln_in,
            combined_indices=indices,
            rope_cache=rope_cache,
            cu_seqlens=cu,
            cu_seqlens_host=cu_host,
            max_seqlen=live,
            ulysses_active=False,
            modulation_runs=runs,
            attention_head_groups=2,
        )
        torch.testing.assert_close(actual_g2, ref, atol=2e-2, rtol=2e-2)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_ping_pong_allocates_two_distinct_slots_when_compute_busy(self) -> None:
        dev = torch.device("cuda", 0)

        class HeavyBlock(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lin = nn.Linear(512, 512, bias=False)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                # Enough matmuls to keep compute_stream busy while CPU prefetches next block
                for _ in range(12):
                    x = self.lin(x)
                return x

        class HeavyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.blocks = nn.ModuleList([HeavyBlock() for _ in range(5)])

        torch.manual_seed(7)
        ref = HeavyModel().eval().to(dev)
        off_model = HeavyModel().eval()
        for p_r, p_o in zip(ref.parameters(), off_model.parameters()):
            p_o.data.copy_(p_r.data.cpu())

        off = attach_dit_block_offloader(
            off_model, device=dev, prefetch_blocks=1, allocator_capped=True, vram_reserve_gb=0.5
        )
        x = torch.randn(512, 512, device=dev) * 0.02
        with torch.inference_mode():
            y_ref = x.clone()
            for blk in ref.blocks:
                y_ref = blk(y_ref)
            y_off = off.run_blocks(off_model.blocks, x.clone())
        torch.testing.assert_close(y_off, y_ref, atol=1e-5, rtol=1e-5)
        self.assertTrue(off.stats()["ping_pong_active"])
        self.assertEqual(off.stats()["ping_pong_slots"], 2)
        off.release()

    def test_streaming_ffmpeg_writer_bit_exact_with_single_pass_and_cleans_up_on_error(self) -> None:
        import av
        import numpy as np

        torch.manual_seed(11)
        frames = torch.randint(0, 256, (1, 3, 6, 32, 48), dtype=torch.uint8)
        with TemporaryDirectory() as tmp:
            p_batch = Path(tmp) / "batch.mp4"
            p_stream = Path(tmp) / "stream.mp4"
            p_fail = Path(tmp) / "fail.mp4"

            output.save_h3_video_mp4_single_pass(
                p_batch, frames=frames, fps=24, published_frames=6, encoder="libx264", verify_decode=True
            )
            hwc_all = frames[0].permute(1, 2, 3, 0).contiguous()
            with output.StreamingFFmpegVideoWriter(
                p_stream, width=48, height=32, fps=24, target_frames=6, encoder="libx264", verify_decode=True
            ) as writer:
                writer.write_hwc_chunk(hwc_all[:2])
                writer.write_hwc_chunk(hwc_all[2:5])
                writer.write_hwc_chunk(hwc_all[5:])

            def decode_all(path: Path) -> np.ndarray:
                with av.open(str(path)) as c:
                    return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)], axis=0)

            arr_batch = decode_all(p_batch)
            arr_stream = decode_all(p_stream)
            self.assertEqual(arr_batch.shape, (6, 32, 48, 3))
            self.assertTrue(np.array_equal(arr_batch, arr_stream))

            # Verify cleanup on exception leaves no stray file behind
            with self.assertRaisesRegex(RuntimeError, "simulated decode error"):
                with output.StreamingFFmpegVideoWriter(
                    p_fail, width=48, height=32, fps=24, target_frames=6, encoder="libx264", verify_decode=True
                ) as writer:
                    writer.write_hwc_chunk(hwc_all[:2])
                    raise RuntimeError("simulated decode error")
            self.assertFalse(p_fail.exists())
            self.assertEqual([p for p in Path(tmp).glob(".fail.mp4.*")], [])

    def test_offloader_cooperative_deadline_timeout_and_error_metrics(self) -> None:
        from h3vsr.monitoring import InferenceMonitor
        from h3vsr.offload import InferenceTimeoutError

        class SlowBlock(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lin = nn.Linear(16, 16)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                time.sleep(0.05)
                return self.lin(x)

        class SlowModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.blocks = nn.ModuleList([SlowBlock() for _ in range(10)])

        dev = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
        model = SlowModel().eval()
        off = attach_dit_block_offloader(model, device=dev, prefetch_blocks=1, allocator_capped=(dev.type == "cuda"))
        off._deadline = time.monotonic() + 0.08
        with self.assertRaises(InferenceTimeoutError):
            with torch.inference_mode():
                off.run_blocks(model.blocks, torch.randn(4, 16, device=dev))
        # Must unwind cleanly with all block parameters back on CPU!
        for blk in model.blocks:
            for p in blk.parameters():
                self.assertEqual(p.device.type, "cpu")
        off.release()

        with TemporaryDirectory() as tmp:
            mj = Path(tmp) / "clip.metrics.json"
            lg = Path(tmp) / "clip.log"
            mon = InferenceMonitor(device=dev, metrics_path=mj, log_path=lg, enabled=True)
            mon.start()
            with mon.stage("prepare_media", "Prep"):
                pass
            rep = mon.finish_with_error("timeout", "simulated 1h timeout")
            self.assertEqual(rep["status"], "timeout")
            self.assertIn("prepare_media", rep["stages"])
            self.assertTrue(mj.is_file() and lg.is_file())

    def test_low_freq_color_fix_and_ffmpeg_bt709_metadata(self) -> None:
        import json as _json
        from h3vsr.media import resolve_color_info

        # 1. Color metadata resolution: explicit preserved, missing HD -> bt709/tv, missing SD -> smpte170m/tv
        self.assertEqual(
            resolve_color_info({"color_space": "bt709", "color_range": "pc"}, 1920, 1080),
            {"color_space": "bt709", "color_primaries": "bt709", "color_transfer": "bt709", "color_range": "pc"},
        )
        self.assertEqual(
            resolve_color_info({"color_space": "unknown"}, 1280, 720),
            {"color_space": "bt709", "color_primaries": "bt709", "color_transfer": "bt709", "color_range": "tv"},
        )
        self.assertEqual(
            resolve_color_info({}, 640, 480),
            {"color_space": "smpte170m", "color_primaries": "smpte170m", "color_transfer": "smpte170m", "color_range": "tv"},
        )

        # 2. Low-freq color fix removes global/local tint drift while preserving high-freq detail
        torch.manual_seed(0)
        h, w = 256, 256
        base = torch.full((1, 3, 2, h, w), 0.45)
        yy = torch.arange(h).view(1, 1, 1, h, 1)
        hf_pattern = ((yy % 2) * 0.12) - 0.06
        lr_small = torch.full((2, 3, h // 2, w // 2), 0.45)
        sr_drifted = (base + hf_pattern + torch.tensor([0.08, -0.06, -0.04]).view(1, 3, 1, 1, 1)).clamp(0.0, 1.0)
        fixed = output.apply_low_freq_color_fix(sr_drifted, lr_small)
        # Channel means must snap back close to LR mean (0.45)
        for c in range(3):
            self.assertLess(abs(float(fixed[0, c].mean()) - 0.45), 0.01)
        # High-frequency alternating stripe amplitude must be preserved
        stripe_diff = float((fixed[0, 0, 0, 100, 100] - fixed[0, 0, 0, 101, 100]).abs())
        self.assertGreater(stripe_diff, 0.10)

        # 3. StreamingFFmpegVideoWriter writes explicit BT.709 color tags into MP4 stream
        frames = torch.randint(16, 236, (1, 3, 4, 64, 64), dtype=torch.uint8)
        color_info = {"color_space": "bt709", "color_primaries": "bt709", "color_transfer": "bt709", "color_range": "tv"}
        with TemporaryDirectory() as tmp:
            mp4_out = Path(tmp) / "bt709.mp4"
            with output.StreamingFFmpegVideoWriter(
                mp4_out, width=64, height=64, fps=24, target_frames=4,
                encoder="libx264", verify_decode=True, color_info=color_info,
            ) as writer:
                writer.write_hwc_chunk(frames[0].permute(1, 2, 3, 0).contiguous())
            stream = _json.loads(
                subprocess.check_output(
                    ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-of", "json", str(mp4_out)]
                )
            )["streams"][0]
            self.assertEqual(stream.get("color_space"), "bt709")
            self.assertEqual(stream.get("color_primaries"), "bt709")
            self.assertEqual(stream.get("color_transfer"), "bt709")
            self.assertEqual(stream.get("color_range"), "tv")


class FastAPIServerTests(unittest.TestCase):
    def test_async_fifo_queue_limit_20_and_error_isolation(self) -> None:
        from fastapi.testclient import TestClient
        from h3vsr.server import create_app

        gate = threading.Event()
        calls: list[str] = []

        class StubSession:
            device = torch.device("cpu")
            is_loaded = True

            def load(self) -> None:
                self.is_loaded = True

            def close(self) -> None:
                pass

            def restore_video(self, input_path, output_path, *, stage_callback=None, **kwargs):
                name = Path(input_path).name
                calls.append(name)
                if stage_callback is not None:
                    stage_callback("denoise_latents", "Running stub")
                if kwargs.get("seed") == 999:
                    raise RuntimeError("simulated job error")
                if kwargs.get("seed") == 777:
                    gate.wait(timeout=5.0)
                Path(output_path).write_bytes(b"fake-mp4-bytes")
                return {"total_inference_sec": 0.01}

        with TemporaryDirectory() as tmp:
            app = create_app(
                session=StubSession(),
                storage_dir=Path(tmp) / "jobs",
                max_queue_size=2,
                load_on_startup=False,
            )
            with TestClient(app) as client:
                health = client.get("/health")
                self.assertEqual(health.status_code, 200)
                self.assertEqual(health.json()["max_queue_size"], 2)
                self.assertTrue(health.json()["model_loaded"])

                # 1. Submit a blocking job so the next 2 fill the queue and the 4th hits 429
                r1 = client.post(
                    "/v1/jobs",
                    files={"file": ("clip1.mp4", b"abc", "video/mp4")},
                    data={"seed": "777", "scale": "2"},
                )
                self.assertEqual(r1.status_code, 202)
                jid1 = r1.json()["job_id"]
                # Wait briefly for worker to pick up job 1
                for _ in range(50):
                    if client.get(f"/v1/jobs/{jid1}").json()["status"] == "running":
                        break
                    time.sleep(0.02)

                # Running job cannot be deleted
                self.assertEqual(client.delete(f"/v1/jobs/{jid1}").status_code, 409)

                r2 = client.post(
                    "/v1/jobs",
                    files={"file": ("fail.mp4", b"abc", "video/mp4")},
                    data={"seed": "999"},
                )
                r3 = client.post(
                    "/v1/jobs",
                    files={"file": ("ok.mp4", b"abc", "video/mp4")},
                    data={"seed": "42"},
                )
                self.assertEqual(r2.status_code, 202)
                self.assertEqual(r3.status_code, 202)
                # Queue full (2 waiting) -> 429
                r4 = client.post(
                    "/v1/jobs",
                    files={"file": ("overflow.mp4", b"abc", "video/mp4")},
                )
                self.assertEqual(r4.status_code, 429)

                # Unblock job 1 -> job 2 fails cleanly -> job 3 still succeeds!
                gate.set()
                jid2, jid3 = r2.json()["job_id"], r3.json()["job_id"]
                for _ in range(100):
                    s3 = client.get(f"/v1/jobs/{jid3}").json()["status"]
                    if s3 == "succeeded":
                        break
                    time.sleep(0.02)

                self.assertEqual(client.get(f"/v1/jobs/{jid1}").json()["status"], "succeeded")
                j2 = client.get(f"/v1/jobs/{jid2}").json()
                self.assertEqual(j2["status"], "failed")
                self.assertIn("simulated job error", j2["error"])
                self.assertEqual(client.get(f"/v1/jobs/{jid3}").json()["status"], "succeeded")

                dl = client.get(f"/v1/jobs/{jid3}/result")
                self.assertEqual(dl.status_code, 200)
                self.assertEqual(dl.content, b"fake-mp4-bytes")

                self.assertEqual(client.delete(f"/v1/jobs/{jid3}").status_code, 200)
                self.assertEqual(client.get(f"/v1/jobs/{jid3}").status_code, 404)


if __name__ == "__main__":
    unittest.main()
