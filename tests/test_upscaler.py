import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from h3vsr import upscaler
from h3vsr.engine import full_precision_reductions


class ConvTests(unittest.TestCase):
    def test_real_geometries_bound_conv_workspace(self):
        for t, h, w in ((37, 96, 168), (37, 96, 176), (37, 144, 264),
                        (37, 192, 352), (217, 96, 176)):
            with self.subTest(size=(t, h, w)), torch.device("meta"):
                conv = upscaler._Conv3d(512, 512)
                x = torch.empty(1, 512, t, h, w, dtype=torch.bfloat16)
                with patch.object(conv, "_conv_forward", side_effect=lambda tile, *_: tile) as call:
                    self.assertEqual(conv(x).shape, x.shape)
                    self.assertGreater(call.call_count, 1)
                    for args, _ in call.call_args_list:
                        self.assertLessEqual(args[0].numel()*27*2, 4*1024**3)

    def test_halos_short_tail_and_global_normalization(self):
        torch.manual_seed(9)
        conv = upscaler._Conv3d(2, 3).double()
        for t in (1, 2, 3, 7, 8):
            x = torch.randn(2, 2, t, 6, 5, dtype=torch.double).transpose(-1, -2)
            for tile in ((3, 5), (1, 3)):
                with patch.object(upscaler, "_conv_tile_shape", return_value=tile):
                    torch.testing.assert_close(conv(x), F.conv3d(x, conv.weight, conv.bias, padding=1),
                                               rtol=1e-13, atol=1e-13)
        block = upscaler._ResidualBlock(32).eval()
        x = torch.randn(1, 32, 9, 5, 6)
        emb = torch.randn(1, 64)
        ref = block(x, emb)
        with patch.object(upscaler, "_conv_tile_shape", return_value=(2, 5)):
            torch.testing.assert_close(block(x, emb), ref)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    @torch.inference_mode()
    def test_cuda_autocast_conv_boundaries(self):
        torch.manual_seed(12)
        conv = upscaler._Conv3d(32, 32).eval().cuda()
        x = torch.randn(1, 32, 17, 16, 24, device="cuda")
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16), full_precision_reductions():
            ref = conv(x)
            with patch.object(upscaler, "_conv_tile_shape", return_value=(5, 9)):
                actual = conv(x)
        self.assertEqual(actual.dtype, torch.bfloat16)
        # Different GEMM shapes can differ by a final BF16 rounding. Check the
        # error frequency as well as the amplitude, including both halo axes.
        self.assertLess((actual != ref).float().mean().item(), .005)
        torch.testing.assert_close(actual, ref, rtol=torch.finfo(torch.bfloat16).eps, atol=1e-5)
        # Exactly representable partial sums isolate any missing halo samples.
        conv.weight.fill_(1 / 32)
        conv.bias.zero_()
        x.sign_()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16), full_precision_reductions():
            ref = conv(x)
            with patch.object(upscaler, "_conv_tile_shape", return_value=(5, 9)):
                self.assertTrue(torch.equal(conv(x), ref))

    def test_reduction_policy_restored_on_failure(self):
        before = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        with self.assertRaisesRegex(ValueError, "failure"):
            with full_precision_reductions():
                self.assertFalse(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
                raise ValueError("failure")
        self.assertEqual(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction, before)
