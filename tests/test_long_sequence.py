import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from digitalhuman_h3.distributed import ParallelContext, RowParallelLinear
from digitalhuman_h3.model import layers
from digitalhuman_h3.model.architecture import MiniMaxH3Architecture
from digitalhuman_h3.model.dit import MiniMaxH3DiT
from h3vsr.weights import _InferenceLoRA


ARCH = MiniMaxH3Architecture(num_layers=0, token_refiner_num_layers=0, hidden_size=8,
    ffn_hidden_size=16, num_attention_heads=1, time_embed_dim=8, time_embed_hidden_size=8,
    adaln_out_features=144, final_adaln_out_features=16)


def init(module):
    with torch.no_grad():
        for p in module.parameters():
            p.uniform_(-.2, .2)
    return module.eval()


class LongSequenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.ctx = ParallelContext()

    @torch.inference_mode()
    def test_lora_chunks_and_in_place_output(self):
        base = init(layers.MiniMaxH3MLP(ARCH, context=self.ctx)).fc1
        lora = _InferenceLoRA(base, torch.randn(4, 8), torch.randn(32, 4))
        for n in (0, 16384, 16385):
            x = torch.randn(2, n, 8, dtype=torch.bfloat16)
            ref = base(x) + F.linear(F.linear(x, lora.lora_a), lora.lora_b)
            saved = []
            handle = base.register_forward_hook(lambda m, args, out: saved.append(out))
            with patch("h3vsr.weights.F.linear", wraps=F.linear) as calls:
                y = lora(x)
            handle.remove()
            self.assertIs(y, saved[0])
            self.assertTrue(torch.equal(y, ref))
            for args, _ in calls.call_args_list:
                if args[1] is lora.lora_b:
                    self.assertLessEqual(args[0].shape[0], 16384)

    def test_row_tp_reduces_whole_delta_once(self):
        base = init(RowParallelLinear(8, 4, bias=False, input_is_parallel=True,
                                     dtype=torch.float32, context=self.ctx))
        lora = _InferenceLoRA(base, torch.randn(2, 8), torch.randn(4, 2))
        x = torch.randn(16385, 8)
        expected = base(x) + 2 * F.linear(F.linear(x, lora.lora_a), lora.lora_b)
        with patch.object(base, "tp_size", 2), patch("h3vsr.weights.tp_all_reduce",
                side_effect=lambda v, **kw: 2*v) as reduce:
            torch.testing.assert_close(lora(x), expected)
            reduce.assert_called_once()

    def test_modulation_bit_exact_with_mixed_precision(self):
        with torch.device("meta"):
            value = torch.empty(156800, 5376)
            slices = list(layers._modulation_slices(value))
            self.assertEqual(sum(len(value[s]) for s in slices), len(value))
            self.assertLess(max(value[s].numel() * 4 * 3 for s in slices), 1 << 30)
        for n in (32768, 32769, 65537):
            x, y = torch.randn(2, n, 8, dtype=torch.bfloat16)
            idx = torch.randint(0, 4, (n,))
            shift, scale, gate = torch.randn(3, 4, 8) * 100000
            for dtype in (torch.float32, torch.bfloat16):
                expected = (x * (1 + scale[idx]) + shift[idx]).to(dtype)
                gated = (x + gate[idx] * y).to(dtype)
                with torch.no_grad():
                    self.assertTrue(torch.equal(expected,
                        layers.modulate_scale_shift(x, shift, scale, idx, dtype=dtype)))
                    self.assertTrue(torch.equal(gated,
                        layers.modulate_gate(x, gate, y, idx, dtype=dtype)))

    def test_mlp_threshold_and_grad_path(self):
        mlp = init(layers.MiniMaxH3MLP(ARCH, context=self.ctx))
        for n in (32768, 32769):
            x = torch.randn(n, 8, dtype=torch.bfloat16, requires_grad=True)
            sizes = []
            hook = mlp.fc1.register_forward_pre_hook(lambda _, a: sizes.append(len(a[0])))
            ref = mlp(x)
            with torch.no_grad():
                y = mlp(x)
            hook.remove()
            self.assertTrue(ref.requires_grad)
            self.assertEqual(sizes, [n, 32768] + ([1] if n > 32768 else []))
            self.assertTrue(torch.equal(y, ref))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    @torch.inference_mode()
    def test_cuda_real_width_modulation_peak_and_exact_result(self):
        n = 32769
        x, other = torch.randn(2, n, 5376, dtype=torch.bfloat16, device="cuda")
        idx = torch.randint(0, 4, (n,), device="cuda")
        shift, scale, gate = torch.randn(3, 4, 5376, device="cuda", dtype=torch.float32)
        for op, args in ((layers.modulate_scale_shift, (x, shift, scale, idx)),
                         (layers.modulate_gate, (x, gate, other, idx))):
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            result = op(*args, dtype=x.dtype)
            scratch = torch.cuda.max_memory_allocated() - before - result.numel()*result.element_size()
            self.assertLess(scratch, 1 << 30)
            for start in range(0, n, 4096):
                part = slice(start, start + 4096)
                if op is layers.modulate_gate:
                    ref = x[part] + gate[idx[part]] * other[part]
                else:
                    ref = x[part] * (1.0 + scale[idx[part]]) + shift[idx[part]]
                self.assertTrue(torch.equal(result[part], ref.to(x.dtype)))
            del result, ref

    def test_rope_full_partial_permuted_and_mixed_cache(self):
        q, k = torch.randn(2, 32769, 2, 8, dtype=torch.bfloat16)
        pos = torch.randperm(len(q)).int()
        for width, dtype in ((6, torch.bfloat16), (8, torch.float32)):
            cache = torch.randn(len(q), width, dtype=dtype)
            ref = layers.apply_rope_qk(q, k, cache, pos)
            with torch.no_grad():
                actual = layers.apply_rope_qk(q, k, cache, pos)
            for a, b in zip(actual, ref):
                torch.testing.assert_close(a, b, atol=0, rtol=0)

    @torch.no_grad()
    def test_sdpa_single_live_segment_reuses_storage_and_multiple_segments(self):
        q, k, v = torch.randn(3, 7, 2, 8)
        def attend(bounds):
            return layers._packed_sdpa(q, k, v, cu_seqlens=torch.tensor(bounds),
                cu_seqlens_host=bounds, max_seqlen=max(b-a for a,b in zip(bounds,bounds[1:])),
                scale=.25)
        with patch.object(F, "scaled_dot_product_attention", return_value=v.transpose(0,1)[None]):
            self.assertEqual(attend((0,0,7)).data_ptr(), v.data_ptr())
        ref = torch.cat([F.scaled_dot_product_attention(*[t[s:e].transpose(0,1) for t in (q,k,v)],
                         scale=.25).transpose(0,1) for s,e in ((0,2),(2,7))])
        torch.testing.assert_close(attend((0,2,7)), ref)
        with self.assertRaises(ValueError):
            attend((0,8))

    @torch.inference_mode()
    def test_padded_attention_reuses_query_after_last_read(self):
        q, k, v = torch.randn(3, 104, 2, 8)
        args = dict(cu_seqlens=torch.tensor([0, 64, 104]), cu_seqlens_host=(0, 64, 104),
                    max_seqlen=64, scale=.5)
        expected = layers._packed_sdpa(q, k, v, **args)
        dest = q.clone()
        with patch.object(torch, "cat", side_effect=AssertionError("extra packed output")):
            actual = layers._packed_sdpa(dest, k, v, reuse_query=True, **args)
        self.assertEqual(actual.data_ptr(), dest.data_ptr())
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_chunked_qkv_keeps_full_attention(self):
        attn = init(layers.MiniMaxH3Attention(ARCH, context=self.ctx))
        n = 32769
        x = torch.randn(n, 8, dtype=torch.bfloat16)
        kwargs = dict(rope_cache=(torch.randn(n, 96, dtype=x.dtype), torch.randperm(n)),
                      cu_seqlens=torch.tensor([0,n]), cu_seqlens_host=(0,n),
                      max_seqlen=n, ulysses_active=False)
        def fake(q,k,v,**kw):
            self.assertTrue(v.is_contiguous())
            self.assertEqual(len(q), n)
            return q+k+v
        with patch.object(layers, "_packed_sdpa", side_effect=fake) as sdpa:
            ref = attn(x, **kwargs)
            sizes = []
            attn.qkv_proj.register_forward_pre_hook(lambda _, a: sizes.append(len(a[0])))
            with torch.no_grad():
                y = attn(x, **kwargs)
            self.assertEqual(sdpa.call_count, 2)
            self.assertLessEqual(max(sizes), 32768)
            self.assertTrue(torch.equal(y, ref))

    def test_embed_and_final_layer_long_projection_boundaries(self):
        model = init(MiniMaxH3DiT(ARCH))
        n = 32772
        kwargs = dict(x=torch.randn(1,n,96), audio_x=torch.randn(1,n,32),
            text_embeddings_selected=torch.randn(1,8), unique_timesteps=torch.ones(1),
            img_pos=torch.arange(1,n-1), text_pos=torch.tensor([0]), audio_pos=torch.tensor([n-1]),
            refiner_cu_seqlens=torch.tensor([0,1]), row_start=0, row_stop=n, device=torch.device("cpu"),
            refined_prompt_embeds_length=1, local_embedding_layout=None)
        final = model.final_layer
        args = dict(adaln_input=torch.randn(1, 8, dtype=torch.bfloat16),
                    inverse_indices=torch.zeros(n, dtype=torch.long))
        x = model._embed(**kwargs)[0]
        ref = final(x, **args)
        sizes = []
        for head in (model.video_patch_proj, final.video_out, final.audio_out):
            head.register_forward_pre_hook(lambda _, a: sizes.append(len(a[0])))
        with torch.no_grad():
            y = model._embed(**kwargs)[0]
            torch.testing.assert_close(y, x, rtol=0, atol=0)
            both = final(y, **args)
            for i, single in enumerate((final.forward_video_only, final.forward_audio_only)):
                torch.testing.assert_close(both[i], ref[i])
                torch.testing.assert_close(single(y, **args), ref[i])
        self.assertLessEqual(max(sizes), 32768)
