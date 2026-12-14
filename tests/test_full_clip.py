"""CPU contract tests; real model smoke tests require the published weights and CUDA."""
import unittest
import torch

from h3vsr.engine import denoise_latents, sigma_schedule
from digitalhuman_h3.distributed import ParallelContext
from digitalhuman_h3.model.packed_sequence import minimax_h3_packed_sequence_ref2va
from digitalhuman_h3.model.packed_tokens import (
    minimax_h3_patchify_video_latent, minimax_h3_unpatchify_video_tokens,
)


class RecordingTransformer:
    def __init__(self):
        self.calls = []

    def refine_prompt_embeds(self, embeddings, *args, **kwargs):
        return embeddings

    def build_rope_cache(self, positions, **kwargs):
        return None

    def __call__(self, **kwargs):
        self.calls.append({k: v.clone() if isinstance(v, torch.Tensor) else v
                           for k, v in kwargs.items()})
        target = kwargs['img_pos_for_infer_output_info']['position_ids']
        return torch.ones((len(target), 96)), torch.empty((0, 32))


class FullClipTests(unittest.TestCase):
    def test_full_clip_steps_prefix_and_read_only_conditions(self):
        for frames in (5, 22, 73, 124, 209):
            for steps in (1, 2):
                for has_prefix in (False, True):
                    with self.subTest(frames=frames, steps=steps, prefix=has_prefix):
                        t = 2 + 5 * ((frames - 5) // 17)
                        h, w, rows = 4, 6, 6
                        ticks = round(frames * 40 / 24)
                        refs = torch.full((4, 96), 7.)
                        audio = torch.full((2 * ticks, 32), 11.)
                        hd = torch.full((2 * rows, 96), 13.) if has_prefix else None
                        shared = dict(text_hidden=torch.zeros(3, 8), text_tags=torch.ones(3, dtype=torch.long),
                                      ref_blocks=[dict(kind='image', latent_h=4, latent_w=4)],
                                      condition_rows=refs, audio_rows=audio, hd_anchor_rows=hd)
                        geom = dict(video_latent_t=t, video_latent_h=h, video_latent_w=w,
                                    audio_latent_t=ticks)
                        clean = torch.zeros(1, 24, t, h, w)
                        model, progress = RecordingTransformer(), []
                        result = denoise_latents(model, clean, shared, geom, torch.device('cpu'),
                                                ParallelContext(), sigma=.5, steps=steps, seed=9,
                                                on_progress=lambda *x: progress.append(x))
                        self.assertEqual(len(model.calls), steps)
                        self.assertEqual(progress, [(i, steps) for i in range(1, steps + 1)])
                        self.assertEqual(result.shape, clean.shape)
                        base = minimax_h3_packed_sequence_ref2va(text_len=3, latent_t=t, latent_h=h,
                                                               latent_w=w, audio_t=ticks,
                                                               ref_blocks=shared['ref_blocks'])
                        offset = 5 * 40 / 24 if has_prefix else 0
                        for call in model.calls:
                            self.assertTrue(call["skip_audio_output_head"])
                            pos = call['img_pos_info']['position_ids']
                            target = call['img_pos_for_infer_output_info']['position_ids']
                            apos = call['audio_pos_info']['position_ids']
                            self.assertEqual(len(target), t * rows)
                            torch.testing.assert_close(call['x'][0, pos[:4]], refs)
                            torch.testing.assert_close(call['audio_x'][0, apos], audio)
                            times = call['unique_timesteps'][call['inverse_indices']]
                            torch.testing.assert_close(times[apos], torch.ones(2 * ticks))
                            expected_time = base['img_position_ids'][base['img_pos'][-t * rows:], 0].float() + offset
                            torch.testing.assert_close(call['img_position_ids'][0, target, 0], expected_time)
                            if has_prefix:
                                torch.testing.assert_close(call['x'][0, pos[4:4 + 2 * rows]], hd)
                                torch.testing.assert_close(times[pos[4:4 + 2 * rows]], torch.ones(2 * rows))
                        packed = minimax_h3_patchify_video_latent(clean, patch_size=(1, 2, 2))
                        noise = torch.randn(packed.shape, generator=torch.Generator().manual_seed(9))
                        expected = minimax_h3_unpatchify_video_tokens(.5 * noise + .5,
                            latent_shape=(t, h // 2, w // 2, 24), patch_size=(1, 2, 2))
                        torch.testing.assert_close(result, expected)

    def test_schedule(self):
        self.assertEqual(sigma_schedule(.5, 1), [.5, 0.])
        self.assertAlmostEqual(sigma_schedule(.5, 2)[1], 12 / 37)


if __name__ == '__main__':
    unittest.main()
