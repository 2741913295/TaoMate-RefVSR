import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from digitalhuman_h3.model import output


class StreamingOutputTests(unittest.TestCase):
    def test_tile_order_and_raw_neighbor_blending(self):
        class Tiles:
            vae_ratio = 2

            def split_tiles(self, length, is_decoder):
                self.assert_decoder = is_decoder
                return ([0, 4, 6], [6, 6, 6], [2, 4]) if length == 12 else ([0, 4], [6, 6], [2])

            def decode(self, tile):
                return tile.repeat_interleave(2, -2).repeat_interleave(2, -1) + tile.mean()

            def blend(self, a, b, overlap, dim):
                out = b.clone()
                out.narrow(dim, 0, overlap).add_(a.narrow(dim, a.size(dim)-overlap, overlap))
                return out

        vae = Tiles()
        z = torch.arange(30.).view(1, 1, 1, 5, 6)
        # Bundled tiled_decode blends vertical first and reads unmodified neighbors.
        rows = [[vae.decode(z[..., i:i+3, j:j+3]) for j in (0, 2, 3)] for i in (0, 2)]
        result = []
        for i, row in enumerate(rows):
            pieces = []
            for j, tile in enumerate(row):
                if i:
                    tile = vae.blend(rows[i-1][j], tile, 2, -2)
                if j:
                    tile = vae.blend(row[j-1], tile, (2, 4)[j-1], -1)
                pieces.append(tile[..., :4 if i == 0 else 6, :(4, 2, 6)[j]])
            result.append(torch.cat(pieces, -1))
        self.assertTrue(torch.equal(output._decode_tiled_streaming(vae, z), torch.cat(result, -2)))

    def test_hook_scoped_to_decode_including_failure(self):
        vae = nn.Module()
        vae.model = nn.Module()
        vae.model._decode_temporal_streaming = original = object()
        vae.vae_ratio = 16
        vae.split_tiles = lambda *args: ([0], [], [])
        vae.processor = SimpleNamespace(revert_tensor=lambda x: x)
        def fail(x):
            self.assertIsNot(vae.model._decode_temporal_streaming, original)
            raise ValueError("bad tile")
        vae.decode_base = fail
        with patch.object(output, "configure_bundled_video_vae_tile_parallel"):
            d = output.H3LatentDecoder(video_vae=vae, load_audio=False,
                video_config=dict(latents_mean=[0.], latents_std=[1.]))
            d.enable_video_vae_cpu_temporal_output()
            for _ in range(2):
                with self.assertRaisesRegex(ValueError, "bad tile"):
                    d.decode_video(video_latents=torch.zeros(1, 1, 2, 4, 4), device=torch.device("cpu"))
                self.assertIs(vae.model._decode_temporal_streaming, original)

    def test_cpu_revert_short_tail_preserves_pixels_and_unmounts(self):
        vae = nn.Module()
        vae.model = nn.Module()
        vae.vae_ratio = 16
        vae.split_tiles = lambda *args: ([0], [], [])
        raw = torch.randn(1, 3, 33, 6, 8)
        vae.decode_base = lambda x: raw.clone()
        def convert(x):
            return (x * .229 + .485).clamp(0, 1)
        vae.processor = SimpleNamespace(revert_tensor=convert)
        with patch.object(output, "configure_bundled_video_vae_tile_parallel"):
            d = output.H3LatentDecoder(video_vae=vae, load_audio=False,
                video_config=dict(latents_mean=[0.], latents_std=[1.]))
            d.enable_video_vae_cpu_temporal_output()
            frames = d.decode_video(video_latents=torch.zeros(1, 1, 2, 4, 4), device=torch.device("cpu"))
            self.assertTrue(torch.equal(frames, convert(raw)))
            self.assertNotIn("_decode_temporal_streaming", vars(vae.model))

    def test_frame_bytes_and_ffmpeg(self):
        frames = torch.linspace(-.1, 1.1, 3*4*16*24).view(1, 3, 4, 16, 24)
        ref = (frames[0].permute(1, 2, 3, 0).numpy().clip(0, 1)*255.).round().astype("uint8")
        for data in (frames, torch.from_numpy(ref).permute(3, 0, 1, 2)[None]):
            self.assertEqual([bytes(x) for x in output._rgb24_frames(data)],
                             [x.tobytes() for x in ref])
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"clip.mp4"
            output.save_h3_video_mp4(path, frames=frames, fps=24, published_frames=2)
            count = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v",
                "-show_entries", "stream=nb_frames", "-of", "csv=p=0", str(path)])
            self.assertEqual(int(count), 2)
            with self.assertRaisesRegex(RuntimeError, "ffmpeg failed"):
                output.save_h3_video_mp4(path, frames=frames, fps=24, published_frames=4,
                                         video_filter="no_such_filter")
