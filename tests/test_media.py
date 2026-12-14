import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
from h3vsr.media import prepare_media


class MediaTests(unittest.TestCase):
    def test_failed_decode_releases_memmap_even_with_live_traceback(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'in.mp4'
            path.touch()
            probes = [{'streams': [dict(codec_type='video', width=8, height=8)]},
                      {'frames': [dict(best_effort_timestamp_time=0)]}]
            with patch('h3vsr.media._probe', side_effect=probes), patch(
                    'av.open', side_effect=ValueError('decode failed')):
                try:
                    prepare_media(path, work_dir=tmp)
                except ValueError as exc:
                    self.assertEqual(str(exc), 'decode failed')
                    (Path(tmp) / 'source_rgb.npy').unlink()
                else:
                    self.fail("decode should have failed")

    def test_duration_framerate_padding_and_audio(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for fps, duration, sound in ((24, .25, False), (24, 5, True), (30, 8, False)):
                with self.subTest(fps=fps, duration=duration, audio=sound):
                    source = root / f'{fps}-{duration}.mp4'
                    cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-f', 'lavfi', '-i',
                           f'testsrc2=size=160x96:rate={fps}:duration={duration}']
                    if sound:
                        cmd += ['-f', 'lavfi', '-i', f'sine=frequency=440:duration={duration}', '-c:a', 'aac']
                    subprocess.run(cmd + ['-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(source)], check=True)
                    media = prepare_media(source, work_dir=root / source.stem, scale=2)
                    count = round(duration * 24)
                    self.assertEqual(media.frame_count, count)
                    self.assertEqual(media.has_audio, sound)
                    self.assertEqual(media.output_wh, (320, 192))
                    self.assertEqual((media.geometry['frame_count'] - 5) % 17, 0)
                    self.assertGreaterEqual(media.geometry['frame_count'], count)
                    self.assertLess(media.geometry['frame_count'] - count, 17)
                    pixels = np.load(media.pixels_path, mmap_mode='r')
                    try:
                        self.assertEqual(len(pixels), media.geometry['frame_count'])
                        np.testing.assert_array_equal(pixels[-1], pixels[count - 1])
                    finally:
                        if hasattr(pixels, '_mmap') and pixels._mmap is not None:
                            pixels._mmap.close()
                        del pixels
                    self.assertEqual(media.pcm_path.stat().st_size,
                                     round(media.geometry['frame_count'] * 32000 / 24) * 4)


if __name__ == '__main__':
    unittest.main()
