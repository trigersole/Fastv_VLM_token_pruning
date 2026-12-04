"""A real synthetic MP4 tests decoding without external datasets or models."""
import tempfile
import unittest
from pathlib import Path
import av
import numpy as np
from benchmark_driving import load_video


class VideoIOChecks(unittest.TestCase):
    def test_real_clip_sampling_and_resize(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'clip.mp4'
            with av.open(str(path), 'w') as container:
                stream = container.add_stream('mpeg4', rate=6)
                stream.width, stream.height, stream.pix_fmt = 64, 48, 'yuv420p'
                for i in range(6):
                    pixels = np.full((48, 64, 3), i*30, dtype=np.uint8)
                    frame = av.VideoFrame.from_ndarray(pixels, format='rgb24')
                    for packet in stream.encode(frame):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
            frames, details = load_video(path, 4, 32)
            self.assertEqual(details['frame_indices'], [0, 2, 3, 5])
            self.assertEqual(details['total_video_frames'], 6)
            self.assertEqual(frames.shape, (4, 24, 32, 3))
            self.assertTrue(all(frames[i].mean() < frames[i+1].mean() for i in range(3)))


if __name__ == '__main__':
    unittest.main(verbosity=2)
