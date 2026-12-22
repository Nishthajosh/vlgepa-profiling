"""Real-video loader tests.

Loader tests use a tiny video GENERATED inside the test (temporary file, deleted afterwards) so they need
no download. The demo clip examples/sample.webm (Wikimedia Commons, CC BY-SA 3.0) is used only if present.
"""
import os

import av  # source: PyPI "av" (PyAV), version 18.1.1
import numpy as np  # source: PyPI "numpy", see requirements.txt
import pytest  # source: PyPI "pytest", version 9.2.0
import torch  # source: https://download.pytorch.org/whl/cpu "torch", version 2.16.0+cpu

from data.video import MEAN, STD, load_video, sample_indices, sliding_clips

SAMPLE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "examples", "sample.webm")


@pytest.fixture(scope="module")
def tiny_video(tmp_path_factory):
    """20 frames, 320x240, a white square moving left->right on a grey background."""
    path = str(tmp_path_factory.mktemp("vid") / "tiny.mp4")
    with av.open(path, "w") as c:
        s = c.add_stream("mpeg4", rate=10)
        s.width, s.height, s.pix_fmt = 320, 240, "yuv420p"
        for i in range(20):
            img = np.full((240, 320, 3), 128, np.uint8)
            img[100:140, 70 + i * 8: 100 + i * 8] = 255   # stays inside the centre crop (x ~54..264 of 320)
            for p in s.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
    return path


def test_sample_indices():
    assert sample_indices(20, 8) == [0, 2, 5, 8, 10, 13, 16, 19]   # evenly spaced, first & last included
    assert sample_indices(3, 8) == [0, 0, 0, 0, 1, 1, 1, 2]         # short clip: repeat, never invent


def test_load_shape_and_normalisation(tiny_video):
    video, info = load_video(tiny_video, num_frames=8)
    assert video.shape == (1, 8, 3, 256, 256) and video.dtype == torch.float32
    assert info.num_frames == 20 and (info.width, info.height) == (320, 240)
    # grey 128 background -> (128/255 - mean)/std per channel (codec may shift values slightly)
    expected = torch.tensor([(128 / 255 - m) / s for m, s in zip(MEAN, STD)])
    corner = video[0, 0, :, 0, 0]
    assert torch.allclose(corner, expected, atol=0.1)


def test_frames_follow_motion(tiny_video):
    """Later frames show the square further right -> frames are really sampled across time."""
    video, _ = load_video(tiny_video, num_frames=8)
    bright = video[0, :, 0].mean(dim=1)                 # [T, W] column brightness (red channel)
    cols = bright.argmax(dim=1)
    assert cols[-1] > cols[0]


def test_odd_frames_rejected(tiny_video):
    with pytest.raises(ValueError):
        load_video(tiny_video, num_frames=7)


def test_sliding_clips(tiny_video):
    clips = sliding_clips(tiny_video, num_frames=8, stride=4)
    assert len(clips) == 4 and all(c.shape == (1, 8, 3, 256, 256) for c in clips)


@pytest.mark.skipif(not os.path.exists(SAMPLE), reason="run examples/fetch_sample.sh first")
def test_demo_clip_loads():
    video, info = load_video(SAMPLE, num_frames=8)
    print(f"\ndemo clip: {info.num_frames} frames @ {info.fps:.2f} fps, {info.width}x{info.height}, "
          f"{info.duration_s:.1f} s -> {tuple(video.shape)}")
    assert video.shape == (1, 8, 3, 256, 256)
    assert torch.isfinite(video).all()
