"""Load a real video file into the tensor layout the X-encoder (V-JEPA 2) expects.

    file (.mp4 / .webm / .ogv ...) -> [1, T, 3, 256, 256] float tensor

Steps (identical to V-JEPA 2's own `video_preprocessor_config.json`, read from the pinned checkpoint
facebook/vjepa2-vitl-fpc64-256 @ b3c1679b):
  1. decode all frames with PyAV (FFmpeg bindings), convert to RGB
  2. pick T frames evenly spaced over the whole clip (`np.linspace`); if the clip has fewer than T
     frames, frames are repeated (indices round down) - never invented
  3. resize so the SHORTEST edge is 292 px, bilinear (config: size.shortest_edge=292, resample=2)
  4. centre-crop 256 x 256 (config: crop_size)
  5. rescale to [0, 1] (rescale_factor = 1/255) and normalise with ImageNet mean/std
     (config: image_mean [0.485, 0.456, 0.406], image_std [0.229, 0.224, 0.225])

`sliding_clips` cuts a long video into consecutive clips (for streaming / Q4 experiments later).
"""
from dataclasses import dataclass

import av  # source: PyPI "av" (PyAV, FFmpeg bindings), version 18.1.1
import numpy as np  # source: PyPI "numpy" (dependency of torch), see requirements.txt
import torch  # source: https://download.pytorch.org/whl/cpu "torch", version 2.16.0+cpu (cluster: 2.14.1+cu126)
import torch.nn.functional as F  # source: same as torch

# --- V-JEPA 2 preprocessing constants (from video_preprocessor_config.json of the pinned checkpoint) ---
SHORTEST_EDGE = 292
CROP = 256
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


@dataclass
class VideoInfo:
    path: str
    num_frames: int      # frames decoded from the file
    fps: float
    duration_s: float
    height: int
    width: int
    sampled_indices: list[int]


def decode_frames(path: str) -> tuple[np.ndarray, float]:
    """All frames as uint8 RGB array [N, H, W, 3] and the stream's average fps."""
    with av.open(path) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate) if stream.average_rate else 0.0
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(stream)]
    if not frames:
        raise ValueError(f"no video frames decoded from {path}")
    return np.stack(frames), fps


def sample_indices(n_available: int, n_wanted: int) -> list[int]:
    """n_wanted indices evenly spaced over [0, n_available-1] (repeats if the clip is too short)."""
    return np.linspace(0, n_available - 1, n_wanted).astype(int).tolist()


def preprocess(frames_uint8: np.ndarray) -> torch.Tensor:
    """[T, H, W, 3] uint8 -> [T, 3, 256, 256] float32 normalised (V-JEPA 2 recipe)."""
    x = torch.from_numpy(frames_uint8).permute(0, 3, 1, 2).float()          # [T, 3, H, W], 0..255
    h, w = x.shape[-2:]
    scale = SHORTEST_EDGE / min(h, w)
    new_h, new_w = max(CROP, round(h * scale)), max(CROP, round(w * scale))
    x = F.interpolate(x, size=(new_h, new_w), mode="bilinear", align_corners=False, antialias=True)
    top, left = (new_h - CROP) // 2, (new_w - CROP) // 2
    x = x[..., top:top + CROP, left:left + CROP]
    x = x / 255.0
    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    return (x - mean) / std


def load_video(path: str, num_frames: int = 8) -> tuple[torch.Tensor, VideoInfo]:
    """Video file -> ([1, num_frames, 3, 256, 256], info). Frames sampled evenly over the whole clip."""
    if num_frames % 2:
        raise ValueError("num_frames must be even (V-JEPA 2 tubelets span 2 frames)")
    frames, fps = decode_frames(path)
    idx = sample_indices(len(frames), num_frames)
    video = preprocess(frames[idx]).unsqueeze(0)
    n, h, w = frames.shape[0], frames.shape[1], frames.shape[2]
    info = VideoInfo(path=path, num_frames=n, fps=fps, duration_s=n / fps if fps else 0.0,
                     height=h, width=w, sampled_indices=idx)
    return video, info


def sliding_clips(path: str, num_frames: int = 8, stride: int | None = None) -> list[torch.Tensor]:
    """Consecutive clips of `num_frames` real frames each (stride defaults to num_frames, no overlap)."""
    frames, _ = decode_frames(path)
    stride = stride or num_frames
    return [preprocess(frames[s:s + num_frames]).unsqueeze(0)
            for s in range(0, len(frames) - num_frames + 1, stride)]
