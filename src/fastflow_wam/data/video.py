"""Decode LeRobot mp4 frames with the ffmpeg binary (system tool; no Python video dependency)."""
import shutil
import subprocess
from pathlib import Path

import numpy as np


def find_ffmpeg() -> str:
    for cand in (shutil.which("ffmpeg"), "/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if cand and Path(cand).exists():
            return cand
    raise RuntimeError("ffmpeg not found on PATH (macOS: brew install ffmpeg)")


def decode_video(path, size: int) -> np.ndarray:
    """All frames of an mp4 as uint8 [N, size, size, 3], RGB. Area-downscaled; aspect ratio is not preserved."""
    cmd = [find_ffmpeg(), "-v", "error", "-i", str(path), "-an", "-vf", f"scale={size}:{size}:flags=area",
           "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    out = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(out, np.uint8).reshape(-1, size, size, 3).copy()


def cached_frames(video_path, size: int, cache_dir, name: str) -> np.ndarray:
    """decode_video, cached as {cache_dir}/{name}_{size}.npy (cache_dir lives under the gitignored data/)."""
    cache = Path(cache_dir, f"{name}_{size}.npy")
    if cache.exists():
        return np.load(cache)
    frames = decode_video(video_path, size)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, frames)
    return frames
