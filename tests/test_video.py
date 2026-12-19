import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from fastflow_wam.data.video import cached_frames, decode_video, find_ffmpeg

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None and not Path("/opt/homebrew/bin/ffmpeg").exists(),
    reason="ffmpeg binary not installed",
)


@needs_ffmpeg
def test_decode_video_count_shape_and_determinism(tmp_path):
    mp4 = tmp_path / "t.mp4"
    subprocess.run([find_ffmpeg(), "-v", "error", "-f", "lavfi", "-i", "testsrc=size=48x32:rate=10",
                    "-frames:v", "7", "-c:v", "mpeg4", "-y", str(mp4)], check=True)
    a = decode_video(mp4, 16)
    assert a.shape == (7, 16, 16, 3) and a.dtype == np.uint8
    assert np.array_equal(a, decode_video(mp4, 16))


@needs_ffmpeg
def test_cached_frames_writes_then_reuses_cache(tmp_path):
    mp4 = tmp_path / "t.mp4"
    subprocess.run([find_ffmpeg(), "-v", "error", "-f", "lavfi", "-i", "testsrc=size=48x32:rate=10",
                    "-frames:v", "3", "-c:v", "mpeg4", "-y", str(mp4)], check=True)
    cache_dir = tmp_path / "cache"
    a = cached_frames(mp4, 8, cache_dir, "name")
    assert (cache_dir / "name_8.npy").exists()
    mp4.unlink()  # second call must come from the cache, not the (now missing) video
    b = cached_frames(mp4, 8, cache_dir, "name")
    assert np.array_equal(a, b)
