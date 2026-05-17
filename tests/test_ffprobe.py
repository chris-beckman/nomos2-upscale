from __future__ import annotations

import shutil

import pytest

from nomos2_upscaler.ffprobe import probe_video


@pytest.mark.skipif(not shutil.which("ffprobe"), reason="ffprobe not installed")
def test_probe_tiny_video(tiny_mp4):
    p = probe_video(tiny_mp4, "ffprobe")
    assert p.width == 64
    assert p.height == 48
    assert p.fps_num > 0 and p.fps_den > 0
