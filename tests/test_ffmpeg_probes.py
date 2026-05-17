from __future__ import annotations

import re
import shutil
import subprocess

import pytest

from nomos2_upscaler.ffmpeg_exec import probe_zscale_available


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not on PATH")
def test_probe_zscale_agrees_with_filters_list() -> None:
    ff = shutil.which("ffmpeg")
    assert ff is not None
    proc = subprocess.run([ff, "-hide_banner", "-filters"], capture_output=True, text=True, check=False)
    assert proc.returncode == 0
    text = proc.stdout or ""
    expected = bool(re.search(r"\s+zscale\s+", text))
    assert probe_zscale_available(ff) == expected
