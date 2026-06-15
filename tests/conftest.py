from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def ffmpeg_bin() -> str | None:
    return shutil.which("ffmpeg")


@pytest.fixture(scope="session")
def ffprobe_bin() -> str | None:
    return shutil.which("ffprobe")


@pytest.fixture(scope="session")
def ffmpeg_ge_5(ffmpeg_bin: str | None) -> None:
    if ffmpeg_bin is None:
        pytest.skip("ffmpeg not on PATH")
    proc = subprocess.run([ffmpeg_bin, "-version"], capture_output=True, text=True, check=False)
    m = re.search(r"ffmpeg version (\d+)\.", proc.stdout or "")
    if not m or int(m.group(1)) < 5:
        pytest.skip("ffmpeg 5+ required for nomos2-upscale CLI tests")


def cli_output(result: object) -> str:
    stdout = getattr(result, "stdout", None) or ""
    stderr = getattr(result, "stderr", None) or ""
    return stdout + stderr


def make_fake_hf_hub_download(tmp_path: Path):
    def _fake_hf(repo_id: str, filename: str, **kwargs: object) -> str:
        del repo_id, kwargs
        dest = tmp_path / Path(filename).name.replace("/", "_")
        dest.write_bytes(b"")
        return str(dest)

    return _fake_hf


@pytest.fixture
def tiny_mp4(tmp_path: Path, ffmpeg_bin: str | None) -> Path:
    if ffmpeg_bin is None:
        pytest.skip("ffmpeg not on PATH")
    out = tmp_path / "clip.mp4"
    subprocess.run(
        [
            ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x48:rate=25",
            "-t",
            "0.2",
            "-pix_fmt",
            "yuv420p",
            str(out),
        ],
        check=True,
    )
    return out
