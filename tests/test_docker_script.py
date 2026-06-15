from __future__ import annotations

import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "docker-run.sh"
COMMON = REPO_ROOT / "scripts" / "lib" / "common.sh"


def test_nomos2_abspath_resolves_relative(tmp_path: Path) -> None:
    assert COMMON.is_file()
    sub = tmp_path / "sub"
    sub.mkdir()
    rel = sub / "clip.mp4"
    rel.write_bytes(b"x")
    proc = subprocess.run(
        ["bash", "-c", f'source "{COMMON}"; nomos2_abspath "$1"', "_", str(rel)],
        capture_output=True,
        text=True,
        check=True,
        cwd=str(tmp_path),
    )
    assert proc.stdout.strip() == str(rel.resolve())


@pytest.mark.skipif(sys.platform == "darwin", reason="docker-run.sh is Linux-only")
@pytest.mark.skipif(not SCRIPT.is_file(), reason="docker-run.sh missing")
def test_docker_run_invokes_docker_with_mounts(tmp_path: Path) -> None:
    fake = tmp_path / "docker"
    log = tmp_path / "docker.log"
    fake.write_text(
        f"""#!/bin/sh
printf '%s\\n' "$0" >> "{log}"
for a in "$@"; do printf '%s\\n' "$a" >> "{log}"; done
exit 0
"""
    )
    fake.chmod(stat.S_IRWXU)
    inp = tmp_path / "in.mp4"
    inp.write_bytes(b"fake")
    env = os.environ.copy()
    env["PATH"] = f"{tmp_path}:{env.get('PATH', '')}"
    env["NOMOS2_GPU"] = "amd"

    subprocess.run(
        [str(SCRIPT), str(inp), "--resolution", "1080", "--dry-run"],
        check=True,
        env=env,
        cwd=str(REPO_ROOT),
    )
    text = log.read_text(encoding="utf-8")
    assert "nomos2-upscaler:rocm" in text
    assert "/work/in/" in text
    assert "--device=/dev/kfd" in text


@pytest.mark.skipif(sys.platform == "darwin", reason="docker-run.sh is Linux-only")
@pytest.mark.skipif(not SCRIPT.is_file(), reason="docker-run.sh missing")
def test_docker_run_auto_prefers_cuda_on_wsl(tmp_path: Path) -> None:
    fake = tmp_path / "docker"
    log = tmp_path / "docker.log"
    fake.write_text(
        f"""#!/bin/sh
for a in "$@"; do printf '%s\\n' "$a" >> "{log}"; done
exit 0
"""
    )
    fake.chmod(stat.S_IRWXU)
    inp = tmp_path / "in.mp4"
    inp.write_bytes(b"fake")
    env = os.environ.copy()
    env["PATH"] = f"{tmp_path}:{env.get('PATH', '')}"
    env["NOMOS2_GPU"] = "auto"
    env["WSL_DISTRO_NAME"] = "Ubuntu"

    subprocess.run(
        [str(SCRIPT), str(inp), "--resolution", "1080", "--dry-run"],
        check=True,
        env=env,
        cwd=str(REPO_ROOT),
    )
    text = log.read_text(encoding="utf-8")
    assert "nomos2-upscaler:cuda" in text
    assert "--gpus" in text
    assert "--device=/dev/kfd" not in text


@pytest.mark.skipif(sys.platform == "darwin", reason="docker-run.sh is Linux-only")
@pytest.mark.skipif(not SCRIPT.is_file(), reason="docker-run.sh missing")
def test_docker_run_nvidia_mode(tmp_path: Path) -> None:
    fake = tmp_path / "docker"
    log = tmp_path / "docker.log"
    fake.write_text(
        f"""#!/bin/sh
for a in "$@"; do printf '%s\\n' "$a" >> "{log}"; done
exit 0
"""
    )
    fake.chmod(stat.S_IRWXU)
    inp = tmp_path / "in.mp4"
    inp.write_bytes(b"fake")
    env = os.environ.copy()
    env["PATH"] = f"{tmp_path}:{env.get('PATH', '')}"
    env["NOMOS2_GPU"] = "nvidia"

    subprocess.run(
        [str(SCRIPT), str(inp), "--resolution", "1080"],
        check=True,
        env=env,
        cwd=str(REPO_ROOT),
    )
    text = log.read_text(encoding="utf-8")
    assert "--gpus" in text
    assert "all" in text
