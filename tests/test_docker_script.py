from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "docker-upscale.sh"


@pytest.mark.skipif(not SCRIPT.is_file(), reason="docker-upscale.sh missing")
def test_docker_upscale_invokes_docker_with_mounts(tmp_path: Path) -> None:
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

    subprocess.run(
        [str(SCRIPT), str(inp), "--resolution", "1080", "--dry-run"],
        check=True,
        env=env,
        cwd=str(REPO_ROOT),
    )
    text = log.read_text(encoding="utf-8")
    assert "nomos2-upscaler:rocm" in text or any("nomos2-upscaler:rocm" == line for line in text.splitlines())
    assert "/work/in/" in text
    assert "--device=/dev/kfd" in text
