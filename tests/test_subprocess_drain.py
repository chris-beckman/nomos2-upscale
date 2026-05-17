from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path


def test_stderr_drain_while_consuming_stdout(tmp_path: Path) -> None:
    """Ensure a stderr reader thread prevents pipe deadlock when stderr is chatty."""
    script = tmp_path / "child.py"
    script.write_text(
        """
import os, sys, time
for i in range(8000):
    print(f"ERR {i}", file=sys.stderr)
sys.stdout.buffer.write(b"x" * 65536)
sys.stdout.buffer.flush()
sys.stdout.buffer.write(b"y" * 32768)
sys.stdout.buffer.flush()
""".strip()
    )
    proc = subprocess.Popen(
        [sys.executable, "-u", str(script)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    err_lines: list[str] = []

    def drain() -> None:
        assert proc.stderr is not None
        while True:
            line = proc.stderr.readline()
            if not line:
                break
            err_lines.append(line.decode("utf-8", errors="replace"))

    t = threading.Thread(target=drain, daemon=True)
    t.start()
    assert proc.stdout is not None
    data = proc.stdout.read()
    proc.wait(timeout=60)
    t.join(timeout=10)
    assert proc.returncode == 0
    assert len(data) == 65536 + 32768
    assert len(err_lines) >= 1000
