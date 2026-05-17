"""Thin subprocess wrapper for ffmpeg/ffprobe with stderr draining."""

from __future__ import annotations

import re
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

from nomos2_upscaler.config import MIN_FFMPEG_MAJOR


def check_ffmpeg_version(ffmpeg_bin: str = "ffmpeg") -> None:
    proc = subprocess.run(
        [ffmpeg_bin, "-version"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"{ffmpeg_bin} not found or failed: {proc.stderr}")
    m = re.search(r"ffmpeg version (\d+)\.", proc.stdout)
    if not m or int(m.group(1)) < MIN_FFMPEG_MAJOR:
        raise RuntimeError(
            f"Need ffmpeg >= {MIN_FFMPEG_MAJOR}. Got:\n{proc.stdout[:500]}"
        )


def probe_libx265_available(ffmpeg_bin: str = "ffmpeg") -> bool:
    proc = subprocess.run(
        [ffmpeg_bin, "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return False
    return "libx265" in proc.stdout


def probe_zscale_available(ffmpeg_bin: str = "ffmpeg") -> bool:
    """True if libavfilter zscale is available (709 limited→full decode path)."""
    proc = subprocess.run(
        [ffmpeg_bin, "-hide_banner", "-filters"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return False
    return bool(re.search(r"\s+zscale\s+", proc.stdout or ""))


def drain_stderr(stream: IO[str] | None, lines_out: list[str]) -> None:
    if stream is None:
        return
    try:
        for line in iter(stream.readline, ""):
            if not line:
                break
            lines_out.append(line.rstrip("\n"))
    finally:
        stream.close()


@dataclass
class RunningProcess:
    proc: subprocess.Popen[str]
    stderr_lines: list[str] = field(default_factory=list)
    _stderr_thread: threading.Thread | None = None

    def start_stderr_drain(self) -> None:
        if self.proc.stderr is None:
            return
        self._stderr_thread = threading.Thread(
            target=drain_stderr,
            args=(self.proc.stderr, self.stderr_lines),
            daemon=True,
        )
        self._stderr_thread.start()

    def join_stderr(self) -> None:
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=300)


def tail_stderr(lines: list[str], n: int = 40) -> str:
    return "\n".join(lines[-n:])


def run_sync(
    argv: list[str],
    *,
    cwd: Path | None = None,
    log_path: Path | None = None,
) -> None:
    """Run ffmpeg/ffprobe to completion; raise with tail + full log on failure."""
    lines: list[str] = []

    def _tee(line: str) -> None:
        lines.append(line)

    proc = subprocess.Popen(
        argv,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stderr is not None
    err_t: list[str] = []
    t = threading.Thread(target=drain_stderr, args=(proc.stderr, err_t))
    t.start()
    out, _ = proc.communicate()
    t.join()
    full = "\n".join(err_t)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(full, encoding="utf-8")
    if proc.returncode != 0:
        msg = tail_stderr(err_t)
        raise RuntimeError(
            f"Command failed ({proc.returncode}): {' '.join(argv)}\n"
            f"--- stderr (last 40 lines) ---\n{msg}\n"
            f"Full stderr written to: {log_path}"
        )


def write_log(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
