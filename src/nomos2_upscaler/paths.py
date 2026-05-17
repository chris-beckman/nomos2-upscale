"""Default output path next to input."""

from __future__ import annotations

from pathlib import Path

_RESOLUTION_TAGS = {"1080": "1080p", "1440": "1440p", "4k": "4k"}


def resolution_tag(resolution: str) -> str:
    return _RESOLUTION_TAGS[resolution]


def default_output_path(input_path: Path, resolution: str) -> Path:
    stem = input_path.stem
    tag = resolution_tag(resolution)
    base = input_path.with_name(f"{stem}.nomos2.{tag}.mp4")
    if not base.exists():
        return base
    n = 2
    while True:
        candidate = input_path.with_name(f"{stem}.nomos2.{tag} ({n}).mp4")
        if not candidate.exists():
            return candidate
        n += 1
