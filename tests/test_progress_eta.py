"""Rolling ETA column helpers."""

from __future__ import annotations

from collections import deque

from nomos2_upscaler.progress_eta import RollingEtaColumn, format_hms, warmup_frames_needed


def test_warmup_frames_needed() -> None:
    assert warmup_frames_needed(60.0) == 5
    assert warmup_frames_needed(3.0) == 2
    assert warmup_frames_needed(1.0) == 1
    assert warmup_frames_needed(None) == 5


def test_format_hms() -> None:
    assert format_hms(0.0, compact=False) == "0:00:00"
    assert format_hms(61.0, compact=False) == "0:01:01"
    assert format_hms(3661.0, compact=False) == "1:01:01"


def test_rolling_eta_warmup_text() -> None:
    dq: deque[float] = deque(maxlen=24)
    col = RollingEtaColumn(dq, min_warmup=5)
    from rich.progress import Task

    task = Task(0, "t", total=60, completed=1, _get_time=lambda: 0.0)
    out = col.render(task)
    assert "calibrating" in str(out)
