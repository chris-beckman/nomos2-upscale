from __future__ import annotations

from nomos2_upscaler.progress_eta import (
    PaceTracker,
    RollingEtaColumn,
    format_hms,
    format_status_line,
    progress_total,
    warmup_frames_needed,
)
from rich.progress import Task


def test_warmup_frames_needed() -> None:
    assert warmup_frames_needed(60.0) == 5
    assert warmup_frames_needed(3.0) == 2
    assert warmup_frames_needed(1.0) == 1
    assert warmup_frames_needed(None) == 5


def test_format_hms() -> None:
    assert format_hms(0.0, compact=False) == "0:00:00"
    assert format_hms(61.0, compact=False) == "0:01:01"
    assert format_hms(3661.0, compact=False) == "1:01:01"
    assert format_hms(90.0, compact=True) == "01:30"


def test_progress_total_extends_near_end() -> None:
    est = 10_000
    assert progress_total(est_frames=est, completed=100) == est
    assert progress_total(est_frames=est, completed=9_950) > est


def test_pace_tracker_average_skips_head() -> None:
    pt = PaceTracker(skip_first=2, min_warmup=3)
    for v in (10.0, 20.0, 1.0, 1.0, 1.0, 1.0):
        pt.record(v)
    assert pt.average_s() == 1.0


def test_rolling_eta_warmup_text() -> None:
    pt = PaceTracker(skip_first=0, min_warmup=5)
    col = RollingEtaColumn(pt)
    task = Task(0, "t", total=60, completed=1, _get_time=lambda: 0.0)
    out = col.render(task)
    assert "warming" in str(out)


def test_format_status_line_warming() -> None:
    pt = PaceTracker(skip_first=2, min_warmup=8)
    line = format_status_line(completed=1, est_frames=1000, tracker=pt)
    assert "warming" in line.lower()
