"""Rolling mean ETA for Rich progress (skips compile-heavy first frames)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from math import ceil
from typing import Deque

from rich.progress import ProgressColumn, Task
from rich.text import Text


def format_hms(seconds: float, *, compact: bool) -> str:
    seconds = max(0.0, seconds)
    total_sec = int(ceil(seconds))
    minutes, sec = divmod(total_sec, 60)
    hours, minutes = divmod(minutes, 60)
    if compact and not hours:
        return f"{minutes:02d}:{sec:02d}"
    return f"{hours:d}:{minutes:02d}:{sec:02d}"


def warmup_frames_needed(total: float | None, *, min_warmup: int = 5) -> int:
    if total is None or total <= 0:
        return min_warmup
    return min(min_warmup, max(1, int(total) - 1))


def progress_total(*, est_frames: int, completed: int) -> int:
    est = max(1, est_frames)
    count = max(0, completed)
    if count < int(est * 0.98):
        return est
    buf = max(48, est // 120)
    return max(est, count + buf)


@dataclass
class PaceTracker:
    maxlen: int = 24
    skip_first: int = 2
    min_warmup: int = 8
    wall_s: Deque[float] = field(init=False)

    def __post_init__(self) -> None:
        self.wall_s = deque(maxlen=self.maxlen)

    def record(self, wall_s: float) -> None:
        self.wall_s.append(wall_s)

    def samples_ready(self) -> int:
        n = len(self.wall_s)
        if n <= self.skip_first:
            return 0
        return n - self.skip_first

    def ready(self, completed: float) -> bool:
        need = warmup_frames_needed(None, min_warmup=self.min_warmup)
        return self.samples_ready() >= need and completed >= self.skip_first + need

    def average_s(self) -> float | None:
        xs = list(self.wall_s)
        if len(xs) <= self.skip_first:
            return None
        xs = xs[self.skip_first :]
        if len(xs) >= 4:
            trimmed = sorted(xs)[1:-1]
            if trimmed:
                xs = trimmed
        return sum(xs) / len(xs)


class RollingEtaColumn(ProgressColumn):
    def __init__(
        self,
        tracker: PaceTracker,
        *,
        compact: bool = False,
        table_column=None,
    ) -> None:
        super().__init__(table_column=table_column)
        self.tracker = tracker
        self.compact = compact

    def render(self, task: Task) -> Text:
        style = "progress.remaining"
        if task.finished:
            return Text(format_hms(0.0, compact=self.compact), style=style)
        if task.total is None:
            return Text("--:--" if self.compact else "-:--:--", style=style)

        completed = float(task.completed)
        if not self.tracker.ready(completed):
            return Text("warming up…", style=style)

        avg = self.tracker.average_s()
        if avg is None:
            return Text("warming up…", style=style)

        remaining_steps = max(0.0, float(task.total) - completed)
        eta_sec = remaining_steps * avg
        return Text(format_hms(eta_sec, compact=self.compact), style=style)


class FramePaceColumn(ProgressColumn):
    def __init__(self, tracker: PaceTracker, table_column=None) -> None:
        super().__init__(table_column=table_column)
        self.tracker = tracker

    def render(self, task: Task) -> Text:
        if task.finished or task.total is None:
            return Text("", style="dim")
        if not self.tracker.ready(float(task.completed)):
            return Text("", style="dim")
        avg = self.tracker.average_s()
        if avg is None:
            return Text("", style="dim")
        return Text(f" {avg:.2f}s/frame", style="dim")


def format_status_line(
    *,
    completed: int,
    est_frames: int,
    tracker: PaceTracker,
) -> str:
    est = max(1, est_frames)
    pct = 100.0 * completed / est
    if not tracker.ready(completed):
        need = tracker.skip_first + warmup_frames_needed(None, min_warmup=tracker.min_warmup)
        return f"Frame {completed:,}/{est:,} ({pct:.1f}%) — warming up (need ~{need} frames before ETA)"
    avg = tracker.average_s()
    if avg is None:
        return f"Frame {completed:,}/{est:,} ({pct:.1f}%) — warming up"
    total = progress_total(est_frames=est_frames, completed=completed)
    rem = max(0, total - completed)
    eta = format_hms(rem * avg, compact=False)
    proj_h = avg * est / 3600.0
    return (
        f"Frame {completed:,}/{est:,} ({pct:.1f}%) | "
        f"{avg:.2f} s/frame | ETA {eta} | ~{proj_h:.1f} h total"
    )
