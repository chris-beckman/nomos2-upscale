"""Rich progress columns: rolling mean ETA after warmup (avoids ROCm first-frame skew)."""

from __future__ import annotations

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


class RollingEtaColumn(ProgressColumn):
    """ETA from recent per-frame wall times; defers numeric ETA until warmup."""

    def __init__(
        self,
        frame_seconds: Deque[float],
        *,
        min_warmup: int = 5,
        compact: bool = False,
        table_column=None,
    ) -> None:
        super().__init__(table_column=table_column)
        self.frame_seconds = frame_seconds
        self.min_warmup = min_warmup
        self.compact = compact

    def render(self, task: Task) -> Text:
        style = "progress.remaining"
        if task.finished:
            return Text(format_hms(0.0, compact=self.compact), style=style)
        if task.total is None:
            return Text("--:--" if self.compact else "-:--:--", style=style)

        need = warmup_frames_needed(task.total, min_warmup=self.min_warmup)
        if len(self.frame_seconds) < need:
            return Text("calibrating…", style=style)

        avg = sum(self.frame_seconds) / len(self.frame_seconds)
        remaining_steps = max(0.0, float(task.total) - float(task.completed))
        eta_sec = remaining_steps * avg
        return Text(format_hms(eta_sec, compact=self.compact), style=style)


class FramePaceColumn(ProgressColumn):
    """Mean wall seconds per frame after warmup."""

    def __init__(
        self,
        frame_seconds: Deque[float],
        *,
        min_warmup: int = 5,
        table_column=None,
    ) -> None:
        super().__init__(table_column=table_column)
        self.frame_seconds = frame_seconds
        self.min_warmup = min_warmup

    def render(self, task: Task) -> Text:
        if task.finished or task.total is None:
            return Text("", style="progress.description")
        need = warmup_frames_needed(task.total, min_warmup=self.min_warmup)
        if len(self.frame_seconds) < need:
            return Text("", style="progress.description")
        avg = sum(self.frame_seconds) / len(self.frame_seconds)
        return Text(f" {avg:.2f}s/frame", style="progress.description")
