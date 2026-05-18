"""Structured run metrics: JSONL per-frame samples and end-of-run summary."""

from __future__ import annotations

import json
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RunContext:
    device: str
    device_name: str
    dtype: str
    preset: str
    restore: str
    lr_w: int
    lr_h: int
    out_w: int
    out_h: int
    est_frames: int
    tile_size_lr: int
    tile_pad_lr: int
    temporal: str
    temporal_blend: float
    video_codec: str
    encoder_preset: str
    vram_total_mb: float | None = None
    calibration_json: str | None = None


@dataclass
class FrameMetrics:
    frame: int
    wall_s: float
    restore_s: float = 0.0
    sr_s: float = 0.0
    temporal_s: float = 0.0
    host_io_s: float = 0.0
    encode_s: float = 0.0
    restore_path: str = "full"
    sr_path: str = "full"
    restore_tile_lr: int = 0
    sr_tile_lr: int = 0
    restore_tiles: int = 1
    sr_tiles: int = 1
    vram_allocated_mb: float | None = None
    vram_reserved_mb: float | None = None
    vram_peak_mb: float | None = None

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["type"] = "frame"
        return d


@dataclass
class RunSummary:
    frames_processed: int
    est_frames: int
    wall_mean_s: float
    wall_median_s: float
    wall_p95_s: float
    restore_mean_s: float
    sr_mean_s: float
    pct_frames_sr_tiled: float
    pct_frames_restore_tiled: float
    peak_vram_mb: float | None
    projected_hours: float
    warnings: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["type"] = "summary"
        return d


class MetricsLogger:
    """Append JSONL metrics; sample every N frames after warmup window."""

    def __init__(
        self,
        path: Path | None,
        *,
        every_n: int = 1,
        dense_first: int = 30,
    ) -> None:
        self.path = path
        self.every_n = max(1, every_n)
        self.dense_first = dense_first
        self._frames: list[FrameMetrics] = []
        self._peak_vram_mb = 0.0
        self._fh = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = path.open("a", encoding="utf-8")

    def write_context(self, ctx: RunContext) -> None:
        row = asdict(ctx)
        row["type"] = "context"
        self._append(row)

    def log_frame(self, fm: FrameMetrics) -> None:
        if fm.vram_peak_mb is not None:
            self._peak_vram_mb = max(self._peak_vram_mb, fm.vram_peak_mb)
        self._frames.append(fm)
        n = fm.frame
        if n <= self.dense_first or n % self.every_n == 0:
            self._append(fm.to_json())

    def close(self, ctx: RunContext) -> RunSummary:
        summary = build_summary(self._frames, est_frames=ctx.est_frames, peak_vram_mb=self._peak_vram_mb or None)
        self._append(summary.to_json())
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        return summary

    def _append(self, row: dict[str, Any]) -> None:
        if self._fh is None:
            return
        self._fh.write(json.dumps(row, separators=(",", ":")) + "\n")
        self._fh.flush()


def build_summary(
    frames: list[FrameMetrics],
    *,
    est_frames: int,
    peak_vram_mb: float | None,
) -> RunSummary:
    warnings: list[str] = []
    if not frames:
        return RunSummary(
            frames_processed=0,
            est_frames=est_frames,
            wall_mean_s=0.0,
            wall_median_s=0.0,
            wall_p95_s=0.0,
            restore_mean_s=0.0,
            sr_mean_s=0.0,
            pct_frames_sr_tiled=0.0,
            pct_frames_restore_tiled=0.0,
            peak_vram_mb=peak_vram_mb,
            projected_hours=0.0,
            warnings=["no frames recorded"],
        )

    walls = [f.wall_s for f in frames]
    restores = [f.restore_s for f in frames]
    srs = [f.sr_s for f in frames]
    n = len(frames)
    sr_tiled = sum(1 for f in frames if f.sr_path == "tiled")
    restore_tiled = sum(1 for f in frames if f.restore_path == "tiled")

    mean_w = statistics.mean(walls)
    sorted_w = sorted(walls)
    p95_i = min(len(sorted_w) - 1, int(0.95 * len(sorted_w)))
    projected_hours = mean_w * est_frames / 3600.0

    if sr_tiled / n > 0.5 and any(f.sr_path == "tiled" and f.sr_tiles >= 4 for f in frames):
        warnings.append("many frames used heavy SR tiling (≥4 tiles); check VRAM or --tile-size")
    if restore_tiled / n > 0.5 and any(
        f.restore_path == "tiled" and f.restore_tiles >= 4 for f in frames
    ):
        warnings.append("many frames used heavy restore tiling; consider --restore off")

    return RunSummary(
        frames_processed=n,
        est_frames=est_frames,
        wall_mean_s=mean_w,
        wall_median_s=statistics.median(walls),
        wall_p95_s=sorted_w[p95_i],
        restore_mean_s=statistics.mean(restores) if restores else 0.0,
        sr_mean_s=statistics.mean(srs) if srs else 0.0,
        pct_frames_sr_tiled=100.0 * sr_tiled / n,
        pct_frames_restore_tiled=100.0 * restore_tiled / n,
        peak_vram_mb=peak_vram_mb,
        projected_hours=projected_hours,
        warnings=warnings,
    )


def cuda_vram_snapshot() -> tuple[float | None, float | None, float | None]:
    import torch

    if not torch.cuda.is_available():
        return None, None, None
    alloc = torch.cuda.memory_allocated() / (1024 * 1024)
    reserved = torch.cuda.memory_reserved() / (1024 * 1024)
    peak = torch.cuda.max_memory_allocated() / (1024 * 1024)
    return alloc, reserved, peak


def cuda_vram_total_mb() -> float | None:
    import torch

    if not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(0)
    return props.total_memory / (1024 * 1024)


def reset_cuda_peak() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
