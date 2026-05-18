"""Probe GPU VRAM to recommend LR tile size before the main upscale loop."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from typing import Callable

import torch

from nomos2_upscaler.tiling import TilingResult, upscale_with_oom_retry


@dataclass(frozen=True)
class CalibrationResult:
    restore_path: str
    sr_path: str
    recommended_tile_lr: int
    peak_vram_mb: float
    probe_wall_s: float
    restore_tile_lr: int = 0
    sr_tile_lr: int = 0

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))


def _dummy_lr(h: int, w: int, device: torch.device) -> torch.Tensor:
    return torch.zeros(1, 3, h, w, device=device, dtype=torch.float32)


def _probe_forward(
    label: str,
    forward: Callable[[torch.Tensor], torch.Tensor],
    lr: torch.Tensor,
    *,
    scale: int,
    tile_lr: int,
    overlap_lr: int,
    device: torch.device,
    min_tile: int = 64,
) -> tuple[TilingResult, float]:
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    _, tr = upscale_with_oom_retry(
        forward,
        lr,
        scale=scale,
        initial_tile=tile_lr,
        min_tile=min_tile,
        overlap_lr=overlap_lr,
        device=device,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / (1024 * 1024) if device.type == "cuda" else 0.0
    return tr, peak if device.type == "cuda" else 0.0


def calibrate_vram(
    *,
    lr_h: int,
    lr_w: int,
    restore_forward: Callable[[torch.Tensor], torch.Tensor] | None,
    sr_forward: Callable[[torch.Tensor], torch.Tensor],
    sr_scale: int,
    device: torch.device,
    default_tile_lr: int,
    overlap_lr: int,
    min_tile: int = 64,
) -> CalibrationResult | None:
    """
    Binary-search max stable SR tile with both models resident.
    Returns None on CPU (no calibration).
    """
    if device.type != "cuda":
        return None

    lr = _dummy_lr(lr_h, lr_w, device)
    peak = 0.0
    t0 = time.perf_counter()

    restore_tr = TilingResult(path="full", tile_lr=max(lr_h, lr_w), num_tiles=1, oom_halves=0)
    if restore_forward is not None:
        restore_tr, p = _probe_forward(
            "restore",
            restore_forward,
            lr,
            scale=1,
            tile_lr=max(lr_h, lr_w, default_tile_lr),
            overlap_lr=overlap_lr,
            device=device,
            min_tile=min_tile,
        )
        peak = max(peak, p)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    sr_tr, p = _probe_forward(
        "sr_full",
        sr_forward,
        lr,
        scale=sr_scale,
        tile_lr=max(lr_h, lr_w, default_tile_lr),
        overlap_lr=overlap_lr,
        device=device,
        min_tile=min_tile,
    )
    peak = max(peak, p)

    if sr_tr.path == "full":
        recommended = max(lr_h, lr_w, default_tile_lr)
        wall = time.perf_counter() - t0
        return CalibrationResult(
            restore_path=restore_tr.path,
            sr_path=sr_tr.path,
            recommended_tile_lr=min(default_tile_lr, recommended),
            peak_vram_mb=peak,
            probe_wall_s=wall,
            restore_tile_lr=restore_tr.tile_lr,
            sr_tile_lr=sr_tr.tile_lr,
        )

    # Binary search largest tile that succeeds for SR with models still loaded
    lo, hi = min_tile, min(default_tile_lr, max(lr_h, lr_w))
    best = min_tile
    best_tr = sr_tr
    while lo <= hi:
        mid = (lo + hi) // 2
        mid = max(min_tile, (mid // 8) * 8 or min_tile)
        try:
            tr, p = _probe_forward(
                "sr_tile",
                sr_forward,
                lr,
                scale=sr_scale,
                tile_lr=mid,
                overlap_lr=overlap_lr,
                device=device,
                min_tile=min_tile,
            )
            peak = max(peak, p)
            best = mid
            best_tr = tr
            lo = mid + 8
        except RuntimeError:
            hi = mid - 8

    wall = time.perf_counter() - t0
    return CalibrationResult(
        restore_path=restore_tr.path,
        sr_path=best_tr.path,
        recommended_tile_lr=best,
        peak_vram_mb=peak,
        probe_wall_s=wall,
        restore_tile_lr=restore_tr.tile_lr,
        sr_tile_lr=best_tr.tile_lr,
    )
