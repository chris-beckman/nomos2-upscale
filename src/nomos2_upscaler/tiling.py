"""Tiled 4× super-resolution with HR-space overlap ramps and OOM retry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import torch
import torch.nn.functional as F

ResizeMode = Literal["area", "bilinear", "bicubic"]
TilingPath = Literal["full", "tiled"]


@dataclass(frozen=True)
class TilingResult:
    path: TilingPath
    tile_lr: int
    num_tiles: int
    oom_halves: int


def count_tiles(H: int, W: int, tile_size: int, overlap_lr: int) -> int:
    """Number of LR tiles in the grid (matches upscale_tiled loops)."""
    if tile_size <= overlap_lr:
        raise ValueError("tile_size must exceed overlap_lr")
    if H < 2 or W < 2:
        return 0
    stride = tile_size - overlap_lr
    n = 0
    for y0 in range(0, H, stride):
        for x0 in range(0, W, stride):
            y1 = min(H, y0 + tile_size)
            x1 = min(W, x0 + tile_size)
            if y1 - y0 >= 2 and x1 - x0 >= 2:
                n += 1
    return n


def _ramp_1d(length: int, ramp: int, edge_start: bool, edge_end: bool, device: torch.device) -> torch.Tensor:
    """Linear ramp from 0 at boundaries (when not image edge) to 1 in interior."""
    w = torch.ones(length, device=device, dtype=torch.float32)
    r = max(1, min(ramp, length))
    if not edge_start:
        w[:r] = torch.linspace(0.0, 1.0, r, device=device, dtype=torch.float32)
    if not edge_end:
        w[-r:] = torch.linspace(1.0, 0.0, r, device=device, dtype=torch.float32)
    return w


def _tile_weight_2d(
    h: int,
    w: int,
    *,
    ramp_h: int,
    ramp_w: int,
    top_edge: bool,
    bottom_edge: bool,
    left_edge: bool,
    right_edge: bool,
    device: torch.device,
) -> torch.Tensor:
    wy = _ramp_1d(h, ramp_h, top_edge, bottom_edge, device)
    wx = _ramp_1d(w, ramp_w, left_edge, right_edge, device)
    return (wy[:, None] * wx[None, :]).clamp(min=1e-6)


def resize_to_hw(
    hr: torch.Tensor,
    out_h: int,
    out_w: int,
    *,
    mode: ResizeMode = "area",
) -> torch.Tensor:
    """Resize (1,3,H,W) in [0,1] to exact height/width. Prefers area when shrinking."""
    _, _, h, w = hr.shape
    if h == out_h and w == out_w:
        return hr
    if mode == "area" and h >= out_h and w >= out_w:
        return F.interpolate(hr, size=(out_h, out_w), mode="area")
    if mode == "bicubic":
        return F.interpolate(hr, size=(out_h, out_w), mode="bicubic", align_corners=False)
    return F.interpolate(hr, size=(out_h, out_w), mode="bilinear", align_corners=False).clamp(0.0, 1.0)


def upscale_tiled(
    forward: Callable[[torch.Tensor], torch.Tensor],
    lr: torch.Tensor,
    *,
    scale: int,
    tile_size: int,
    overlap_lr: int,
    device: torch.device,
) -> torch.Tensor:
    """
    lr: (1,3,H,W) float32 [0,1] on device
    Returns (1,3,H*scale,W*scale) on device.
    """
    _, _, H, W = lr.shape
    if tile_size <= overlap_lr:
        raise ValueError("tile_size must exceed overlap_lr")
    stride = tile_size - overlap_lr
    ramp_h = overlap_lr * scale
    ramp_w = overlap_lr * scale
    out_h, out_w = H * scale, W * scale
    accum = torch.zeros(1, 3, out_h, out_w, device=device, dtype=torch.float32)
    wsum = torch.zeros(1, 1, out_h, out_w, device=device, dtype=torch.float32)

    for y0 in range(0, H, stride):
        for x0 in range(0, W, stride):
            y1 = min(H, y0 + tile_size)
            x1 = min(W, x0 + tile_size)
            if y1 - y0 < 2 or x1 - x0 < 2:
                continue
            crop = lr[:, :, y0:y1, x0:x1]
            with torch.inference_mode():
                hr = forward(crop)
            _, _, th, tw = hr.shape
            yo, xo = y0 * scale, x0 * scale
            top_edge = y0 == 0
            bottom_edge = y1 == H
            left_edge = x0 == 0
            right_edge = x1 == W
            wt = _tile_weight_2d(
                th,
                tw,
                ramp_h=ramp_h,
                ramp_w=ramp_w,
                top_edge=top_edge,
                bottom_edge=bottom_edge,
                left_edge=left_edge,
                right_edge=right_edge,
                device=device,
            )
            wt = wt.view(1, 1, th, tw)
            accum[:, :, yo : yo + th, xo : xo + tw] += hr * wt
            wsum[:, :, yo : yo + th, xo : xo + tw] += wt
    return (accum / wsum).clamp(0.0, 1.0)


def upscale_with_oom_retry(
    forward: Callable[[torch.Tensor], torch.Tensor],
    lr: torch.Tensor,
    *,
    scale: int,
    initial_tile: int,
    min_tile: int,
    overlap_lr: int,
    device: torch.device,
) -> tuple[torch.Tensor, TilingResult]:
    """Try full-frame forward first; on OOM use tiled path with halving tile."""
    _, _, H, W = lr.shape
    oom_types = (torch.cuda.OutOfMemoryError, MemoryError)
    try:
        with torch.inference_mode():
            out = forward(lr)
        return out, TilingResult(path="full", tile_lr=max(H, W), num_tiles=1, oom_halves=0)
    except oom_types:
        pass

    tile = initial_tile
    halves = 0
    initial = initial_tile
    while tile >= min_tile:
        try:
            out = upscale_tiled(
                forward,
                lr,
                scale=scale,
                tile_size=tile,
                overlap_lr=overlap_lr,
                device=device,
            )
            n = count_tiles(H, W, tile, overlap_lr)
            h = 0
            t = initial
            while t > tile:
                h += 1
                t //= 2
            return out, TilingResult(path="tiled", tile_lr=tile, num_tiles=max(1, n), oom_halves=h)
        except oom_types:
            tile //= 2
            halves += 1
    raise RuntimeError("OOM even at minimum tile size; try smaller input or --device cpu")


def downscale_max_height(
    hr: torch.Tensor,
    max_height: int,
    *,
    mode: ResizeMode = "area",
) -> torch.Tensor:
    """hr (1,3,H,W) in [0,1]. If H>max_height, scale preserving aspect so height==max_height."""
    _, _, h, w = hr.shape
    if h <= max_height:
        return hr
    new_h = max_height
    new_w = max(1, int(round(w * (new_h / h))))
    return resize_to_hw(hr, new_h, new_w, mode=mode).clamp(0.0, 1.0)


def effective_tile_pad(lr_max_dim: int, default_pad: int) -> int:
    """Smaller overlap on modest LR frames (720p-class) to cut tile count."""
    if lr_max_dim <= 1280:
        return min(default_pad, 32)
    return default_pad
