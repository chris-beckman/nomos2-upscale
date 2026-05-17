"""Temporal fusion after SR: scene cuts, optional LR shift + warped blend (unified / fast / off)."""

from __future__ import annotations

import warnings
from typing import Literal

import torch
import torch.nn.functional as F

TemporalMode = Literal["unified", "fast", "off"]


def _rgb_to_gray(x: torch.Tensor) -> torch.Tensor:
    """x: (1,3,H,W) float. Return (1,1,H,W) luminance."""
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    return 0.299 * r + 0.587 * g + 0.114 * b


def _estimate_global_shift_lr(prev_lr: torch.Tensor, curr_lr: torch.Tensor, *, max_shift: int = 24) -> tuple[int, int]:
    """
    Integer (dx, dy) in LR pixels: best shift to align prev toward curr (prev shifted by (-dx,-dy) matches curr).
    Coarse search on downscaled grayscale for speed.
    """
    _, _, H, W = prev_lr.shape
    sh = max(32, min(H, 96))
    sw = max(32, min(W, 96))
    prev_g = _rgb_to_gray(prev_lr)
    curr_g = _rgb_to_gray(curr_lr)
    prev_s = F.interpolate(prev_g, size=(sh, sw), mode="area")
    curr_s = F.interpolate(curr_g, size=(sh, sw), mode="area")

    best_dx, best_dy = 0, 0
    best_err = float("inf")
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            if dx == 0 and dy == 0:
                rolled = prev_s
            else:
                rolled = torch.roll(prev_s, shifts=(-dy, -dx), dims=(2, 3))
            err = (rolled - curr_s).pow(2).mean().item()
            if err < best_err:
                best_err = err
                best_dx, best_dy = dx, dy
    return best_dx, best_dy


def _roll_hw(x: torch.Tensor, dx: int, dy: int) -> torch.Tensor:
    if dx == 0 and dy == 0:
        return x
    return torch.roll(x, shifts=(-dy, -dx), dims=(2, 3))


def apply_temporal_fuse(
    mode: TemporalMode,
    curr_hr: torch.Tensor,
    prev_hr: torch.Tensor | None,
    curr_lr: torch.Tensor,
    prev_lr: torch.Tensor | None,
    *,
    scene_cut_threshold: float,
    temporal_blend: float,
    scale_hw: tuple[float, float],
) -> torch.Tensor:
    """
    curr_hr, prev_hr: (1,3,H,W) float [0,1] on same device.
    curr_lr, prev_lr: (1,3,h,w) LR tensors for motion (unified only).
    scale_hw: (hr_h / lr_h, hr_w / lr_w) for mapping LR shift to HR pixels.
    """
    if mode == "off" or prev_hr is None:
        return curr_hr

    diff_hr = (curr_hr - prev_hr).abs().mean()
    if diff_hr.item() >= scene_cut_threshold:
        return curr_hr

    tb = max(0.0, min(1.0, temporal_blend))
    if tb <= 0.0:
        return curr_hr

    if mode == "fast":
        return curr_hr * (1.0 - tb) + prev_hr * tb

    # unified: LR shift + warped blend with confidence
    if prev_lr is None:
        return curr_hr * (1.0 - tb) + prev_hr * tb

    dx, dy = _estimate_global_shift_lr(prev_lr, curr_lr)
    sh, sw = scale_hw
    dx_h = int(round(dx * sw))
    dy_h = int(round(dy * sh))
    # Clamp rolls to avoid huge rolls on bad estimates
    _, _, Hh, Wh = curr_hr.shape
    dx_h = max(-Wh + 1, min(Wh - 1, dx_h))
    dy_h = max(-Hh + 1, min(Hh - 1, dy_h))
    warped = _roll_hw(prev_hr, dx_h, dy_h)
    match = 1.0 - (warped - curr_hr).abs().clamp(0.0, 1.0).mean(dim=1, keepdim=True) * 4.0
    conf = match.clamp(0.0, 1.0)

    lr_motion = (curr_lr - prev_lr).abs().mean()
    # High LR motion -> reduce temporal pull (gate in [0,1], higher motion -> lower gate)
    motion_gate = (lr_motion / (lr_motion + 0.04)).clamp(0.0, 1.0)
    eff = tb * conf * (1.0 - motion_gate)
    return curr_hr * (1.0 - eff) + warped * eff


def resolve_temporal_mode(
    *,
    temporal: TemporalMode,
    no_temporal_blend: bool,
) -> TemporalMode:
    if no_temporal_blend:
        warnings.warn(
            "--no-temporal-blend is deprecated; use --temporal off (or --temporal fast). "
            "Treating as --temporal off for this run.",
            DeprecationWarning,
            stacklevel=3,
        )
        return "off"
    return temporal
