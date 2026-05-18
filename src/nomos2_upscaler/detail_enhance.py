"""Luma-only edge-gated detail on float RGB [0,1] (post-SR opt-in; pre-SR uses strength_scale)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

# Edge-gated unsharp on luminance only; flats/skin midtones stay near untouched.
_DETAIL_THRESH = 0.017
_DETAIL_STRENGTH = 0.26
_DETAIL_GATE_RAMP = 0.048
_LUMA_RATIO_CLAMP = (0.87, 1.17)
_LUMA_FLOOR = 0.02


def _luma(rgb: torch.Tensor) -> torch.Tensor:
    """(1,3,H,W) -> (1,1,H,W) Rec.709 luma."""
    return 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]


def _box_blur(x: torch.Tensor, kernel: int = 3) -> torch.Tensor:
    """x (1,C,H,W). Box blur via avg_pool."""
    pad = kernel // 2
    y = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    return F.avg_pool2d(y, kernel_size=kernel, stride=1, padding=0)


def apply_detail_enhance(
    hr: torch.Tensor,
    *,
    enabled: bool,
    strength_scale: float = 1.0,
) -> torch.Tensor:
    """
    hr: (1,3,H,W) float [0,1]. Returns same shape.

    High-threshold edge gate on luma; boost applied via bounded luminance ratio
    so hue stays stable and chroma does not ring.
    """
    if not enabled:
        return hr

    luma = _luma(hr)
    blur = _box_blur(_box_blur(luma, 3), 3)
    high = (luma - blur).abs()
    gate = ((high - _DETAIL_THRESH) / _DETAIL_GATE_RAMP).clamp(0.0, 1.0)
    detail = luma - blur
    eff = _DETAIL_STRENGTH * max(0.0, strength_scale)
    luma_new = (luma + eff * gate * detail).clamp(0.0, 1.0)

    eps = 1e-4
    safe = luma.clamp(min=eps)
    ratio = luma_new / safe
    lo, hi = _LUMA_RATIO_CLAMP
    ratio = ratio.clamp(lo, hi)
    # Skip ratio on very dark pixels (ratio is unstable; leave them alone).
    ratio = torch.where(luma > _LUMA_FLOOR, ratio, torch.ones_like(ratio))
    return (hr * ratio).clamp(0.0, 1.0)
