from __future__ import annotations

import torch

from nomos2_upscaler.detail_enhance import apply_detail_enhance


def test_detail_disabled_is_identity() -> None:
    x = torch.rand(1, 3, 32, 32)
    y = apply_detail_enhance(x, enabled=False)
    assert torch.allclose(y, x)


def test_detail_flat_stays_close() -> None:
    x = torch.full((1, 3, 64, 64), 0.37)
    y = apply_detail_enhance(x, enabled=True)
    assert (y - x).abs().max().item() < 0.02


def test_detail_sharp_step_has_small_nonzero_change() -> None:
    x = torch.zeros(1, 3, 32, 32)
    x[:, :, :, 16:] = 0.85
    y = apply_detail_enhance(x, enabled=True)
    assert (y - x).abs().max().item() > 1e-5
    assert (y - x).abs().mean().item() < 0.08


def test_detail_flat_color_hue_stable() -> None:
    """Uniform patch: channels should stay in proportion (no chroma sharpen)."""
    x = torch.tensor([[[[0.2, 0.45, 0.7]]]]).reshape(1, 3, 1, 1).expand(1, 3, 32, 32).clone()
    y = apply_detail_enhance(x, enabled=True)
    assert (y - x).abs().max().item() < 0.02
    r, g = y[0, 0, 0, 0], y[0, 1, 0, 0]
    assert abs((g / r) - (0.45 / 0.2)) < 0.02
