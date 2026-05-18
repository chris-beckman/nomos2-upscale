from __future__ import annotations

import torch
import torch.nn.functional as F

from nomos2_upscaler.tiling import (
    count_tiles,
    downscale_max_height,
    effective_tile_pad,
    resize_to_hw,
    upscale_tiled,
    upscale_with_oom_retry,
)


def test_downscale_max_height_noop() -> None:
    x = torch.rand(1, 3, 100, 200)
    y = downscale_max_height(x, max_height=2160)
    assert y.shape == x.shape


def test_downscale_max_height_scales() -> None:
    x = torch.rand(1, 3, 4000, 2000)
    y = downscale_max_height(x, max_height=1080)
    assert y.shape[2] == 1080
    assert y.shape[3] == 540


def test_resize_to_hw_area_vs_bilinear() -> None:
    x = torch.ones(1, 3, 100, 100)
    ya = resize_to_hw(x, 50, 50, mode="area")
    yb = resize_to_hw(x, 50, 50, mode="bilinear")
    assert ya.shape == (1, 3, 50, 50)
    assert yb.shape == (1, 3, 50, 50)
    assert torch.isfinite(ya).all() and torch.isfinite(yb).all()


def test_upscale_tiled_no_nan() -> None:
    scale = 4

    def forward(t: torch.Tensor) -> torch.Tensor:
        return F.interpolate(t, scale_factor=scale, mode="bilinear", align_corners=False)

    lr = torch.rand(1, 3, 56, 56)
    out = upscale_tiled(
        forward,
        lr,
        scale=scale,
        tile_size=32,
        overlap_lr=8,
        device=torch.device("cpu"),
    )
    assert out.shape == (1, 3, 56 * scale, 56 * scale)
    assert torch.isfinite(out).all()


def test_upscale_with_oom_retry_cpu_identity_scale() -> None:
    scale = 2

    def forward(t: torch.Tensor) -> torch.Tensor:
        return F.interpolate(t, scale_factor=scale, mode="nearest")

    lr = torch.ones(1, 3, 16, 16)
    out, tr = upscale_with_oom_retry(
        forward,
        lr,
        scale=scale,
        initial_tile=512,
        min_tile=8,
        overlap_lr=2,
        device=torch.device("cpu"),
    )
    assert out.shape == (1, 3, 32, 32)
    assert torch.allclose(out, torch.ones_like(out))
    assert tr.path == "full"
    assert tr.num_tiles == 1


def test_count_tiles_matches_grid() -> None:
    n = count_tiles(56, 56, tile_size=32, overlap_lr=8)
    assert n >= 1


def test_effective_tile_pad_720p() -> None:
    assert effective_tile_pad(1280, 48) == 32
    assert effective_tile_pad(1920, 48) == 48
