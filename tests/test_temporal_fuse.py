from __future__ import annotations

import warnings

import pytest
import torch

from nomos2_upscaler.temporal_fuse import apply_temporal_fuse, resolve_temporal_mode


def test_resolve_temporal_mode_deprecation_maps_to_off() -> None:
    with pytest.warns(DeprecationWarning, match="no-temporal-blend"):
        assert resolve_temporal_mode(temporal="unified", no_temporal_blend=True) == "off"


def test_resolve_temporal_mode_no_flag() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert resolve_temporal_mode(temporal="fast", no_temporal_blend=False) == "fast"


def test_apply_temporal_off_ignores_prev() -> None:
    curr = torch.ones(1, 3, 8, 8) * 0.8
    prev = torch.ones(1, 3, 8, 8) * 0.2
    lr = torch.zeros(1, 3, 2, 2)
    out = apply_temporal_fuse(
        "off",
        curr,
        prev,
        lr,
        lr,
        scene_cut_threshold=0.01,
        temporal_blend=0.5,
        scale_hw=(4.0, 4.0),
    )
    assert torch.allclose(out, curr)


def test_apply_temporal_scene_cut_skips_blend() -> None:
    curr = torch.ones(1, 3, 8, 8)
    prev = torch.zeros(1, 3, 8, 8)
    lr = torch.zeros(1, 3, 2, 2)
    out = apply_temporal_fuse(
        "fast",
        curr,
        prev,
        lr,
        lr,
        scene_cut_threshold=0.01,
        temporal_blend=0.5,
        scale_hw=(4.0, 4.0),
    )
    assert torch.allclose(out, curr)


def test_apply_temporal_fast_blends() -> None:
    curr = torch.ones(1, 3, 8, 8) * 0.8
    prev = torch.ones(1, 3, 8, 8) * 0.2
    lr = torch.zeros(1, 3, 2, 2)
    out = apply_temporal_fuse(
        "fast",
        curr,
        prev,
        lr,
        lr,
        scene_cut_threshold=1.0,
        temporal_blend=0.5,
        scale_hw=(4.0, 4.0),
    )
    expect = curr * 0.5 + prev * 0.5
    assert torch.allclose(out, expect, atol=1e-5)


def test_apply_temporal_unified_near_static() -> None:
    g = torch.full((1, 3, 16, 16), 0.42)
    lr0 = torch.full((1, 3, 4, 4), 0.11)
    lr1 = lr0 + 0.001
    out = apply_temporal_fuse(
        "unified",
        g,
        g.clone(),
        lr1,
        lr0,
        scene_cut_threshold=1.0,
        temporal_blend=0.2,
        scale_hw=(4.0, 4.0),
    )
    assert (out - g).abs().mean().item() < 0.05
