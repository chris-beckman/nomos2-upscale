from __future__ import annotations

from nomos2_upscaler.pipeline import (
    _build_decode_vf,
    _resolve_cleanup_levels,
    _source_cleanup_vf,
)


def test_resolve_cleanup_light_with_restore() -> None:
    d, b = _resolve_cleanup_levels(
        restore_on=True,
        deband=False,
        deblock=False,
        clean_source=False,
    )
    assert d == "light"
    assert b == "light"


def test_resolve_cleanup_full_with_clean_source() -> None:
    d, b = _resolve_cleanup_levels(
        restore_on=True,
        deband=True,
        deblock=True,
        clean_source=True,
    )
    assert d == "full"
    assert b == "full"


def test_source_cleanup_full_stronger_than_light() -> None:
    light = _source_cleanup_vf(deband="light", deblock="light")
    full = _source_cleanup_vf(deband="full", deblock="full")
    assert "strength=0.90" in light
    assert "strength=1.0" in full


def test_decode_vf_default_restore_cleanup() -> None:
    d, b = _resolve_cleanup_levels(
        restore_on=True,
        deband=False,
        deblock=False,
        clean_source=False,
    )
    vf = _build_decode_vf("30", use_zscale=True, deband=d, deblock=b)
    assert "format=yuv420p" in vf
    assert "deblock" in vf
    assert "gradfun" in vf


def test_decode_vf_no_cleanup() -> None:
    vf = _build_decode_vf("30", use_zscale=False, deband="off", deblock="off")
    assert "deblock" not in vf
    assert "gradfun" not in vf
