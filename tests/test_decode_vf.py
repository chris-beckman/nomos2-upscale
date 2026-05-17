from __future__ import annotations

from nomos2_upscaler.pipeline import _build_decode_vf, _source_cleanup_vf


def test_source_cleanup_deblock_and_deband() -> None:
    seg = _source_cleanup_vf(deband=True, deblock=True)
    assert "deblock" in seg
    assert "gradfun" in seg
    assert seg.index("deblock") < seg.index("gradfun")


def test_decode_vf_clean_source_inserts_yuv_step() -> None:
    vf = _build_decode_vf("30", use_zscale=True, deband=True, deblock=True)
    assert "format=yuv420p" in vf
    assert "deblock" in vf
    assert "gradfun" in vf
    assert vf.index("format=yuv420p") < vf.index("format=rgb24")


def test_decode_vf_no_cleanup() -> None:
    vf = _build_decode_vf("30", use_zscale=False, deband=False, deblock=False)
    assert "deblock" not in vf
    assert "gradfun" not in vf
