from __future__ import annotations

from nomos2_upscaler.temporal_fuse import resolve_temporal_mode


def test_resolve_temporal_modes() -> None:
    assert resolve_temporal_mode(temporal="unified") == "unified"
    assert resolve_temporal_mode(temporal="fast") == "fast"
    assert resolve_temporal_mode(temporal="off") == "off"
