from __future__ import annotations

import pytest

from nomos2_upscaler.restore_detail import parse_restore_detail, restore_detail_scale


def test_restore_detail_scales() -> None:
    assert restore_detail_scale("off") == 0.0
    assert restore_detail_scale("light") == 0.30
    assert restore_detail_scale("default") == 0.55


def test_parse_restore_detail_invalid() -> None:
    with pytest.raises(ValueError, match="restore_detail"):
        parse_restore_detail("strong")
