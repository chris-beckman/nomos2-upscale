from __future__ import annotations

from nomos2_upscaler.config import RESTORE_PRESETS


def test_restore_presets_fbcnn() -> None:
    assert "fbcnn" in RESTORE_PRESETS
    p = RESTORE_PRESETS["fbcnn"]
    assert p.filename.endswith("fbcnn_color.pth")
