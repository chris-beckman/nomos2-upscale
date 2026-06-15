from __future__ import annotations

from nomos2_upscale.config import PRESETS, RESTORE_PRESETS


def test_restore_presets_fbcnn() -> None:
    assert "fbcnn" in RESTORE_PRESETS
    p = RESTORE_PRESETS["fbcnn"]
    assert p.filename.endswith("fbcnn_color.pth")
    assert len(p.revision) == 40


def test_presets_pinned_revisions() -> None:
    for preset in {**PRESETS, **RESTORE_PRESETS}.values():
        assert len(preset.revision) == 40
