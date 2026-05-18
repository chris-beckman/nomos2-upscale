from __future__ import annotations

from nomos2_upscaler.messages import (
    format_calibration_note,
    pace_advisory,
    quality12h_hint,
)
from nomos2_upscaler.vram_calibrate import CalibrationResult
from nomos2_upscaler.run_metrics import FrameMetrics


def test_calibration_note_hidden_when_full_frame() -> None:
    assert (
        format_calibration_note(
            restore_path="full",
            sr_path="full",
            tile_lr=1024,
            peak_mb=1000.0,
            probe_s=2.0,
            applied_auto_tile=False,
        )
        is None
    )


def test_pace_advisory_none_for_healthy_full_frame() -> None:
    last = FrameMetrics(
        frame=10,
        wall_s=1.7,
        sr_path="full",
        restore_path="full",
        sr_tiles=1,
        restore_tiles=1,
    )
    assert (
        pace_advisory(
            avg_s=1.7,
            proj_h=6.8,
            device_is_cuda=True,
            preset="mosr",
            restore="fbcnn",
            last=last,
            max_hours=12.0,
        )
        is None
    )


def test_pace_advisory_on_track_not_shown_as_slow() -> None:
    last = FrameMetrics(frame=10, wall_s=1.7, sr_path="full", restore_path="full")
    note = pace_advisory(
        avg_s=1.7,
        proj_h=6.8,
        device_is_cuda=True,
        preset="mosr",
        restore="fbcnn",
        last=last,
        max_hours=None,
    )
    assert note is None


def test_quality12h_hint_when_headroom() -> None:
    cal = CalibrationResult(
        restore_path="full",
        sr_path="full",
        recommended_tile_lr=1024,
        peak_vram_mb=8000.0,
        probe_wall_s=0.8,
    )
    hint = quality12h_hint(
        calibration=cal,
        preset="mosr",
        restore="fbcnn",
        lr_max_dim=1280,
        out_height=2160,
    )
    assert hint is not None
    assert "quality12h" in hint


def test_pace_advisory_heavy_tiling() -> None:
    last = FrameMetrics(frame=10, wall_s=3.0, sr_path="tiled", sr_tiles=16, restore_path="full")
    note = pace_advisory(
        avg_s=3.0,
        proj_h=20.0,
        device_is_cuda=True,
        preset="dat",
        restore="fbcnn",
        last=last,
        max_hours=None,
    )
    assert note is not None
    assert "tiling" in note.lower()
    assert "mosr" in note
