from __future__ import annotations

from nomos2_upscaler.run_metrics import FrameMetrics, build_summary


def test_build_summary_empty() -> None:
    s = build_summary([], est_frames=100, peak_vram_mb=None)
    assert s.frames_processed == 0
    assert "no frames" in s.warnings[0]


def test_build_summary_aggregates() -> None:
    frames = [
        FrameMetrics(frame=1, wall_s=1.0, sr_s=0.8, restore_s=0.1, sr_path="tiled", restore_path="full"),
        FrameMetrics(frame=2, wall_s=2.0, sr_s=1.5, restore_s=0.2, sr_path="full", restore_path="full"),
    ]
    s = build_summary(frames, est_frames=1000, peak_vram_mb=512.0)
    assert s.wall_mean_s == 1.5
    assert s.wall_median_s == 1.5
    assert s.pct_frames_sr_tiled == 50.0
    assert s.projected_hours > 0
    assert s.peak_vram_mb == 512.0
