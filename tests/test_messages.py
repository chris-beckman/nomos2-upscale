from __future__ import annotations

from nomos2_upscaler.messages import (
    pace_advisory,
    quality_profile_hint,
    suppress_known_rocm_warnings,
)


class _Cal:
    restore_path = "full"
    sr_path = "full"
    probe_wall_s = 0.5


def test_quality_profile_hint_when_headroom() -> None:
    hint = quality_profile_hint(
        calibration=_Cal(),
        preset="mosr",
        restore="fbcnn",
        lr_max_dim=1280,
        out_height=2160,
    )
    assert hint is not None
    assert "quality" in hint
    assert "MoSR" in hint
    assert "DAT" not in hint


def test_pace_advisory_cpu() -> None:
    note = pace_advisory(
        avg_s=2.0,
        proj_h=10.0,
        device_is_gpu=False,
        preset="mosr",
        restore="fbcnn",
        last=None,
    )
    assert note is not None
    assert "CPU" in note


def test_suppress_rocm_only_on_hip(monkeypatch) -> None:
    import torch

    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    suppress_known_rocm_warnings()
    monkeypatch.setattr(torch.version, "hip", "6.2.0", raising=False)
    suppress_known_rocm_warnings()
