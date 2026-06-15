"""Pre-SR edge recovery strength (after FBCNN, before 4× MoSR)."""

from __future__ import annotations

from typing import Literal

RestoreDetailMode = Literal["off", "light", "default"]

_SCALES: dict[RestoreDetailMode, float] = {
    "off": 0.0,
    "light": 0.30,
    "default": 0.55,
}


def parse_restore_detail(value: str) -> RestoreDetailMode:
    key = value.strip().lower()
    if key not in _SCALES:
        raise ValueError(f"restore_detail must be off, light, or default, got {value!r}")
    return key  # type: ignore[return-value]


def restore_detail_scale(mode: RestoreDetailMode) -> float:
    return _SCALES[mode]
