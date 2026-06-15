"""CLI profile presets (main command surface)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ProfileName = Literal["default", "fast", "soft", "quality", "compressed", "clean"]

VALID_PROFILES = frozenset({"default", "fast", "soft", "quality", "compressed", "clean"})

_QUALITY_X265_PARAMS = "psy-rd=1.2:psy-rdoq=0.8:aq-mode=3"


@dataclass(frozen=True)
class ProfileOverrides:
    preset: str | None = None
    restore: str | None = None
    quality: str | None = None
    temporal: str | None = None
    clean_source: bool = False
    detail_enhance: bool = False
    restore_detail: str | None = None
    temporal_blend: float | None = None
    auto_source_cleanup: bool | None = None
    crf: int | None = None
    encoder_preset: str | None = None
    x265_params: str | None = None


_PROFILES: dict[str, ProfileOverrides] = {
    "default": ProfileOverrides(restore_detail="light"),
    "fast": ProfileOverrides(
        preset="mosr",
        restore="off",
        quality="fast",
        temporal="fast",
        restore_detail="off",
    ),
    "soft": ProfileOverrides(
        preset="mosr",
        restore="off",
        temporal="unified",
        temporal_blend=0.22,
        restore_detail="off",
        auto_source_cleanup=False,
    ),
    "quality": ProfileOverrides(
        preset="mosr",
        restore="fbcnn",
        temporal="unified",
        crf=18,
        encoder_preset="slow",
        x265_params=_QUALITY_X265_PARAMS,
    ),
    "compressed": ProfileOverrides(
        preset="mosr",
        restore="fbcnn",
        clean_source=True,
        crf=18,
        encoder_preset="slow",
        x265_params=_QUALITY_X265_PARAMS,
    ),
    "clean": ProfileOverrides(preset="mosr", restore="off"),
}


def apply_profile(name: str | None) -> ProfileOverrides:
    if name is None:
        return ProfileOverrides()
    key = name.strip().lower()
    if key not in VALID_PROFILES:
        raise ValueError(
            f"profile must be one of {', '.join(sorted(VALID_PROFILES))}, got {name!r}"
        )
    return _PROFILES[key]
