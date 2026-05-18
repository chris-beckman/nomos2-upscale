"""Encode ladder: libx265 primary, libx264 fallback / --compat-h264."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal

Quality = Literal["balanced", "fast", "archive"]


class HeightTier(Enum):
    H1080 = "h1080"
    H2160 = "h2160"


def height_tier(final_height: int) -> HeightTier:
    if final_height <= 1080:
        return HeightTier.H1080
    return HeightTier.H2160


@dataclass(frozen=True)
class VideoEncodeSettings:
    codec: Literal["libx265", "libx264"]
    crf: int
    preset: str
    x265_params: str | None = None


def default_x265_params(quality: Quality) -> str:
    """Conservative perceptual tuning for libx265."""
    if quality == "fast":
        return "psy-rd=1.5:psy-rdoq=1.0:aq-mode=3"
    if quality == "archive":
        return "psy-rd=2.2:psy-rdoq=1.6:aq-mode=3"
    return "psy-rd=1.65:psy-rdoq=1.05:aq-mode=3"


def compute_gop(fps_num: int, fps_den: int) -> int:
    if fps_den <= 0:
        return 48
    fps = fps_num / fps_den
    return max(2, int(round(2 * fps)))


def _x265_crf(quality: Quality, tier: HeightTier) -> int:
    base = 18 if tier == HeightTier.H1080 else 20
    if quality == "fast":
        base += 1
    elif quality == "archive":
        base -= 1
    return base


def _x264_crf(quality: Quality, tier: HeightTier) -> int:
    base = 17 if tier == HeightTier.H1080 else 19
    if quality == "fast":
        base += 1
    elif quality == "archive":
        base -= 1
    return base


def _x265_preset(quality: Quality, tier: HeightTier) -> str:
    if quality == "fast":
        return "medium"
    if quality == "archive":
        return "veryslow"
    # 4K+ output: medium keeps CRF quality but cuts encode wall time vs slow (common bottleneck).
    if quality == "balanced" and tier == HeightTier.H2160:
        return "medium"
    return "slow"


def _x264_preset(quality: Quality) -> str:
    if quality == "fast":
        return "medium"
    if quality == "archive":
        return "veryslow"
    return "slow"


def resolve_video_settings(
    *,
    quality: Quality,
    final_height: int,
    libx265_available: bool,
    compat_h264: bool,
    video_codec: str | None,
    crf: int | None,
    encoder_preset: str | None,
    x265_params: str | None = None,
) -> VideoEncodeSettings:
    tier = height_tier(final_height)
    if video_codec is not None:
        vc = video_codec.lower()
        if vc not in ("libx264", "libx265"):
            raise ValueError(f"Unsupported --video-codec {video_codec!r} (use libx264 or libx265)")
        c = crf if crf is not None else (
            _x265_crf(quality, tier) if vc == "libx265" else _x264_crf(quality, tier)
        )
        p = encoder_preset or (
            _x265_preset(quality, tier) if vc == "libx265" else _x264_preset(quality)
        )
        if vc == "libx265":
            if x265_params is not None and x265_params.strip() == "":
                xp: str | None = None
            elif x265_params is not None:
                xp = x265_params.strip()
            else:
                xp = default_x265_params(quality)
        else:
            xp = None
        return VideoEncodeSettings(codec=vc, crf=c, preset=p, x265_params=xp)

    if compat_h264 or not libx265_available:
        c = crf if crf is not None else _x264_crf(quality, tier)
        p = encoder_preset or _x264_preset(quality)
        return VideoEncodeSettings(codec="libx264", crf=c, preset=p, x265_params=None)

    c = crf if crf is not None else _x265_crf(quality, tier)
    p = encoder_preset or _x265_preset(quality, tier)
    if x265_params is not None and x265_params.strip() == "":
        xp = None
    elif x265_params is not None:
        xp = x265_params.strip()
    else:
        xp = default_x265_params(quality)
    return VideoEncodeSettings(codec="libx265", crf=c, preset=p, x265_params=xp)


def build_ffmpeg_video_encoder_args(
    settings: VideoEncodeSettings,
    fps_num: int,
    fps_den: int,
) -> list[str]:
    gop = compute_gop(fps_num, fps_den)
    ki = max(1, gop // 2)
    out: list[str] = [
        "-crf",
        str(settings.crf),
        "-preset",
        settings.preset,
        "-g",
        str(gop),
        "-keyint_min",
        str(ki),
    ]
    if settings.codec == "libx265" and settings.x265_params:
        out += ["-x265-params", settings.x265_params]
    return out
