from __future__ import annotations

import pytest

from nomos2_upscaler.delivery_profiles import (
    VideoEncodeSettings,
    build_ffmpeg_video_encoder_args,
    compute_gop,
    default_x265_params,
    resolve_video_settings,
)


@pytest.mark.parametrize(
    ("quality", "final_h", "libx265", "compat", "expect"),
    [
        ("balanced", 1080, True, False, ("libx265", 18, "slow")),
        ("balanced", 1440, True, False, ("libx265", 20, "medium")),
        ("balanced", 2160, True, False, ("libx265", 20, "medium")),
        ("fast", 1080, True, False, ("libx265", 19, "medium")),
        ("archive", 1080, True, False, ("libx265", 17, "veryslow")),
        ("balanced", 1080, False, False, ("libx264", 17, "slow")),
        ("balanced", 2160, False, False, ("libx264", 19, "slow")),
        ("balanced", 1080, True, True, ("libx264", 17, "slow")),
    ],
)
def test_resolve_video_settings_golden(
    quality: str,
    final_h: int,
    libx265: bool,
    compat: bool,
    expect: tuple[str, int, str],
) -> None:
    codec, crf, preset = expect
    xp = default_x265_params(quality) if codec == "libx265" else None  # type: ignore[arg-type]
    got = resolve_video_settings(
        quality=quality,  # type: ignore[arg-type]
        final_height=final_h,
        libx265_available=libx265,
        compat_h264=compat,
        video_codec=None,
        crf=None,
        encoder_preset=None,
    )
    assert got == VideoEncodeSettings(codec=codec, crf=crf, preset=preset, x265_params=xp)  # type: ignore[arg-type]


def test_resolve_video_settings_x265_params_override() -> None:
    got = resolve_video_settings(
        quality="balanced",
        final_height=1080,
        libx265_available=True,
        compat_h264=False,
        video_codec=None,
        crf=None,
        encoder_preset=None,
        x265_params="aq-mode=2:psy-rd=2.0",
    )
    assert got.x265_params == "aq-mode=2:psy-rd=2.0"


def test_resolve_video_settings_x265_empty_disables_params() -> None:
    got = resolve_video_settings(
        quality="balanced",
        final_height=1080,
        libx265_available=True,
        compat_h264=False,
        video_codec=None,
        crf=None,
        encoder_preset=None,
        x265_params="  ",
    )
    assert got.x265_params is None


def test_resolve_video_settings_libx265_codec_override_respects_empty_x265() -> None:
    got = resolve_video_settings(
        quality="balanced",
        final_height=1080,
        libx265_available=True,
        compat_h264=False,
        video_codec="libx265",
        crf=None,
        encoder_preset=None,
        x265_params="",
    )
    assert got.codec == "libx265"
    assert got.x265_params is None


def test_build_encoder_args_contains_gop() -> None:
    s = VideoEncodeSettings(codec="libx265", crf=20, preset="slow", x265_params="aq-mode=3")
    args = build_ffmpeg_video_encoder_args(s, 30000, 1001)
    gop = compute_gop(30000, 1001)
    assert "-g" in args
    assert str(gop) in args
    assert "-keyint_min" in args
    assert "-x265-params" in args
    assert "aq-mode=3" in args


def test_default_x265_params_balanced() -> None:
    xp = default_x265_params("balanced")
    assert "psy-rd=1.65" in xp
    assert "aq-mode=3" in xp


def test_build_encoder_args_skips_x265_when_none() -> None:
    s = VideoEncodeSettings(codec="libx265", crf=20, preset="slow", x265_params=None)
    args = build_ffmpeg_video_encoder_args(s, 30000, 1001)
    assert "-x265-params" not in args
