"""Heuristic source compression from container metadata (bitrate + codec)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from nomos2_upscaler.ffprobe import VideoProbe, fps_float

CleanupLevel = Literal["off", "light", "full"]

# bit_rate / (w*h*fps)
_BPPF_LIGHT = 0.14
_BPPF_FULL = 0.08

_LOW_COMPRESSION_CODECS = frozenset(
    {
        "prores",
        "ffv1",
        "huffyuv",
        "utvideo",
        "v210",
        "v410",
        "r210",
        "r10k",
        "mjpeg",
        "jpeg2000",
        "dnxhd",
        "dnxhr",
    }
)


@dataclass(frozen=True)
class CompressionAssessment:
    deband: CleanupLevel
    deblock: CleanupLevel
    bits_per_pixel_frame: float | None
    codec: str | None
    bit_rate: int | None
    reason: str


def bits_per_pixel_frame(
    *,
    bit_rate: int,
    width: int,
    height: int,
    fps_num: int,
    fps_den: int,
) -> float | None:
    fps = fps_float(fps_num, fps_den)
    if fps <= 0 or width <= 0 or height <= 0 or bit_rate <= 0:
        return None
    return bit_rate / (width * height * fps)


def assess_compression(probe: VideoProbe) -> CompressionAssessment:
    codec = (probe.codec_name or "").lower().split(".")[0] or None
    br = probe.bit_rate
    bppf = (
        bits_per_pixel_frame(
            bit_rate=br,
            width=probe.width,
            height=probe.height,
            fps_num=probe.fps_num,
            fps_den=probe.fps_den,
        )
        if br is not None and br > 0
        else None
    )

    if codec in _LOW_COMPRESSION_CODECS and (bppf is None or bppf >= _BPPF_LIGHT):
        return CompressionAssessment(
            deband="off",
            deblock="off",
            bits_per_pixel_frame=bppf,
            codec=codec,
            bit_rate=br,
            reason=f"codec {codec!r} with moderate bitrate",
        )

    if bppf is None:
        return CompressionAssessment(
            deband="light",
            deblock="light",
            bits_per_pixel_frame=None,
            codec=codec,
            bit_rate=br,
            reason="bitrate unknown; conservative light cleanup",
        )

    if bppf < _BPPF_FULL:
        return CompressionAssessment(
            deband="full",
            deblock="full",
            bits_per_pixel_frame=bppf,
            codec=codec,
            bit_rate=br,
            reason=f"low bitrate ({bppf:.3f} bpp/frame)",
        )

    if bppf < _BPPF_LIGHT:
        return CompressionAssessment(
            deband="light",
            deblock="light",
            bits_per_pixel_frame=bppf,
            codec=codec,
            bit_rate=br,
            reason=f"moderate bitrate ({bppf:.3f} bpp/frame)",
        )

    return CompressionAssessment(
        deband="off",
        deblock="off",
        bits_per_pixel_frame=bppf,
        codec=codec,
        bit_rate=br,
        reason=f"high bitrate ({bppf:.3f} bpp/frame)",
    )
