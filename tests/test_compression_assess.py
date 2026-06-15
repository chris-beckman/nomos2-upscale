from __future__ import annotations

from nomos2_upscaler.compression_assess import assess_compression, bits_per_pixel_frame
from nomos2_upscaler.ffprobe import VideoProbe, _parse_bit_rate


def test_parse_bit_rate() -> None:
    assert _parse_bit_rate("5000000") == 5_000_000
    assert _parse_bit_rate(0) is None
    assert _parse_bit_rate(None) is None


def test_bits_per_pixel_frame_720p() -> None:
    bppf = bits_per_pixel_frame(
        bit_rate=2_000_000,
        width=1280,
        height=720,
        fps_num=30000,
        fps_den=1001,
    )
    assert bppf is not None
    assert bppf < 0.08


def test_assess_heavily_compressed() -> None:
    probe = VideoProbe(
        width=1280,
        height=720,
        fps_num=30,
        fps_den=1,
        duration_sec=60.0,
        audio_codec=None,
        audio_channels=2,
        codec_name="h264",
        bit_rate=1_500_000,
    )
    a = assess_compression(probe)
    assert a.deband == "full"
    assert a.deblock == "full"


def test_assess_clean_prores() -> None:
    probe = VideoProbe(
        width=1920,
        height=1080,
        fps_num=24,
        fps_den=1,
        duration_sec=60.0,
        audio_codec=None,
        audio_channels=2,
        codec_name="prores",
        bit_rate=120_000_000,
    )
    a = assess_compression(probe)
    assert a.deband == "off"
    assert a.deblock == "off"


def test_assess_unknown_bitrate_conservative() -> None:
    probe = VideoProbe(
        width=640,
        height=360,
        fps_num=30,
        fps_den=1,
        duration_sec=10.0,
        audio_codec=None,
        audio_channels=2,
        codec_name="h264",
        bit_rate=None,
    )
    a = assess_compression(probe)
    assert a.deband == "light"
    assert a.deblock == "light"
