"""ffprobe JSON helpers."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path


@dataclass(frozen=True)
class VideoProbe:
    width: int
    height: int
    fps_num: int
    fps_den: int
    duration_sec: float
    audio_codec: str | None
    audio_channels: int
    codec_name: str | None = None
    bit_rate: int | None = None


def _parse_rational(s: str) -> tuple[int, int]:
    if not s or s == "0/0":
        return (25, 1)
    parts = s.split("/")
    if len(parts) == 2:
        return (int(parts[0]), int(parts[1]))
    return (int(float(s)), 1)


def probe_video(path: Path, ffprobe_bin: str = "ffprobe") -> VideoProbe:
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,avg_frame_rate,codec_name,bit_rate",
        "-show_entries",
        "format=duration,bit_rate",
        "-of",
        "json",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {proc.stderr}")
    data = json.loads(proc.stdout)
    streams = data.get("streams") or []
    if not streams:
        raise RuntimeError("No video stream found")
    st = streams[0]
    w, h = int(st["width"]), int(st["height"])
    fps_num, fps_den = _parse_rational(st.get("avg_frame_rate", "25/1"))
    fmt = data.get("format") or {}
    dur = float(fmt.get("duration", 0) or 0)
    codec_name = st.get("codec_name")
    stream_br = _parse_bit_rate(st.get("bit_rate"))
    format_br = _parse_bit_rate(fmt.get("bit_rate"))
    bit_rate = stream_br or format_br

    acodec, ach = _probe_audio(path, ffprobe_bin)
    return VideoProbe(
        width=w,
        height=h,
        fps_num=fps_num,
        fps_den=fps_den,
        duration_sec=dur,
        audio_codec=acodec,
        audio_channels=ach,
        codec_name=str(codec_name) if codec_name else None,
        bit_rate=bit_rate,
    )


def _parse_bit_rate(value: object) -> int | None:
    if value is None:
        return None
    try:
        br = int(value)
    except (TypeError, ValueError):
        return None
    return br if br > 0 else None


def _probe_audio(path: Path, ffprobe_bin: str) -> tuple[str | None, int]:
    cmd = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=codec_name,channels",
        "-of",
        "json",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return (None, 2)
    data = json.loads(proc.stdout)
    streams = data.get("streams") or []
    if not streams:
        return (None, 2)
    st = streams[0]
    return (st.get("codec_name"), int(st.get("channels", 2)))


def fps_as_filter_fraction(num: int, den: int) -> str:
    return f"{num}/{den}"


def fps_float(num: int, den: int) -> float:
    return float(Fraction(num, den))
