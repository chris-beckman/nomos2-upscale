"""User-facing console copy and ROCm warning filters."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from nomos2_upscaler.run_metrics import FrameMetrics


def suppress_known_rocm_warnings() -> None:
    """PyTorch ROCm wheels may warn about hipBLASLt on RDNA; safe to ignore."""
    warnings.filterwarnings(
        "ignore",
        message=r".*hipBLASLt.*",
        category=UserWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message=r".*[Uu]nsupported architecture.*",
        category=UserWarning,
    )


def format_dtype(dtype: object) -> str:
    return str(dtype).replace("torch.", "")


def format_startup_gpu(
    *,
    device: str,
    dtype: object,
    gpu_name: str,
    vram_mb: float | None,
    preset: str,
    restore: str,
) -> str:
    vram = f", {vram_mb:.0f} MB VRAM" if vram_mb else ""
    stack = f"{preset} + {restore}" if restore != "off" else preset
    name = gpu_name or device
    return f"GPU: {name} ({format_dtype(dtype)}{vram}) | stack: {stack}"


def format_job_geometry(
    *,
    lr_w: int,
    lr_h: int,
    out_w: int,
    out_h: int,
    est_frames: int,
    tile_lr: int,
    pad_lr: int,
) -> str:
    return (
        f"Job: {lr_w}×{lr_h} → {out_w}×{out_h} | ~{est_frames:,} frames | "
        f"tile_lr={tile_lr} overlap={pad_lr}"
    )


def format_calibration_note(
    *,
    restore_path: str,
    sr_path: str,
    tile_lr: int,
    peak_mb: float,
    probe_s: float,
    applied_auto_tile: bool,
) -> str | None:
    if not applied_auto_tile and sr_path == "full" and restore_path == "full":
        return None
    parts = [f"VRAM probe: restore={restore_path}, sr={sr_path}"]
    if applied_auto_tile:
        parts.append(f"auto tile_lr={tile_lr}")
    parts.append(f"peak {peak_mb:.0f} MB ({probe_s:.1f}s)")
    return " | ".join(parts)


def format_pace_line(
    *,
    frames_sampled: int,
    avg_s: float,
    est_frames: int,
    last: FrameMetrics | None,
) -> str:
    proj_h = avg_s * est_frames / 3600.0
    line = f"Pace ({frames_sampled} frames): {avg_s:.2f} s/frame → ~{proj_h:.1f} h total"
    if last is not None:
        line += f" | restore {last.restore_path}"
        if last.restore_path == "tiled":
            line += f"×{last.restore_tiles}"
        line += f", sr {last.sr_path}"
        if last.sr_path == "tiled":
            line += f"×{last.sr_tiles}"
    return line


def pace_advisory(
    *,
    avg_s: float,
    proj_h: float,
    device_is_cuda: bool,
    preset: str,
    restore: str,
    last: FrameMetrics | None,
    max_hours: float | None,
) -> str | None:
    """Return a short actionable note, or None if pace looks normal."""
    if not device_is_cuda:
        if avg_s > 0.5:
            return "Running on CPU — use --device cuda and a ROCm/CUDA PyTorch build."
        return None

    if max_hours is not None and proj_h > max_hours:
        tips = _speed_tips(preset=preset, restore=restore, tiled=True)
        return f"Projected {proj_h:.1f} h exceeds --max-hours {max_hours:g}. {tips}"

    if last is None:
        return None

    sr_tiled_heavy = last.sr_path == "tiled" and last.sr_tiles >= 4
    restore_tiled_heavy = last.restore_path == "tiled" and last.restore_tiles >= 4

    if sr_tiled_heavy or restore_tiled_heavy:
        tips = _speed_tips(preset=preset, restore=restore, tiled=True)
        detail = []
        if restore_tiled_heavy:
            detail.append(f"restore×{last.restore_tiles}")
        if sr_tiled_heavy:
            detail.append(f"sr×{last.sr_tiles}")
        return f"Heavy tiling ({', '.join(detail)}). {tips}"

    # Full-frame dual-model on GPU: ~1–2.5 s/frame for 720p→4k is expected.
    if avg_s > 3.0:
        tips = _speed_tips(preset=preset, restore=restore, tiled=False)
        return f"Unusually slow for full-frame inference. {tips}"

    return None


def quality12h_hint(
    *,
    calibration: object | None,
    preset: str,
    restore: str,
    lr_max_dim: int,
    out_height: int,
) -> str | None:
    """
    Suggest DAT profile only when VRAM probe shows full-frame headroom on a 720p-class→4K job.
    """
    if preset != "mosr" or restore == "off" or calibration is None:
        return None
    if lr_max_dim > 1280 or out_height < 2160:
        return None
    restore_path = getattr(calibration, "restore_path", "")
    sr_path = getattr(calibration, "sr_path", "")
    probe_s = float(getattr(calibration, "probe_wall_s", 99.0))
    if restore_path != "full" or sr_path != "full" or probe_s > 1.2:
        return None
    return (
        "[dim]VRAM headroom: optional --profile quality12h (DAT) for more detail; "
        "expect roughly 1.5–2× slower than MoSR.[/dim]"
    )


def format_stage_split(*, restore_s: float, sr_s: float, encode_s: float, wall_s: float) -> str:
    """One-line breakdown of where time went on the last frame."""
    other = max(0.0, wall_s - restore_s - sr_s - encode_s)
    return (
        f"split: restore {restore_s:.2f}s, sr {sr_s:.2f}s, encode {encode_s:.2f}s, other {other:.2f}s"
    )


def _speed_tips(*, preset: str, restore: str, tiled: bool) -> str:
    hints: list[str] = []
    if preset == "dat":
        hints.append("use --preset mosr")
    if restore != "off":
        hints.append("--restore off")
    if tiled and preset == "mosr" and restore == "off":
        hints.append("lower --resolution")
    if not hints:
        hints.append("try --quality fast or a smaller --tile-size if OOM")
    return "Try: " + ", ".join(hints) + "."
