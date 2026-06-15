"""Shared CLI parsing and UpscaleConfig construction."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import typer
from huggingface_hub import hf_hub_download

from nomos2_upscale.config import PRESETS, RESTORE_PRESETS, HfPreset
from nomos2_upscale.paths import default_output_path
from nomos2_upscale.pipeline import UpscaleConfig
from nomos2_upscale.profiles import ProfileOverrides, apply_profile
from nomos2_upscale.restore_detail import parse_restore_detail

DeviceName = Literal["auto", "cpu", "cuda", "mps"]
DtypeName = Literal["auto", "bf16", "fp16", "fp32"]


def parse_resolution(value: str) -> str:
    v = value.strip().lower()
    if v in ("1080", "1080p"):
        return "1080"
    if v in ("1440", "1440p"):
        return "1440"
    if v in ("4k", "2160", "2160p"):
        return "4k"
    raise typer.BadParameter("Expected 1080, 1440, or 4k")


def parse_temporal(value: str) -> str:
    v = value.strip().lower()
    if v in ("unified", "fast", "off"):
        return v
    raise typer.BadParameter("temporal must be unified, fast, or off")


def parse_detail(value: str) -> str:
    v = value.strip().lower()
    if v in ("on", "off"):
        return v
    raise typer.BadParameter("detail must be on or off")


def parse_restore(value: str) -> str:
    v = value.strip().lower()
    if v in ("fbcnn", "off"):
        return v
    raise typer.BadParameter("restore must be fbcnn or off")


def parse_device(value: str) -> DeviceName:
    v = value.strip().lower()
    if v in ("auto", "cpu", "cuda", "mps"):
        return v  # type: ignore[return-value]
    raise typer.BadParameter("device must be auto, cpu, cuda, or mps")


def parse_dtype(value: str) -> DtypeName:
    v = value.strip().lower()
    if v in ("auto", "bf16", "fp16", "fp32"):
        return v  # type: ignore[return-value]
    raise typer.BadParameter("dtype must be auto, bf16, fp16, or fp32")


def dtype_to_flags(dtype: DtypeName) -> tuple[bool, bool, bool]:
    if dtype == "fp16":
        return True, False, False
    if dtype == "bf16":
        return False, True, False
    if dtype == "fp32":
        return False, False, True
    return False, False, False


def download_hf_preset(preset: HfPreset) -> Path:
    return Path(
        hf_hub_download(
            repo_id=preset.repo_id,
            filename=preset.filename,
            revision=preset.revision,
        )
    )


def resolve_weights(
    *,
    preset: str,
    model_path: Path | None,
) -> Path:
    if model_path is not None:
        weights = model_path.expanduser().resolve()
        if not weights.is_file():
            raise typer.BadParameter(f"Model file not found: {weights}")
        return weights
    if preset not in PRESETS:
        raise typer.BadParameter("preset must be dat or mosr")
    hf = PRESETS[preset]
    return download_hf_preset(hf)


def resolve_restore_weights(
    *,
    restore: str,
    restore_model_path: Path | None,
) -> Path | None:
    if restore == "off":
        return None
    if restore_model_path is not None:
        restore_weights = restore_model_path.expanduser().resolve()
        if not restore_weights.is_file():
            raise typer.BadParameter(f"Restore model file not found: {restore_weights}")
        return restore_weights
    rh = RESTORE_PRESETS["fbcnn"]
    return download_hf_preset(rh)


def merge_profile(
    prof: ProfileOverrides,
    *,
    preset: str,
    restore: str,
    quality: str,
    temporal: str,
    clean_source: bool,
    detail_enhance: bool,
) -> tuple[str, str, str, str, bool, bool]:
    return (
        prof.preset or preset,
        prof.restore or restore,
        prof.quality or quality,
        prof.temporal or temporal,
        clean_source or prof.clean_source,
        prof.detail_enhance or detail_enhance,
    )


def build_config(
    *,
    input_path: Path,
    resolution: str,
    output: Path | None,
    profile: str | None,
    device: DeviceName,
    dry_run: bool,
    metrics_path: Path | None,
    metrics_every: int,
    preset: str = "mosr",
    restore: str = "fbcnn",
    quality: str = "balanced",
    compat_h264: bool = False,
    model_path: Path | None = None,
    strict: bool = False,
    output_fps: str | None = None,
    tile_size: int | None = None,
    tile_pad: int | None = None,
    queue_size: int = 6,
    keep_logs: bool = False,
    legacy_709_decode: bool = False,
    deband: bool = False,
    deblock: bool = False,
    clean_source: bool = False,
    eight_bit_encode: bool = False,
    temporal: str = "unified",
    temporal_blend: float = 0.14,
    scene_cut_threshold: float = 0.12,
    detail: str = "off",
    x265_params: str | None = None,
    video_codec: str | None = None,
    crf: int | None = None,
    encoder_preset: str | None = None,
    dtype: DtypeName = "auto",
    benchmark_frames: int | None = None,
    calibrate_only: bool = False,
    skip_vram_probe: bool = False,
    auto_source_cleanup: bool = True,
    restore_detail: str = "light",
    restore_model_path: Path | None = None,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
) -> UpscaleConfig:
    res = parse_resolution(resolution)
    try:
        prof = apply_profile(profile)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e

    preset, restore, quality, temporal, clean_source, detail_enhance = merge_profile(
        prof,
        preset=preset,
        restore=restore,
        quality=quality,
        temporal=temporal,
        clean_source=clean_source,
        detail_enhance=parse_detail(detail) == "on",
    )
    enc_crf = crf if crf is not None else prof.crf
    enc_preset = encoder_preset if encoder_preset is not None else prof.encoder_preset
    enc_x265 = x265_params if x265_params is not None else prof.x265_params
    try:
        rd_mode = parse_restore_detail(prof.restore_detail or restore_detail)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    eff_temporal_blend = (
        temporal_blend if prof.temporal_blend is None else prof.temporal_blend
    )
    eff_auto_cleanup = (
        auto_source_cleanup
        if prof.auto_source_cleanup is None
        else prof.auto_source_cleanup
    )

    if quality not in ("balanced", "fast", "archive"):
        raise typer.BadParameter("quality must be balanced, fast, or archive")
    if preset not in ("dat", "mosr"):
        raise typer.BadParameter("preset must be dat or mosr")
    if benchmark_frames is not None and benchmark_frames < 1:
        raise typer.BadParameter("--benchmark-frames must be >= 1 when set")
    if metrics_every < 1:
        raise typer.BadParameter("--metrics-every must be >= 1")
    if tile_size is not None and tile_size < 64:
        raise typer.BadParameter("--tile-size must be >= 64 when set")
    if not (0.0 <= temporal_blend <= 1.0):
        raise typer.BadParameter("--temporal-blend must be between 0 and 1")

    fp16, bf16, force_fp32 = dtype_to_flags(dtype)

    out = (
        output if output is not None else default_output_path(input_path, res)
    ).expanduser().resolve().with_suffix(".mp4")

    return UpscaleConfig(
        input_path=input_path.expanduser().resolve(),
        output_path=out,
        resolution=res,  # type: ignore[arg-type]
        quality=quality,  # type: ignore[arg-type]
        device=device,
        compat_h264=compat_h264,
        dry_run=dry_run,
        model_path=model_path,
        preset=preset,  # type: ignore[arg-type]
        strict=strict,
        output_fps=output_fps,
        tile_size=tile_size,
        tile_pad=tile_pad,
        auto_tile_size=tile_size is None,
        queue_size=queue_size,
        keep_logs=keep_logs,
        video_codec=video_codec,
        crf=enc_crf,
        encoder_preset=enc_preset,
        fp16=fp16,
        bf16=bf16,
        force_fp32=force_fp32,
        ffmpeg=ffmpeg,
        ffprobe=ffprobe,
        legacy_709_decode=legacy_709_decode,
        deband=deband,
        deblock=deblock,
        clean_source=clean_source,
        eight_bit_encode=eight_bit_encode,
        temporal=parse_temporal(temporal),  # type: ignore[arg-type]
        temporal_blend=eff_temporal_blend,
        scene_cut_threshold=scene_cut_threshold,
        benchmark_frames=benchmark_frames,
        detail_enhance=detail_enhance,
        x265_params=enc_x265,
        restore=parse_restore(restore),  # type: ignore[arg-type]
        restore_model_path=restore_model_path,
        metrics_log=metrics_path,
        metrics_every=metrics_every,
        calibrate_only=calibrate_only,
        skip_vram_probe=skip_vram_probe,
        auto_source_cleanup=eff_auto_cleanup,
        restore_detail=rd_mode,
    )
