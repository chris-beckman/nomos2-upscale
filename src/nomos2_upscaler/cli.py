"""Typer CLI entrypoint."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Optional

import typer
from huggingface_hub import hf_hub_download
from rich.console import Console

from nomos2_upscaler.config import PRESETS, RESTORE_PRESETS
from nomos2_upscaler.messages import suppress_known_rocm_warnings
from nomos2_upscaler.paths import default_output_path
from nomos2_upscaler.pipeline import DEFAULT_LR_TILE_SIZE, UpscaleConfig, run_upscale

suppress_known_rocm_warnings()

app = typer.Typer(
    name="nomos2-upscale",
    add_completion=False,
    rich_markup_mode="rich",
    help="Upscale video with Nomos2 (4×) and sensible encode defaults.",
    epilog="Escape hatches: --fp32, --preset dat, --quality fast|archive, --legacy-709-decode, --eight-bit-encode, "
    "--temporal unified|fast|off, --detail on (sharper edges), --preset mosr (faster), --restore off (clean masters), "
    "--x265-params (see README). "
    "Deprecated: --no-temporal-blend; use --temporal off.",
)


def _parse_resolution(value: str) -> str:
    v = value.strip().lower()
    if v in ("1080", "1080p"):
        return "1080"
    if v in ("1440", "1440p"):
        return "1440"
    if v in ("4k", "2160", "2160p"):
        return "4k"
    raise typer.BadParameter("Expected 1080, 1440, or 4k")


def _parse_temporal(value: str) -> str:
    v = value.strip().lower()
    if v in ("unified", "fast", "off"):
        return v
    raise typer.BadParameter("temporal must be unified, fast, or off")


def _parse_detail(value: str) -> str:
    v = value.strip().lower()
    if v in ("on", "off"):
        return v
    raise typer.BadParameter("detail must be on or off")


def _parse_restore(value: str) -> str:
    v = value.strip().lower()
    if v in ("fbcnn", "off"):
        return v
    raise typer.BadParameter("restore must be fbcnn or off")


@app.command()
def main(
    input_path: Annotated[Path, typer.Argument(help="Input video path (any format FFmpeg reads).")],
    resolution: Annotated[
        str,
        typer.Option("--resolution", help="Target max height after 4× SR: 1080, 1440, or 4k (2160)."),
    ],
    output: Annotated[
        Optional[Path],
        typer.Option(
            "-o",
            "--output",
            help="Output path (always .mp4 container; default next to input as stem.nomos2.<tag>.mp4).",
        ),
    ] = None,
    quality: Annotated[str, typer.Option(help="Encode ladder: balanced (default), fast, archive.")] = "balanced",
    compat_h264: Annotated[bool, typer.Option(help="Force H.264 instead of HEVC.")] = False,
    dry_run: Annotated[bool, typer.Option(help="Print ffmpeg commands and exit.")] = False,
    model_path: Annotated[
        Optional[Path],
        typer.Option(help="Override model weights (.pth / .safetensors)."),
    ] = None,
    preset: Annotated[
        str,
        typer.Option(help="Built-in HF preset when --model-path is omitted: mosr (default), dat (slower, sharper)."),
    ] = "mosr",
    profile: Annotated[
        Optional[str],
        typer.Option(
            help="Pipeline profile: 'compressed' (dat+clean-source), 'quality12h' (dat+fbcnn, max detail, slower).",
        ),
    ] = None,
    restore: Annotated[
        str,
        typer.Option(help="Pre-SR compression cleanup: fbcnn (default) or off for clean masters."),
    ] = "fbcnn",
    no_restore: Annotated[
        bool,
        typer.Option(help="Skip FBCNN pre-restore (same as --restore off)."),
    ] = False,
    restore_model_path: Annotated[
        Optional[Path],
        typer.Option(help="Override pre-restore weights (spandrel Restoration 1×, e.g. FBCNN)."),
    ] = None,
    strict: Annotated[bool, typer.Option(help="With --model-path, error if model is not SR.")] = False,
    output_fps: Annotated[
        Optional[str],
        typer.Option(help="CFR override, e.g. 24000/1001 or 25."),
    ] = None,
    tile_size: Annotated[
        Optional[int],
        typer.Option(
            help=f"LR tile size for VRAM tiling; omit for auto (default cap {DEFAULT_LR_TILE_SIZE} after VRAM probe).",
        ),
    ] = None,
    tile_pad: Annotated[
        Optional[int],
        typer.Option(help="LR overlap padding between tiles (default 48; 32 on 720p-class sources)."),
    ] = None,
    queue_size: Annotated[int, typer.Option(help="Decode→SR bounded queue depth.")] = 6,
    keep_logs: Annotated[bool, typer.Option(help="Keep full ffmpeg stderr log beside output.")] = False,
    legacy_709_decode: Annotated[
        bool,
        typer.Option(help="Use legacy scale filter for 709 TV→PC (skip zscale)."),
    ] = False,
    deband: Annotated[
        bool,
        typer.Option(
            help="Light gradfun deband on decode (source gradient banding from heavy compression).",
        ),
    ] = False,
    deblock: Annotated[
        bool,
        typer.Option(
            help="Light weak deblock on decode (source DCT block edges before SR).",
        ),
    ] = False,
    clean_source: Annotated[
        bool,
        typer.Option(
            help="Enable --deband and --deblock for heavily compressed sources (banding + blockiness).",
        ),
    ] = False,
    eight_bit_encode: Annotated[
        bool,
        typer.Option(help="Force 8-bit 4:2:0 output (disable 10-bit HEVC)."),
    ] = False,
    no_temporal_blend: Annotated[
        bool,
        typer.Option(help="[Deprecated] Same as --temporal off; prefer --temporal unified|fast|off."),
    ] = False,
    temporal: Annotated[
        str,
        typer.Option(help="Temporal fusion after SR: unified (default), fast (simple blend), off."),
    ] = "unified",
    temporal_blend: Annotated[
        float,
        typer.Option(help="Temporal blend strength when temporal is unified or fast (0–1)."),
    ] = 0.14,
    scene_cut_threshold: Annotated[
        float,
        typer.Option(help="Mean abs HR difference above which temporal fusion is skipped (scene cut)."),
    ] = 0.12,
    detail: Annotated[
        str,
        typer.Option(help="Post-SR edge-gated detail: off (default, softer) or on for extra bite."),
    ] = "off",
    no_detail_enhance: Annotated[
        bool,
        typer.Option(help="Disable mild detail recovery (same as --detail off)."),
    ] = False,
    x265_params: Annotated[
        Optional[str],
        typer.Option(
            help="Override libx265 -x265-params string; empty '' disables ladder tuning for libx265.",
        ),
    ] = None,
    video_codec: Annotated[
        Optional[str],
        typer.Option(help="Override video codec (libx264 or libx265)."),
    ] = None,
    crf: Annotated[Optional[int], typer.Option(help="Override encoder CRF.")] = None,
    encoder_preset: Annotated[
        Optional[str],
        typer.Option(help="Override libx264/libx265 preset string."),
    ] = None,
    fp16: Annotated[bool, typer.Option(help="Run model in fp16 (may be unstable on some models).")] = False,
    bf16: Annotated[bool, typer.Option(help="Force bf16 on GPU (default is bf16 when supported).")] = False,
    fp32: Annotated[bool, typer.Option(help="Force float32 on GPU (slower; use if you see bf16 artifacts).")] = False,
    device: Annotated[str, typer.Option(help="Inference device: auto, cpu, cuda.")] = "auto",
    benchmark_frames: Annotated[
        Optional[int],
        typer.Option(
            help="Log wall-clock seconds for each of the first N frames (stderr); uses cuda synchronize when on GPU.",
        ),
    ] = None,
    metrics: Annotated[
        bool,
        typer.Option(help="Write {output_stem}.metrics.jsonl beside the output video."),
    ] = False,
    metrics_log: Annotated[
        Optional[Path],
        typer.Option(help="Append structured JSONL metrics to this path."),
    ] = None,
    metrics_every: Annotated[
        int,
        typer.Option(help="Log every N frames to JSONL after the first 30 (always dense early)."),
    ] = 60,
    calibrate_only: Annotated[
        bool,
        typer.Option(help="Run VRAM/tile probes on loaded models and exit (prints JSON)."),
    ] = False,
    max_hours: Annotated[
        Optional[float],
        typer.Option(help="Warn after frame 10 if projected runtime exceeds this many hours."),
    ] = None,
    ffmpeg: Annotated[str, typer.Option(help="ffmpeg binary path.")] = "ffmpeg",
    ffprobe: Annotated[str, typer.Option(help="ffprobe binary path.")] = "ffprobe",
) -> None:
    console = Console(stderr=True)
    res = _parse_resolution(resolution)
    if quality not in ("balanced", "fast", "archive"):
        raise typer.BadParameter("quality must be balanced, fast, or archive")
    if preset not in ("dat", "mosr"):
        raise typer.BadParameter("preset must be dat or mosr")
    rmode = _parse_restore(restore)
    if no_restore:
        rmode = "off"
    if profile is not None:
        prof = profile.strip().lower()
        if prof == "compressed":
            preset = "dat"
            clean_source = True
        elif prof == "quality12h":
            preset = "dat"
        else:
            raise typer.BadParameter("profile must be 'compressed' or 'quality12h' when set")
    if device not in ("auto", "cpu", "cuda"):
        raise typer.BadParameter("device must be auto, cpu, or cuda")
    if benchmark_frames is not None and benchmark_frames < 1:
        raise typer.BadParameter("--benchmark-frames must be >= 1 when set")
    if metrics_every < 1:
        raise typer.BadParameter("--metrics-every must be >= 1")
    if max_hours is not None and max_hours <= 0:
        raise typer.BadParameter("--max-hours must be positive when set")
    if tile_size is not None and tile_size < 64:
        raise typer.BadParameter("--tile-size must be >= 64 when set")
    if fp32 and (fp16 or bf16):
        raise typer.BadParameter("--fp32 cannot be combined with --fp16 or --bf16")

    tmode = _parse_temporal(temporal)
    dmode = _parse_detail(detail)
    if not (0.0 <= temporal_blend <= 1.0):
        raise typer.BadParameter("--temporal-blend must be between 0 and 1")
    detail_enhance = not no_detail_enhance and dmode == "on"

    out = (output if output is not None else default_output_path(input_path, res)).expanduser().resolve().with_suffix(
        ".mp4"
    )
    metrics_path: Path | None = None
    if metrics_log is not None:
        metrics_path = metrics_log.expanduser().resolve()
    elif metrics:
        metrics_path = out.with_suffix(".metrics.jsonl")

    if model_path is not None:
        weights = model_path.expanduser().resolve()
        if not weights.is_file():
            raise typer.BadParameter(f"Model file not found: {weights}")
    else:
        hf = PRESETS[preset]
        weights = Path(hf_hub_download(repo_id=hf.repo_id, filename=hf.filename))

    restore_weights: Path | None = None
    if rmode != "off":
        if restore_model_path is not None:
            restore_weights = restore_model_path.expanduser().resolve()
            if not restore_weights.is_file():
                raise typer.BadParameter(f"Restore model file not found: {restore_weights}")
        else:
            rh = RESTORE_PRESETS["fbcnn"]
            restore_weights = Path(hf_hub_download(repo_id=rh.repo_id, filename=rh.filename))

    cfg = UpscaleConfig(
        input_path=input_path.expanduser().resolve(),
        output_path=out,
        resolution=res,  # type: ignore[arg-type]
        quality=quality,  # type: ignore[arg-type]
        device=device,  # type: ignore[arg-type]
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
        crf=crf,
        encoder_preset=encoder_preset,
        fp16=fp16,
        bf16=bf16,
        force_fp32=fp32,
        ffmpeg=ffmpeg,
        ffprobe=ffprobe,
        legacy_709_decode=legacy_709_decode,
        deband=deband,
        deblock=deblock,
        clean_source=clean_source,
        eight_bit_encode=eight_bit_encode,
        no_temporal_blend=no_temporal_blend,
        temporal=tmode,  # type: ignore[arg-type]
        temporal_blend=temporal_blend,
        scene_cut_threshold=scene_cut_threshold,
        benchmark_frames=benchmark_frames,
        detail_enhance=detail_enhance,
        x265_params=x265_params,
        restore=rmode,  # type: ignore[arg-type]
        restore_model_path=restore_model_path,
        metrics_log=metrics_path,
        metrics_every=metrics_every,
        calibrate_only=calibrate_only,
        max_hours=max_hours,
    )
    run_upscale(cfg, model_file=weights, restore_model_file=restore_weights, console=console)
    if not dry_run:
        console.print(f"[green]Done.[/green] Wrote {cfg.output_path}")
