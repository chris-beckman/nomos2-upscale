"""Expert subcommand: tuning flags."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console

from nomos2_upscaler.cli_common import (
    build_config,
    parse_device,
    parse_dtype,
    resolve_restore_weights,
    resolve_weights,
)
from nomos2_upscaler.pipeline import DEFAULT_LR_TILE_SIZE, run_upscale


def register_expert(app: typer.Typer) -> None:
    @app.command("expert", rich_help_panel="Subcommands")
    def expert(
        input_path: Annotated[Path, typer.Argument(help="Input video path.")],
        resolution: Annotated[str, typer.Option("--resolution", help="1080, 1440, or 4k.")],
        output: Annotated[Optional[Path], typer.Option("-o", "--output")] = None,
        profile: Annotated[Optional[str], typer.Option(help="Profile override.")] = None,
        device: Annotated[str, typer.Option(help="auto, cuda, mps, cpu.")] = "auto",
        dry_run: Annotated[bool, typer.Option(help="Print commands and exit.")] = False,
        quality: Annotated[str, typer.Option(help="balanced, fast, archive.")] = "balanced",
        compat_h264: Annotated[bool, typer.Option(help="Force H.264.")] = False,
        model_path: Annotated[Optional[Path], typer.Option(help="Override SR weights.")] = None,
        preset: Annotated[str, typer.Option(help="mosr or dat.")] = "mosr",
        restore: Annotated[str, typer.Option(help="fbcnn or off.")] = "fbcnn",
        restore_model_path: Annotated[Optional[Path], typer.Option(help="Override restore weights.")] = None,
        strict: Annotated[bool, typer.Option(help="Error if custom model is not SR.")] = False,
        output_fps: Annotated[Optional[str], typer.Option(help="CFR override.")] = None,
        tile_size: Annotated[
            Optional[int],
            typer.Option(help=f"LR tile size; omit for auto (cap {DEFAULT_LR_TILE_SIZE})."),
        ] = None,
        tile_pad: Annotated[Optional[int], typer.Option(help="LR tile overlap.")] = None,
        queue_size: Annotated[int, typer.Option(help="Decode→SR queue depth.")] = 6,
        keep_logs: Annotated[bool, typer.Option(help="Keep ffmpeg stderr log.")] = False,
        legacy_709_decode: Annotated[bool, typer.Option(help="Use scale instead of zscale.")] = False,
        deband: Annotated[bool, typer.Option(help="Light gradfun deband on decode.")] = False,
        deblock: Annotated[bool, typer.Option(help="Light deblock on decode.")] = False,
        clean_source: Annotated[bool, typer.Option(help="Enable deband+deblock for heavy compression.")] = False,
        no_auto_source_cleanup: Annotated[
            bool,
            typer.Option(
                "--no-auto-source-cleanup",
                help="Disable bitrate-based deband/deblock detection from ffprobe.",
            ),
        ] = False,
        eight_bit_encode: Annotated[bool, typer.Option(help="Force 8-bit output.")] = False,
        temporal: Annotated[str, typer.Option(help="unified, fast, off.")] = "unified",
        temporal_blend: Annotated[float, typer.Option(help="Blend strength 0–1.")] = 0.14,
        scene_cut_threshold: Annotated[float, typer.Option(help="Scene-cut gate.")] = 0.12,
        detail: Annotated[str, typer.Option(help="Post-SR detail: on or off.")] = "off",
        restore_detail: Annotated[
            str,
            typer.Option(help="Pre-SR detail after FBCNN: off, light, or default."),
        ] = "light",
        x265_params: Annotated[Optional[str], typer.Option(help="libx265 -x265-params override.")] = None,
        video_codec: Annotated[Optional[str], typer.Option(help="libx264 or libx265.")] = None,
        crf: Annotated[Optional[int], typer.Option(help="Encoder CRF.")] = None,
        encoder_preset: Annotated[Optional[str], typer.Option(help="x264/x265 preset.")] = None,
        dtype: Annotated[str, typer.Option(help="auto, bf16, fp16, fp32.")] = "auto",
        benchmark_frames: Annotated[Optional[int], typer.Option(help="Log first N frame timings.")] = None,
        skip_vram_probe: Annotated[
            bool,
            typer.Option("--skip-vram-probe", help="Skip pre-run VRAM/tile probe."),
        ] = False,
        metrics: Annotated[
            Optional[Path],
            typer.Option(
                "--metrics",
                help="Write JSONL metrics (optional path; default: output.metrics.jsonl).",
            ),
        ] = None,
        metrics_every: Annotated[int, typer.Option(help="Log every N frames after warmup.")] = 60,
        ffmpeg: Annotated[str, typer.Option(help="ffmpeg binary.")] = "ffmpeg",
        ffprobe: Annotated[str, typer.Option(help="ffprobe binary.")] = "ffprobe",
    ) -> None:
        console = Console(stderr=True)
        cfg = build_config(
            input_path=input_path,
            resolution=resolution,
            output=output,
            profile=profile,
            device=parse_device(device),
            dry_run=dry_run,
            metrics_path=metrics.expanduser().resolve() if metrics is not None else None,
            metrics_every=metrics_every,
            preset=preset,
            restore=restore,
            quality=quality,
            compat_h264=compat_h264,
            model_path=model_path,
            strict=strict,
            output_fps=output_fps,
            tile_size=tile_size,
            tile_pad=tile_pad,
            queue_size=queue_size,
            keep_logs=keep_logs,
            legacy_709_decode=legacy_709_decode,
            deband=deband,
            deblock=deblock,
            clean_source=clean_source,
            auto_source_cleanup=not no_auto_source_cleanup,
            eight_bit_encode=eight_bit_encode,
            temporal=temporal,
            temporal_blend=temporal_blend,
            scene_cut_threshold=scene_cut_threshold,
            detail=detail,
            restore_detail=restore_detail,
            x265_params=x265_params,
            video_codec=video_codec,
            crf=crf,
            encoder_preset=encoder_preset,
            dtype=parse_dtype(dtype),
            benchmark_frames=benchmark_frames,
            skip_vram_probe=skip_vram_probe,
            restore_model_path=restore_model_path,
            ffmpeg=ffmpeg,
            ffprobe=ffprobe,
        )
        weights = resolve_weights(preset=cfg.preset, model_path=cfg.model_path)
        restore_weights = resolve_restore_weights(
            restore=cfg.restore,
            restore_model_path=restore_model_path,
        )
        run_upscale(cfg, model_file=weights, restore_model_file=restore_weights, console=console)
        if not dry_run:
            console.print(f"[green]Done.[/green] Wrote {cfg.output_path}")
