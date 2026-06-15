"""Calibrate subcommand: VRAM / tile probe."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console

from nomos2_upscaler.cli_common import (
    build_config,
    parse_device,
    resolve_restore_weights,
    resolve_weights,
)
from nomos2_upscaler.pipeline import run_upscale


def register_calibrate(app: typer.Typer) -> None:
    @app.command("calibrate", rich_help_panel="Subcommands")
    def calibrate(
        input_path: Annotated[Path, typer.Argument(help="Input video path.")],
        resolution: Annotated[str, typer.Option("--resolution", help="1080, 1440, or 4k.")],
        device: Annotated[str, typer.Option(help="auto, cuda, mps, cpu.")] = "auto",
        profile: Annotated[Optional[str], typer.Option(help="Profile preset.")] = None,
        preset: Annotated[str, typer.Option(help="mosr or dat.")] = "mosr",
        restore: Annotated[str, typer.Option(help="fbcnn or off.")] = "fbcnn",
        model_path: Annotated[Optional[Path], typer.Option(help="Override SR weights.")] = None,
        restore_model_path: Annotated[Optional[Path], typer.Option(help="Override restore weights.")] = None,
        tile_size: Annotated[Optional[int], typer.Option(help="LR tile size for probe.")] = None,
        ffmpeg: Annotated[str, typer.Option(help="ffmpeg binary.")] = "ffmpeg",
        ffprobe: Annotated[str, typer.Option(help="ffprobe binary.")] = "ffprobe",
    ) -> None:
        console = Console(stderr=True)
        cfg = build_config(
            input_path=input_path,
            resolution=resolution,
            output=None,
            profile=profile,
            device=parse_device(device),
            dry_run=False,
            metrics_path=None,
            metrics_every=60,
            preset=preset,
            restore=restore,
            model_path=model_path,
            restore_model_path=restore_model_path,
            tile_size=tile_size,
            calibrate_only=True,
            ffmpeg=ffmpeg,
            ffprobe=ffprobe,
        )
        weights = resolve_weights(preset=cfg.preset, model_path=cfg.model_path)
        restore_weights = resolve_restore_weights(
            restore=cfg.restore,
            restore_model_path=restore_model_path,
        )
        run_upscale(cfg, model_file=weights, restore_model_file=restore_weights, console=console)
