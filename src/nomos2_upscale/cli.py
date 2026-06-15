"""Typer CLI: default upscale, expert tuning, calibrate."""

from __future__ import annotations

import importlib.metadata
from pathlib import Path
from typing import Annotated, Optional

import click
import typer
from rich.console import Console
from typer.core import TyperGroup

from nomos2_upscale.cli_calibrate import register_calibrate
from nomos2_upscale.cli_common import (
    build_config,
    parse_device,
    resolve_restore_weights,
    resolve_weights,
)
from nomos2_upscale.cli_expert import register_expert
from nomos2_upscale.messages import suppress_known_rocm_warnings
from nomos2_upscale.pipeline import run_upscale

suppress_known_rocm_warnings()

_NAMED_SUBCOMMANDS = frozenset({"expert", "calibrate"})


class Nomos2Group(TyperGroup):
    """Allow flags before or after INPUT by routing argv to the upscale subcommand."""

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        if not args:
            if self.no_args_is_help and not ctx.resilient_parsing:
                raise click.NoArgsIsHelpError(ctx)
            ctx._protected_args = []
            ctx.args = []
            return []
        if args[0] in _NAMED_SUBCOMMANDS:
            return super().parse_args(ctx, args)
        ctx._protected_args = ["upscale"]
        ctx.args = list(args)
        return ctx.args

    def resolve_command(
        self, ctx: click.Context, args: list[str]
    ) -> tuple[str | None, click.Command | None, list[str]]:
        if args and args[0] in _NAMED_SUBCOMMANDS:
            return super().resolve_command(ctx, args)
        if args and args[0] == "upscale":
            return super().resolve_command(ctx, args)
        if "upscale" in self.commands:
            return "upscale", self.commands["upscale"], args
        return super().resolve_command(ctx, args)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(importlib.metadata.version("nomos2-upscale"))
        raise typer.Exit()


app = typer.Typer(
    name="nomos2-upscale",
    cls=Nomos2Group,
    add_completion=False,
    rich_markup_mode="rich",
    no_args_is_help=True,
    help="GPU-accelerated video super-resolution using Nomos2 (4×) and FFmpeg.",
    epilog="Examples:\n  nomos2-upscale video.mp4 --resolution 4k\n  nomos2-upscale expert video.mp4 --resolution 4k --preset dat",
)


@app.command(
    "upscale",
    help="Upscale INPUT (default when you pass a video path as the first argument).",
    rich_help_panel="Main",
)
def upscale(
    input_path: Annotated[
        Path,
        typer.Argument(help="Input video path (any format FFmpeg reads)."),
    ],
    resolution: Annotated[
        str,
        typer.Option("--resolution", help="Target max height after 4× SR: 1080, 1440, or 4k."),
    ],
    output: Annotated[
        Optional[Path],
        typer.Option("-o", "--output", help="Output .mp4 path (default beside input)."),
    ] = None,
    profile: Annotated[
        Optional[str],
        typer.Option(
            help="Profile: default, fast, soft, quality, compressed, clean.",
        ),
    ] = None,
    device: Annotated[str, typer.Option(help="Device: auto, cuda, mps, cpu.")] = "auto",
    dry_run: Annotated[bool, typer.Option(help="Print ffmpeg commands and exit.")] = False,
    metrics: Annotated[
        bool,
        typer.Option("--metrics", help="Write {output_stem}.metrics.jsonl beside output."),
    ] = False,
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version_callback, is_eager=True),
    ] = False,
) -> None:
    console = Console(stderr=True)
    cfg = build_config(
        input_path=input_path,
        resolution=resolution,
        output=output,
        profile=profile,
        device=parse_device(device),
        dry_run=dry_run,
        metrics_path=None,
        metrics_every=60,
    )
    if metrics:
        cfg.metrics_log = cfg.output_path.with_suffix(".metrics.jsonl")
    weights = resolve_weights(preset=cfg.preset, model_path=cfg.model_path)
    restore_weights = resolve_restore_weights(
        restore=cfg.restore,
        restore_model_path=cfg.restore_model_path,
    )
    run_upscale(cfg, model_file=weights, restore_model_file=restore_weights, console=console)
    if not dry_run:
        console.print(f"[green]Done.[/green] Wrote {cfg.output_path}")


register_expert(app)
register_calibrate(app)
