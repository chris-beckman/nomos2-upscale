from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from nomos2_upscaler.cli import app


@pytest.fixture
def dummy_weights(tmp_path: Path) -> Path:
    p = tmp_path / "weights.safetensors"
    p.write_bytes(b"")
    return p


def test_help_lists_resolution() -> None:
    r = CliRunner().invoke(app, ["--help"])
    assert r.exit_code == 0
    assert "resolution" in (r.stdout or "").lower()


def test_missing_resolution_errors(tmp_path: Path, dummy_weights: Path) -> None:
    vid = tmp_path / "a.mp4"
    vid.write_bytes(b"")
    r = CliRunner().invoke(app, [str(vid), "--dry-run"])
    assert r.exit_code != 0


def test_version() -> None:
    r = CliRunner().invoke(app, ["--version"])
    assert r.exit_code == 0
    assert "1.0.0" in (r.stdout or "")


def test_options_before_input_path(
    tiny_mp4: Path, tmp_path: Path, ffmpeg_ge_5: None
) -> None:
    """Flags before INPUT (e.g. --resolution 4k) must not hit the group parser."""

    def _fake_hf(repo_id: str, filename: str) -> str:
        dest = tmp_path / Path(filename).name.replace("/", "_")
        dest.write_bytes(b"")
        return str(dest)

    with patch("nomos2_upscaler.cli_common.hf_hub_download", side_effect=_fake_hf):
        r = CliRunner().invoke(
            app,
            [
                "--resolution",
                "4k",
                str(tiny_mp4),
                "--dry-run",
            ],
        )
    assert r.exit_code == 0
    assert "dry run" in (r.stdout or "").lower()


def test_options_after_input_path(
    tiny_mp4: Path, dummy_weights: Path, tmp_path: Path, ffmpeg_ge_5: None
) -> None:
    """Flags after INPUT must work (Typer group + subcommands)."""

    def _fake_hf(repo_id: str, filename: str) -> str:
        dest = tmp_path / Path(filename).name.replace("/", "_")
        dest.write_bytes(b"")
        return str(dest)

    with patch("nomos2_upscaler.cli_common.hf_hub_download", side_effect=_fake_hf):
        r = CliRunner().invoke(
            app,
            [
                str(tiny_mp4),
                "--resolution",
                "1080",
                "--dry-run",
            ],
        )
    assert r.exit_code == 0
    assert "dry run" in (r.stdout or "").lower()
    r2 = CliRunner().invoke(
        app,
        [
            "expert",
            str(tiny_mp4),
            "--resolution",
            "1080",
            "--dry-run",
            "--model-path",
            str(dummy_weights),
            "--restore",
            "off",
        ],
    )
    assert r2.exit_code == 0
    assert "dry run" in (r2.stdout or "").lower()


def test_dry_run_success(tiny_mp4: Path, dummy_weights: Path, ffmpeg_ge_5: None) -> None:
    r = CliRunner().invoke(
        app,
        [
            "expert",
            str(tiny_mp4),
            "--resolution",
            "1080",
            "--dry-run",
            "--model-path",
            str(dummy_weights),
            "--restore",
            "off",
        ],
    )
    assert r.exit_code == 0
    out = (r.stdout or "") + (r.stderr or "")
    combined = out.lower()
    assert "ffmpeg" in combined
    assert "dry run" in combined
    assert "temporal: unified" in combined
    assert "yuv420p10le" in combined or "libx264" in combined
    assert "zscale" in combined or "scale=in_color_matrix=bt709" in combined


def test_default_output_in_dry_run(tiny_mp4: Path, dummy_weights: Path, ffmpeg_ge_5: None) -> None:
    r = CliRunner().invoke(
        app,
        [
            "expert",
            str(tiny_mp4),
            "--resolution",
            "1440",
            "--dry-run",
            "--model-path",
            str(dummy_weights),
            "--restore",
            "off",
        ],
    )
    assert r.exit_code == 0
    assert "nomos2.1440p" in (r.stdout or "")


def test_explicit_output_coerced_to_mp4(
    tiny_mp4: Path, tmp_path: Path, dummy_weights: Path, ffmpeg_ge_5: None
) -> None:
    target = tmp_path / "nested" / "render.mkv"
    target.parent.mkdir(parents=True, exist_ok=True)
    r = CliRunner().invoke(
        app,
        [
            "expert",
            str(tiny_mp4),
            "--resolution",
            "1080",
            "--dry-run",
            "--model-path",
            str(dummy_weights),
            "-o",
            str(target),
            "--restore",
            "off",
        ],
    )
    assert r.exit_code == 0
    out = (r.stdout or "") + (r.stderr or "")
    assert "render.mp4" in out
    assert "render.mkv" not in out
