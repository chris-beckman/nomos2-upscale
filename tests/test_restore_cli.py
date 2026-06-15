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


def test_parse_restore_off_in_dry_run(tiny_mp4: Path, dummy_weights: Path, ffmpeg_ge_5: None) -> None:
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
    assert "pre-restore: off" in (r.stdout or "").lower()


def test_dry_run_default_restore_mocked(
    tiny_mp4: Path,
    dummy_weights: Path,
    tmp_path: Path,
    ffmpeg_ge_5: None,
) -> None:
    def _fake_hf(repo_id: str, filename: str) -> str:
        dest = tmp_path / Path(filename).name.replace("/", "_")
        dest.write_bytes(b"")
        return str(dest)

    with patch("nomos2_upscaler.cli_common.hf_hub_download", side_effect=_fake_hf):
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
            ],
        )
    assert r.exit_code == 0
    out = (r.stdout or "").lower()
    assert "pre-restore" in out


def test_profile_compressed_dry_run(
    tiny_mp4: Path,
    dummy_weights: Path,
    tmp_path: Path,
    ffmpeg_ge_5: None,
) -> None:
    def _fake_hf(repo_id: str, filename: str) -> str:
        dest = tmp_path / Path(filename).name.replace("/", "_")
        dest.write_bytes(b"")
        return str(dest)

    with patch("nomos2_upscaler.cli_common.hf_hub_download", side_effect=_fake_hf):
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
                "--profile",
                "compressed",
            ],
        )
    assert r.exit_code == 0
    combined = (r.stdout or "") + (r.stderr or "")
    assert "deblock" in combined.lower() or "gradfun" in combined.lower()


def test_profile_quality_dry_run(
    tiny_mp4: Path,
    dummy_weights: Path,
    tmp_path: Path,
    ffmpeg_ge_5: None,
) -> None:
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
                "4k",
                "--dry-run",
                "--profile",
                "quality",
            ],
        )
    assert r.exit_code == 0
    out = (r.stdout or "") + (r.stderr or "")
    assert "mosr" in out.lower() or "SR model" in out
    assert "-crf" in out and "18" in out
