from __future__ import annotations

from pathlib import Path

from nomos2_upscaler.paths import default_output_path, resolution_tag


def test_resolution_tag() -> None:
    assert resolution_tag("1080") == "1080p"
    assert resolution_tag("1440") == "1440p"
    assert resolution_tag("4k") == "4k"


def test_default_output_path_no_collision(tmp_path: Path) -> None:
    inp = tmp_path / "movie.mkv"
    inp.write_bytes(b"")
    out = default_output_path(inp, "1080")
    assert out.name == "movie.nomos2.1080p.mp4"


def test_default_output_path_collision(tmp_path: Path) -> None:
    inp = tmp_path / "movie.mkv"
    inp.write_bytes(b"")
    existing = inp.with_name("movie.nomos2.1080p.mp4")
    existing.write_bytes(b"")
    out = default_output_path(inp, "1080")
    assert out.name == "movie.nomos2.1080p (2).mp4"
