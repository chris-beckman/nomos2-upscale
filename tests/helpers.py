"""Shared helpers for CLI tests (import as `from helpers import …`)."""

from __future__ import annotations

from pathlib import Path


def cli_output(result: object) -> str:
    stdout = getattr(result, "stdout", None) or ""
    stderr = getattr(result, "stderr", None) or ""
    return stdout + stderr


def make_fake_hf_hub_download(tmp_path: Path):
    def _fake_hf(repo_id: str, filename: str, **kwargs: object) -> str:
        del repo_id, kwargs
        dest = tmp_path / Path(filename).name.replace("/", "_")
        dest.write_bytes(b"")
        return str(dest)

    return _fake_hf
