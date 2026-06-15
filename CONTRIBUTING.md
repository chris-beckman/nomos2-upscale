# Contributing

Thanks for your interest in nomos2-upscaler.

## Development setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Install a **GPU** PyTorch build matching your hardware ([PyTorch Get Started](https://pytorch.org/get-started/locally/)) before or instead of the default PyPI `torch` wheel.

Requires **FFmpeg ≥ 5** on `PATH` (`ffmpeg`, `ffprobe`).

## Checks

```bash
ruff check src tests
pytest -q -m "not gpu and not slow"
```

GPU integration tests (optional, local):

```bash
pytest -q -m gpu
```

## Pull requests

- Keep changes focused; match existing style (ruff, type hints where helpful).
- Update tests and docs for CLI or behavior changes.
- Note breaking CLI changes in `CHANGELOG.md` under **Removed** or **Changed**.
- Do not commit upscaled sample outputs or large generated artifacts.
- Contributions are accepted under the [Apache License 2.0](LICENSE) unless otherwise agreed in writing.

## Reporting bugs

Use the bug issue template. Include:

- `nomos2-upscale --version` output
- Startup lines (`GPU: …`, `Job: …`)
- If slow: a few lines from `.metrics.jsonl` or the frame-10 `split:` line
- GPU vendor (NVIDIA / AMD / Apple), Docker vs native, input resolution and `--resolution`
