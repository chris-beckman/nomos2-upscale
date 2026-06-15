# nomos2-upscale

This project is intended to provide an open source option for quality AI upscaling. It is intended for improving real-world video using accessible GPU hardware. It aims to avoid oversharpening and overprocessing.

GPU-accelerated **per-frame** video super-resolution using [Nomos2](https://huggingface.co/Phips) checkpoints (MoSR / DAT) via [spandrel](https://github.com/chaiNNer-org/spandrel), FFmpeg decode/encode, and HEVC-first delivery defaults.

Independent project; not affiliated with Philip Hofmann (Phips) or [neosr](https://github.com/muslll/neosr).

## Platforms

| Platform | Install | GPU |
|----------|---------|-----|
| **macOS** (Apple Silicon) | `pip install -e .` | `--device mps` or `auto` |
| **Linux** (NVIDIA / AMD) | pip or Docker | `--device cuda` or Docker |
| **Windows** (experimental) | Docker via **WSL2** | NVIDIA only — see [docs/docker.md](docs/docker.md) |

Docker GPU is **not available on macOS**. On Apple Silicon, use native pip + MPS ([docs/install.md](docs/install.md)). Windows native pip is unsupported; WSL2 + Docker Desktop + NVIDIA is best-effort and untested in CI.

## Quickstart

**macOS / native pip:**

```bash
pip install -e .
nomos2-upscale /path/to/video.mp4 --resolution 4k
```

**Linux Docker** (NVIDIA or AMD — auto-detected):

```bash
docker build -f docker/Dockerfile.cuda -t nomos2-upscale:cuda .
docker build -f docker/Dockerfile.rocm -t nomos2-upscale:rocm .
./scripts/docker-run.sh /path/to/in.mp4 --resolution 4k
```

Output defaults to `{stem}.nomos2.4k.mp4` beside the input. Requires **FFmpeg ≥ 5** on `PATH`.

## Defaults (profile `default`)

- **MoSR** SR + **FBCNN** pre-restore, temporal **unified** (blend 0.14), post-SR detail **off**
- **bf16** on GPU when supported; **fp32** on CPU / MPS
- **libx265** when available; 4K balanced encode uses x265 **medium**

## CLI surface

| Command | Purpose |
|---------|---------|
| `nomos2-upscale INPUT --resolution …` | Minimal flags: `-o`, `--profile`, `--device`, `--dry-run`, `--metrics` |
| `nomos2-upscale expert INPUT …` | Preset, restore, temporal, tiling, encode, `--dtype`, benchmarks |
| `nomos2-upscale calibrate INPUT …` | VRAM / tile probe (JSON) |

**Profiles:** `default`, `fast`, `soft`, `quality`, `compressed`, `clean` — see [docs/cli.md](docs/cli.md).

```bash
nomos2-upscale --version
nomos2-upscale video.mp4 --resolution 1080 --profile fast
nomos2-upscale expert video.mp4 --resolution 4k --preset dat --restore off --dtype fp32
```

## Documentation

- [Install (pip, PyTorch CUDA/ROCm/MPS)](docs/install.md)
- [Docker](docs/docker.md)
- [CLI reference](docs/cli.md)
- [Performance & metrics](docs/performance.md)
- [Troubleshooting](docs/troubleshooting.md)
- [Resume/checkpoint design](docs/design-resume.md) (planned)

Weights download on first run; set `HF_TOKEN` / `HF_HOME` per [docs/install.md](docs/install.md).

## Architecture

```mermaid
flowchart LR
  decode[FFmpeg decode] --> restore[FBCNN optional]
  restore --> sr[Nomos2 4x SR]
  sr --> temporal[Temporal fuse]
  temporal --> encode[FFmpeg encode]
  encode --> mux[Mux audio]
```

## Samples

Short clip and smoke notes: [samples/README.md](samples/README.md).

## License

**nomos2-upscale** source code is licensed under the [Apache License 2.0](LICENSE).

Model weights (Nomos2, FBCNN), FFmpeg binaries in Docker images, and other
third-party components are **not** covered by that license — see [NOTICE](NOTICE)
for attribution and separate terms.
