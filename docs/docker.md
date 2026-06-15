# Docker

**Linux and WSL2** — Docker GPU is not available on macOS. On Apple Silicon, use native pip + `--device mps` ([install.md](install.md)).

## Windows (experimental, untested)

**NVIDIA + WSL2 + Docker Desktop** may work. AMD ROCm in Docker is **not** available on Windows.

1. Install [WSL2](https://learn.microsoft.com/en-us/windows/wsl/install), Ubuntu (or similar), and [Docker Desktop](https://www.docker.com/products/docker-desktop/) with WSL integration and **GPU support** enabled.
2. Install NVIDIA drivers on Windows (WSL GPU support) and confirm `nvidia-smi` works **inside WSL**.
3. Clone the repo and keep video files on the **Linux filesystem** (`/home/you/…`), not `C:\…` paths from Git Bash.
4. Build and run from WSL:

```bash
docker build -f docker/Dockerfile.cuda -t nomos2-upscale:cuda .
./scripts/docker-run.sh /home/you/video.mp4 --resolution 1080 -o /home/you/out.mp4
```

`NOMOS2_GPU=auto` picks the CUDA image on WSL even when `nvidia-smi` is missing from PATH (ROCm is unavailable on Windows hosts). Set `NOMOS2_GPU=nvidia` explicitly if needed.

We do not CI-test this path — please report issues with your WSL/Docker/NVIDIA versions.

| Dockerfile | Tag | GPU |
|------------|-----|-----|
| `docker/Dockerfile.cuda` | `nomos2-upscale:cuda` | NVIDIA (`--gpus all`) |
| `docker/Dockerfile.rocm` | `nomos2-upscale:rocm` | AMD (`/dev/kfd`, `/dev/dri`) |

## Build

```bash
docker build -f docker/Dockerfile.cuda -t nomos2-upscale:cuda .
docker build -f docker/Dockerfile.rocm -t nomos2-upscale:rocm .
```

## Run

`scripts/docker-run.sh` picks NVIDIA vs AMD (`NOMOS2_GPU`, default `auto`). Same script as `nomos2-upscale-docker`.

```bash
ln -sf "$(pwd)/scripts/nomos2-upscale-docker" ~/.local/bin/   # optional
./scripts/docker-run.sh /abs/path/in.mp4 --resolution 4k
NOMOS2_GPU=nvidia ./scripts/docker-run.sh /abs/path/in.mp4 --resolution 1080
```

Env: `NOMOS2_IMAGE_CUDA`, `NOMOS2_IMAGE_ROCM`, `HF_HOME` (host cache mount).

## Compose (optional)

```bash
docker compose -f docker/docker-compose.yml --profile cuda build
docker compose -f docker/docker-compose.yml --profile rocm build
```

## Permissions

Root-owned outputs: pass `-o` to a writable path or fix ownership on the bind mount.

## Licensing

Images bundle static FFmpeg from [johnvansickle.com](https://johnvansickle.com/ffmpeg/) (**GPLv3**). The Dockerfile verifies the tarball **SHA256** before install. Python package: **Apache-2.0** — [LICENSE](../LICENSE), [NOTICE](../NOTICE).
