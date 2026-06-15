# Installation

## Choose your path

| OS | Recommended |
|----|-------------|
| **macOS** (Apple Silicon) | Native **pip** + `--device mps` — Docker has no GPU on Mac |
| **Linux** NVIDIA / AMD | **Docker** ([docker.md](docker.md)) or native pip |
| **Windows** (experimental) | **Docker via WSL2** + NVIDIA only — see [Windows (WSL2)](#windows-wsl2-experimental) below |

Native **pip on Windows is not supported** (no tested PyTorch/FFmpeg path). Use WSL2 or a Linux machine.

## Requirements

- Python **3.10+**
- **FFmpeg ≥ 5** (`ffmpeg`, `ffprobe` on `PATH`)
- GPU PyTorch build for practical runtimes (CPU is smoke-only)

## pip (editable)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## PyTorch wheels

Install a build matching your hardware **before** or **instead of** the default PyPI `torch`:

| Platform | Index (example) |
|----------|-----------------|
| macOS (Apple Silicon) | `pip install torch torchvision` (default PyPI wheel includes MPS) |
| NVIDIA CUDA 12.4 | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124` |
| AMD ROCm 6.2 | `pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.2` |
| CPU only | `pip install torch torchvision` (default PyPI) |

See [PyTorch Get Started](https://pytorch.org/get-started/locally/).

## Devices

| `--device` | Behavior |
|------------|----------|
| `auto` | CUDA if available, else MPS, else CPU |
| `cuda` | `torch.cuda` (NVIDIA CUDA **or** AMD ROCm HIP) |
| `mps` | Apple Silicon (Metal); often **fp32** only |
| `cpu` | Slow; CI / smoke |

## macOS (MPS)

```bash
brew install ffmpeg   # or another FFmpeg ≥ 5 build on PATH
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
nomos2-upscale samples/sample_short.mp4 --resolution 1080 --device mps
```

- Install the standard macOS PyTorch wheel from pytorch.org (included in default `pip install torch`).
- Use `--device mps` or `auto`.
- **bf16** is typically unavailable on MPS; the tool falls back to **fp32**.
- **VRAM probe is CUDA-only** — on MPS, set `expert --tile-size` manually if you OOM (try 512–768).
- Tiling and OOM behavior differ from CUDA; expect lower throughput than discrete GPUs.
- Do **not** use `scripts/docker-run.sh` on macOS (no GPU in Docker); use the CLI directly.

## Windows (WSL2, experimental)

**NVIDIA GPU only.** AMD ROCm and native Windows pip are not supported. This path is **best-effort** — not CI-tested.

1. Install [WSL2](https://learn.microsoft.com/en-us/windows/wsl/install) (Ubuntu or similar) and [Docker Desktop](https://www.docker.com/products/docker-desktop/) with WSL integration and GPU support enabled.
2. Install NVIDIA drivers on Windows; confirm `nvidia-smi` works **inside WSL**.
3. Clone the repo in WSL and keep videos on the Linux filesystem (`/home/you/…`), not `C:\…` from Git Bash.
4. Build and run:

```bash
docker build -f docker/Dockerfile.cuda -t nomos2-upscale:cuda .
./scripts/docker-run.sh /home/you/video.mp4 --resolution 1080 -o /home/you/out.mp4
```

`NOMOS2_GPU=auto` selects the CUDA image on WSL (ROCm is unavailable on Windows hosts). More detail: [docker.md](docker.md).

## Hugging Face Hub

```bash
export HF_TOKEN=hf_...   # optional, avoids rate limits
export HF_HOME=~/.cache/huggingface
```

Weights download on first run (MoSR/DAT, FBCNN). Default presets pin a specific Hub **revision** in `src/nomos2_upscale/config.py`; bump those commits intentionally when updating weights.

Store tokens in a local `.env` file if you like — it is gitignored. Do not commit `HF_TOKEN` or other secrets.

## Security and trust

nomos2-upscale is a **local CLI**: you choose input files, output paths, and optional model paths. Treat these like any other command-line tool that runs FFmpeg and loads neural network weights.

| Risk | Guidance |
|------|----------|
| **HF_TOKEN / secrets** | Keep in `.env` or your shell profile; never commit them. |
| **Default weights** | Downloaded from pinned Hugging Face revisions (`Phips/…`, `fofr/comfyui`). Review [NOTICE](../NOTICE) for attribution. |
| **`--model-path` / `--restore-model-path`** | Only load files from sources you trust. Prefer **`.safetensors`** when available. **`.pth`** / **`.pt`** can execute code during load; spandrel restricts pickle for `.pth`, but **`.pt` TorchScript** is still a stronger trust boundary. |
| **Input video** | FFmpeg parses untrusted media like any decoder; avoid running on files you do not trust on sensitive systems. |
| **Docker images** | Docker builds verify the static FFmpeg tarball SHA256. Set `NOMOS2_IMAGE_CUDA` / `NOMOS2_IMAGE_ROCM` only to images you built or trust. |
