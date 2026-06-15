# Troubleshooting

| Issue | What to try |
|-------|-------------|
| **CPU inference** warning | Install GPU PyTorch; `--device cuda` or `mps` |
| **OOM / heavy tiling** | `nomos2-upscale calibrate …`; lower `--tile-size`; `--profile fast` or `--restore off` |
| **hipBLASLt** warning (AMD) | Benign on many RDNA cards; suppressed on ROCm builds only |
| **HEVC won't play** | `--compat-h264` or `--eight-bit-encode` |
| **Docker output root-owned** | `-o` to a user-writable path |
| **No progress bar / ETA** | Use `./scripts/docker-run.sh` (adds `-t` when stderr is a TTY). Plain status every 60 frames otherwise. Rebuild image after code changes. |
| **Stuck after “VRAM probe”** | GPU warmup + probe run without a bar (often 1–3 min; first ROCm run can be 10+ min). Look for `GPU warmup…` / `VRAM probe:` lines. `expert --skip-vram-probe` or `--tile-size 1024` to skip. |
| **Oversharpening / moiré** (old film) | `--profile soft` or `expert --restore off --restore-detail off --no-auto-source-cleanup`. Keep `--detail off`. |
| **HF download slow / 429** | `export HF_TOKEN=…` |
| **MPS slow / OOM** | `expert --dtype fp32`; smaller `--resolution`; lower `--tile-size` (512–768) — no VRAM probe on MPS |
| **Docker on macOS** | Not supported (no GPU). Use native pip + `--device mps` — see [install.md](install.md) |
| **Docker on Windows** | Use **WSL2** + Docker Desktop + **NVIDIA** only. Run from WSL with `/home/…` paths. `NOMOS2_GPU=auto` forces CUDA image. AMD/ROCm and native Windows pip unsupported — see [docker.md](docker.md) |

## Verify install

```bash
nomos2-upscale --version
ffmpeg -version   # must be ≥ 5
python -c "import torch; print(torch.cuda.is_available(), getattr(torch.backends.mps,'is_available',lambda:False)())"
```

## Report bugs

Include `--version`, startup GPU line, frame-10 pace/split, and a metrics JSONL snippet. See [CONTRIBUTING.md](../CONTRIBUTING.md).
