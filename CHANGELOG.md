# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Open-source layout: `LICENSE`, `NOTICE`, `CONTRIBUTING`, split docs under `docs/`.
- NVIDIA CUDA Docker image (`docker/Dockerfile.cuda`) and unified `scripts/docker-run.sh`.
- macOS / Apple Silicon support via `--device mps` (with documented limits).
- CLI subcommands: default upscale, `expert` (tuning flags), `calibrate` (VRAM probe).
- Profiles: `default`, `fast`, `soft`, `quality`, `compressed`, `clean`.
- `nomos2-upscale --version`.
- **Auto source cleanup:** bitrate/codec heuristic for deband/deblock (`expert --no-auto-source-cleanup` to disable).
- **`--restore-detail`** `off` | `light` | `default` on expert; default stack uses **light** (0.30).
- Sample clip: CC BY 3.0 *Big Buck Bunny* excerpt (see `samples/README.md`).

### Changed

- Project renamed **nomos2-upscaler → nomos2-upscale** (PyPI package, Docker tags, Python module `nomos2_upscale`).
- Project license **MIT → Apache License 2.0**; expanded [NOTICE](NOTICE).
- **`--profile quality`:** MoSR+FBCNN + archival encode (CRF 18, slow x265); DAT removed from profiles (`expert --preset dat` only).
- **`--profile compressed`:** MoSR+FBCNN (was DAT) plus deband/deblock.
- README is a short landing page; install/docker/cli/performance docs moved to `docs/`.
- GPU VRAM helpers renamed to `gpu_*` (was `cuda_*` in metrics).
- 4K balanced encode uses x265 `medium` preset (was `slow`).

### Removed

- **`quality-lite`** profile (was DAT without restore).
- `--no-restore`, `--no-detail-enhance`, `--no-temporal-blend` (use `--restore off`, `--detail off`, `--temporal off` or profiles).
- `--fp16`, `--bf16`, `--fp32` booleans (use `nomos2-upscale expert --dtype …`).
- `--calibrate-only` on main command (use `nomos2-upscale calibrate …`).
- `--metrics-log` as separate flag (use `nomos2-upscale … --metrics [PATH]`).
- Profile name `quality12h` (use `--profile quality`).
- `scripts/docker-upscale.sh` (use `scripts/docker-run.sh`).

## [0.1.0] - 2025-05-15

Initial private development release.
