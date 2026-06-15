# Performance

## Metrics JSONL

```bash
nomos2-upscale expert video.mp4 --resolution 4k --metrics ./run.metrics.jsonl
```

Or on main: `--metrics` → `{output}.metrics.jsonl`.

Each run logs `context`, sampled `frame` rows, and a `summary` with projected hours and tiling percentages.

## Startup lines

Watch for:

- `GPU: NVIDIA …` / `AMD …` / `Apple MPS`
- `Job: W×H → … | tile_lr=…`
- Frame 10 **Pace** and **split** (restore / sr / encode seconds)

Healthy **720p→4K** on ~20GB VRAM with mosr+fbcnn: often **~1–2 s/frame**, `restore=full`, `sr=full`.

## VRAM calibration

At startup on CUDA, the tool probes full-frame vs tiled paths and may lower `tile_lr` automatically.

```bash
nomos2-upscale calibrate samples/sample_short.mp4 --resolution 1080
./scripts/calibrate-gpu.sh
```

## Bottlenecks

| Symptom | Likely cause |
|---------|----------------|
| `sr tiled ×16+` | VRAM pressure — smaller `--tile-size`, `--restore off`, or `--preset mosr` |
| `restore tiled` | Dual models — try `--profile clean` |
| `expert --preset dat` | Several× slower than MoSR; not used by any profile |
| CPU device | Wrong PyTorch wheel or `--device cpu` |

**`--profile quality`** uses the same MoSR+FBCNN GPU path as default; extra time is mostly **slower x265** (CRF 18, `slow` preset).
