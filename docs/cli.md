# CLI reference

## Main command

```text
nomos2-upscale INPUT --resolution {1080|1440|4k} [-o OUT] [--profile …] [--device auto]
  [--metrics] [--dry-run] [--version]
```

Options may appear **before or after** `INPUT`:

```bash
nomos2-upscale video.mp4 --resolution 4k
nomos2-upscale --resolution 4k video.mp4
```

`nomos2-upscale --help` lists subcommands; for all main flags run `nomos2-upscale upscale --help`.

### Profiles

| Profile | SR | Restore | Notes |
|---------|-----|---------|-------|
| `default` (implicit) | mosr | fbcnn | Balanced SR + encode; pre-SR detail **light** |
| `fast` | mosr | off | `--quality fast`, temporal fast |
| `soft` | mosr | off | Film/grain: no FBCNN, no pre-sharpen, higher temporal blend, no auto deblock |
| `quality` | mosr | fbcnn | Same SR stack; CRF 18, slow x265, gentle psy tuning |
| `compressed` | mosr | fbcnn | `quality` encode + deband/deblock on decode |
| `clean` | mosr | off | Clean masters |

**Expert only:** `--preset dat` (slower than MoSR).

**Auto source cleanup:** ffprobe bitrate/codec → deband/deblock. `expert --no-auto-source-cleanup` to disable; `--clean-source` or `--profile compressed` to force on.

## Expert subcommand

```bash
nomos2-upscale expert INPUT --resolution 4k \
  --preset mosr --restore fbcnn --temporal unified \
  --tile-size 1024 --dtype auto --quality balanced \
  --metrics /path/to.jsonl --benchmark-frames 10
```

**Dtype:** `auto` | `bf16` | `fp16` | `fp32`

**Temporal:** `unified` | `fast` | `off`

**Restore:** `fbcnn` | `off` — or profile `clean` / `fast`.

## Calibrate subcommand

```bash
nomos2-upscale calibrate INPUT --resolution 4k [--device cuda]
```

VRAM/tile probe; prints JSON.
