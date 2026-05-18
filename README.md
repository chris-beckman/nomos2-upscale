# nomos2-upscaler

CLI **per-frame** video super-resolution using **Nomos2**-class checkpoints ([MoSR](https://huggingface.co/Phips/4xNomos2_hq_mosr) default, [DAT2](https://huggingface.co/Phips/4xNomos2_hq_dat2) optional) via [spandrel](https://github.com/chaiNNer-org/spandrel), FFmpeg decode/encode, and sensible **HEVC-first** delivery defaults.

## What you get by default (opinionated quality)

With only **`INPUT`** and **`--resolution`**, the tool applies a **quality-first** path (still **no** face/beauty filters, no unsharp chains):

- **Pre-restore (default on):** **[FBCNN](https://github.com/jiaxi-jiang/FBCNN)** 1× JPEG/compression artifact cleanup via [spandrel](https://github.com/chaiNNer-org/spandrel) **before** Nomos2 SR (~280MB weights, downloaded on first run), plus **light** FFmpeg deband/deblock on decode and a **stronger** pre-SR detail pass (before 4×). Use **`--restore off`** or **`--no-restore`** for clean ProRes/Blu-ray masters (faster, single model). Expert: **`--restore-model-path`**.
- **SR model:** **`--preset mosr`** by default (speed/VRAM-friendly). Use **`--preset dat`** for heavier DAT2 (often **several× slower**, especially with FBCNN on the same GPU).
- **SR inference:** **`bf16` on GPU** when PyTorch reports bf16 is supported; **`float32`** on CPU or when bf16 is unavailable. Use **`--fp32`** on GPU to force full precision (slower, maximum numerical safety). **`--fp16`** / **`--bf16`** still override explicitly.
- **SR tiling:** default **`--tile-size 896`** LR (fewer forwards per frame when tiling kicks in); tune down if you hit VRAM limits (OOM retry still halves tiles).
- **Encode ladder:** **`--quality balanced`** by default (`slow` x265 at 1080p; **`medium`** at 4K output to reduce encode wall time). Use **`--quality archive`** for a slower final pass, or **`fast`** for quicker drafts.
- **Decode:** **`zscale`** for Rec.709 **limited → full** RGB when your FFmpeg build includes `zscale`; otherwise the legacy **`scale`** graph. **`--legacy-709-decode`** forces `scale`.
- **Geometry:** **area**-style downsizing when capping height or fitting exact output dimensions (avoids stacked bilinear softening).
- **HEVC:** **`yuv420p10le`** when encoding with **`libx265`** (unless **`--eight-bit-encode`**). Improves banding vs 8-bit; some players/hardware may not decode 10-bit HEVC—use **`--eight-bit-encode`** or **`--compat-h264`** if needed.
- **Temporal:** Default **`--temporal unified`** with **`--temporal-blend 0.14`**: scene-cut gating, optional LR-shift–warped prior HR, and motion/confidence gating so strong motion pulls less from the past than a plain blend. **`--temporal fast`** is a cheap path (simple lerp, no warp). **`--temporal off`** disables fusion after SR. Tune strength with **`--temporal-blend`** (0–1) and **`--scene-cut-threshold`**. **`--no-temporal-blend`** is **deprecated** (same as **`--temporal off`**). Slight **ghosting** can still happen on fast motion; that is the tradeoff.
- **Post-SR detail (default off):** A **luma-only** edge-gated pass after resize is **off** by default so the look stays natural; restoration comes from FBCNN + pre-SR detail + DAT. Use **`--detail on`** if you want extra edge bite (halos possible on skin/gradients).

## Quickstart

**Only two arguments are required:** the input path and `--resolution`.

```bash
nomos2-upscale /path/to/video.mp4 --resolution 1080
```

With no `-o` / `--output`, the tool writes next to the input:

`{stem}.nomos2.{1080p|1440p|4k}.mp4` (output is always an MP4 container, including with `-o` / `--output`.)

If that name exists, it appends ` (2)`, ` (3)`, … before the extension.

A **short example clip** for smoke tests lives under [`samples/`](samples/README.md) (`sample_short.mp4`).

### AMD ROCm via Docker (recommended for GPU)

```bash
docker build -f docker/Dockerfile.rocm -t nomos2-upscaler:rocm .
./scripts/docker-upscale.sh /abs/path/in.mkv --resolution 4k
```

See [ROCm / Docker](#rocm--docker) below.

## Resolution semantics

After **4×** super-resolution, the frame height is capped to the tier, preserving aspect (`scale=-2:H` style):

| `--resolution` | Max output height |
|----------------|-------------------|
| `1080` | 1080 |
| `1440` | 1440 |
| `4k` | 2160 |

If **4× height is already below** the cap, the output stays at **native 4×** size (no extra downscale).

`--dry-run` prints resolved FFmpeg commands and encoder settings (uses **assumed 4×** geometry before loading weights).

## PyTorch / GPU installs

This package declares a `torch` dependency on PyPI, which is often **CUDA** or **CPU** only. **AMD ROCm** users should follow [PyTorch Get Started](https://pytorch.org/get-started/locally/) (Linux → ROCm) and install the matching `--index-url` wheel **before or instead of** the default PyPI `torch`.

- **`--device cuda`**: uses `torch.cuda` (works on HIP/ROCm builds that expose the CUDA API).
- **`--device cpu`**: predictable, slow; suitable for CI smoke tests (not practical for full HD upscales).

**Inference dtypes:** on **GPU**, the default is **`bf16`** when `torch.cuda.is_bf16_supported()` is true; otherwise **`float32`**. **`--fp32`** forces float32 on GPU (slower, use if you see rare bf16 artifacts). **`--fp16`** and **`--bf16`** still set those dtypes explicitly. **`--fp16`** can be numerically unstable on some models; **`--bf16`** is usually safer when you need low precision.

## Encoding defaults (HEVC-first)

Delivery uses **`libx265` whenever FFmpeg lists it** at startup; otherwise **`libx264`** with a one-line warning. **`--compat-h264`** forces H.264 for all tiers (wider playback, larger files).

**HEVC caveat:** some players lack **software HEVC** decoders. Use **`--compat-h264`** when you need maximum device coverage—that is an intentional tradeoff, not a bug.

**10-bit HEVC (default when using libx265):** improves gradients vs 8-bit; some older clients may not play **Main 10** streams—use **`--eight-bit-encode`** to force **`yuv420p`**.

For **libx265**, the ladder adds conservative **`-x265-params`** (psy-rd / psy-rdoq / aq-mode) per **`--quality`**. Override with **`--x265-params "key=val:..."`**; pass an **empty** string to omit **`-x265-params`** entirely.

Expert overrides: `--video-codec`, `--crf`, `--encoder-preset`, `--output-fps`.

### Compressed **sources** (banding, blocks)

Upscale **amplifies** artifacts already in the input. SR cannot recreate detail discarded by a low-bitrate encode. By default, **FBCNN pre-restore** runs on every frame before Nomos2 (learned cleanup, not just FFmpeg).

| Goal | Flag |
|------|------|
| **Default** (web rips, blocky H.264) | *(nothing)* — FBCNN + light decode cleanup + MoSR + pre-SR detail |
| **Clean master** (no pre-restore) | **`--restore off`** or **`--no-restore`** |
| **Heavier SR** (slower) | **`--preset dat`** |
| **Maximum** stack | **`--profile compressed`** → DAT + **`--clean-source`** |
| Extra gradient **banding** | **`--deband`** or **`--clean-source`** |
| Extra **block** edges | **`--deblock`** |

**Tradeoffs:** Default runs use **two** neural models (MoSR + FBCNN). Both stay on GPU; limited VRAM can force **many tiles per frame** and very long runtimes—see [Performance](#performance). First run downloads MoSR and FBCNN weights.

**A/B on a blocky clip:** default vs **`--restore off`**; add **`--profile compressed`** if you still see blocks.

FBCNN weights: Apache-2.0, mirrored from [fofr/comfyui](https://huggingface.co/fofr/comfyui) (`fbcnn/fbcnn_color.pth`); upstream [jiaxi-jiang/FBCNN](https://github.com/jiaxi-jiang/FBCNN).

## Model weights and licenses

Built-in presets (downloaded from Hugging Face on first use unless `--model-path` is set):

| `--preset` | Repo | Filename |
|------------|------|----------|
| `mosr` (default) | `Phips/4xNomos2_hq_mosr` | `4xNomos2_hq_mosr.pth` |
| `dat` | `Phips/4xNomos2_hq_dat2` | `4xNomos2_hq_dat2.safetensors` |

Pre-restore (default **fbcnn**):

| Preset | Repo | Filename |
|--------|------|----------|
| `fbcnn` | `fofr/comfyui` | `fbcnn/fbcnn_color.pth` |

**Licenses terms live on each Hugging Face model card**—verify redistribution/training constraints for your use case.

## FFmpeg and formats

Format support equals **your FFmpeg build** (demuxers/decoders). Common containers (MP4, MKV, MOV, WebM, TS, …) work when built in. Corporate or rare codecs may need a fuller FFmpeg build or remain unsupported upstream.

Requires **ffmpeg ≥ 5** on `PATH` (or pass `--ffmpeg` / `--ffprobe`).

## Colorspace and audio (v1)

- Decode: Rec.709 **limited (TV) → full-range (PC) RGB** (`zscale` when available, else `scale`).  
- Encode: **Rec.709 tagged**, **`yuv420p10le`** for **libx265** by default (or **`yuv420p`** with **`--eight-bit-encode`** / **libx264**), **TV range** for distribution.  
- Audio: mux-pass prefers **copy** when the source codec is mux-friendly (AAC/AC3/EAC3/Opus); otherwise **AAC-LC** (192 kbps stereo, 384 kbps surround).  
- **Subtitles and data streams are dropped** in v1.

## Optional flags (summary)

| Flag | Role |
|------|------|
| `-o`, `--output` | Explicit output path |
| `--quality` | `balanced` (default), `fast`, `archive` — encoder ladder |
| `--compat-h264` | Force H.264 |
| `--dry-run` | Print commands; exit before GPU |
| `--legacy-709-decode` | Force `scale` instead of `zscale` for decode |
| `--deband` | Light gradfun deband on decode (source banding) |
| `--deblock` | Light weak deblock on decode (source DCT blocks) |
| `--clean-source` | Both `--deband` and `--deblock` |
| `--restore` | `fbcnn` (default) or `off` — FBCNN pre-SR artifact cleanup |
| `--no-restore` | Same as `--restore off` |
| `--restore-model-path` | Custom spandrel Restoration 1× weights |
| `--profile compressed` | DAT + `--clean-source` (max compressed-source stack) |
| `--profile quality12h` | DAT + FBCNN (max detail, slower than default) |
| `--eight-bit-encode` | Force 8-bit `yuv420p` (no 10-bit HEVC) |
| `--temporal` | `unified` (default), `fast`, or `off` — temporal fusion after SR |
| `--temporal-blend` | Blend strength 0–1 when temporal is `unified` or `fast` |
| `--scene-cut-threshold` | Skip temporal fusion when mean abs HR delta exceeds this |
| `--detail` | `off` (default) or `on` — post-SR edge-gated detail (sharper) |
| `--no-detail-enhance` | Same as `--detail off` |
| `--x265-params` | Override libx265 `-x265-params`; `""` disables ladder tuning |
| `--no-temporal-blend` | **[Deprecated]** use `--temporal off` |
| `--model-path` | Custom weights; non-`SR` purpose **warns**; `--strict` **errors** |
| `--preset` | `mosr` (default), `dat` — HF checkpoint when not using `--model-path` |
| `--device` | `auto`, `cpu`, `cuda` |
| `--output-fps` | CFR override (`30000/1001`, etc.) |
| `--tile-size` | LR tile size; omit for **auto** after VRAM probe (cap **1024**) |
| `--tile-pad` | LR tile overlap (default **48**; **32** on 720p-class sources) |
| `--metrics` | Write `{output}.metrics.jsonl` (structured timings + tiling + VRAM) |
| `--metrics-log` | Custom JSONL metrics path |
| `--metrics-every N` | Sample every N frames after the first 30 |
| `--calibrate-only` | VRAM/tile probe then exit (JSON) |
| `--max-hours` | Warn after frame 10 if projected runtime exceeds N hours |
| `--queue-size` | Bounded decode queue |
| `--keep-logs` | Keep full FFmpeg stderr beside output |
| `--fp32` | Force float32 on GPU (disables default bf16) |
| `--fp16`, `--bf16` | Explicit low-precision overrides |
| `--benchmark-frames N` | Log each of the first **N** frames’ wall seconds on stderr (after `cuda` synchronize when on GPU) |
| `--ffmpeg`, `--ffprobe` | Binary paths |

**Progress:** the bar shows **M/N**, a rolling ETA (**after ~5 frames** or fewer on very short clips), and **seconds/frame** from recent wall times—so the first frame’s ROCm warmup does not dominate the ETA like Rich’s default time-remaining column. After **10 frames** the CLI prints a **projected total hours** line; if pace is extreme, it warns about VRAM tiling or CPU fallback.

Run `nomos2-upscale --help` for Typer’s full option list.

### Performance

If ETA jumps to **many tens of hours**, open the metrics log or stderr:

- **`Inference: cuda:0`** must appear (not CPU).
- **`sr_path":"tiled"`** with high **`sr_tiles`** → VRAM tiling bottleneck; try default auto-tile, `--preset mosr`, or `--restore off`.
- **`restore_s` + `sr_s`** in JSONL show which stage dominates.

**720p→4k** on ~20GB VRAM with CUDA/ROCm active should usually use **full-frame** inference (not heavy tiling). Use **`--profile quality12h`** (DAT + FBCNN) when you want more detail and metrics show comfortable headroom.

```bash
nomos2-upscale in.mp4 --resolution 4k --metrics --benchmark-frames 10
nomos2-upscale in.mp4 --resolution 4k --calibrate-only --device cuda
./scripts/calibrate-gpu.sh /abs/path/clip.mp4
```

Metrics JSONL lines: `type=context` (run setup), `type=frame` (per-frame samples; includes `restore_s`, `sr_s`, `encode_s`), `type=summary` (medians, % tiled, projected hours).

**Bottlenecks (what we know):** On GPU, wall time is usually **FBCNN + MoSR 4×** (`restore_s` + `sr_s` in metrics). **Tiling** (`sr_path=tiled`, many tiles) is the failure mode that caused 100h+ runs. **CPU** or **DAT** multiply cost. **Encode** (`encode_s`) is a smaller but real slice at 4K — balanced 4K output uses x265 **`medium`**.

### Performance runbook (GPU host)

```bash
./scripts/performance-runbook.sh gpu-sanity [video.mp4]   # ffprobe + dry-run hints + rocm-smi reminder
./scripts/performance-runbook.sh ab-timing [video.mp4]    # templates: default vs --fp32 vs --preset dat
./scripts/performance-runbook.sh tile-hints               # tile-size / tile-pad tuning notes
./scripts/calibrate-gpu.sh [video.mp4]                    # A/B matrix + metrics table
```

## ROCm / Docker

The image `docker/Dockerfile.rocm` pins **ROCm 6.2** on Ubuntu 22.04, installs PyTorch’s **ROCm 6.2** wheel, and adds a **static FFmpeg 7.x** build in `/usr/local/bin` (Jammy’s apt FFmpeg is 4.4.x; this tool requires **FFmpeg ≥ 5**). Encoders include **libx264/libx265** and AAC. Your **host AMDGPU driver** must support that ROCm generation—see [AMD ROCm documentation](https://rocm.docs.amd.com/).

Build:

```bash
docker build -f docker/Dockerfile.rocm -t nomos2-upscaler:rocm .
```

Run (wrapper mounts host paths and rewrites them inside the container):

```bash
NOMOS2_IMAGE=nomos2-upscaler:rocm ./scripts/docker-upscale.sh --dry-run /abs/path/video.mp4 --resolution 1080
```

The container runs as **root** by default, so files written to bind-mounted host directories (for example the default output next to the input) may appear as **root-owned** on the host. Use `sudo chown` or pass `-o` to a directory you control.

Optional compose file: `docker/docker-compose.rocm.yml`.

## Development

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
ruff check src tests
```

## Closing the gap vs heavier tools (A/B ideas)

This stack stays **per-frame SR** (no learned VSR). To steer look and compression in one session, try:

| Goal | Knobs to try |
|------|----------------|
| Sharper fine structure / edges | `--detail on` |
| Faster run (softer SR) | `--preset mosr` |
| Clean master, faster run | `--restore off` |
| Blocky web / streaming source | default FBCNN + MoSR, or `--profile compressed` (DAT + full cleanup) |
| Rare numerical mush on textures | `--fp32` once on GPU |
| Motion smear / double edges | `--temporal fast` or `--temporal off`; lower `--temporal-blend` |
| Too soft / flat | `--detail on`; lower `--temporal-blend` |
| Smaller files at similar quality | Raise `--crf` slightly; visually compare |
| Fewer encode artifacts at same size | Lower `--crf` or `--quality archive` |
| Encoder-only polish | `--encoder-preset slower` at fixed `--crf` |

## Honest limitations

- **Per-frame SR** only; **`--temporal unified`** reduces flicker with alignment and gating but is not a full temporal SR model—**`--temporal off`** restores strict per-frame independence.  
- **HDR/PQ** and **10-bit internal** SR tensors are out of scope for v1 (encode may still be 10-bit).  
- **Encoding wall time** at 4K+ can dominate; default **`balanced`** avoids **`archive` / `veryslow`** runtimes; use **`--quality fast`** for drafts or **`archive`** when you explicitly want the slowest ladder.
