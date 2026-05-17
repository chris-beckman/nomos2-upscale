# Sample media

## `sample_short.mp4`

- **Source:** [filesamples.com — sample MP4 (640×360)](https://filesamples.com/samples/video/mp4/sample_640x360.mp4) (developer-oriented test clip).
- **This repo:** first **~2 seconds** re-encoded with H.264 + AAC for a small, self-contained file used in manual smoke tests.

**License / use:** File Samples hosts material for testing; verify their current terms if you redistribute beyond local development. This clip is intended only as a **functional test input** for `nomos2-upscale`.

### Quick smoke test (FFmpeg 5+)

System packages on some distros still ship FFmpeg 4.x, while this project requires **FFmpeg ≥ 5** (see main README). Example dry-run using a [static build](https://johnvansickle.com/ffmpeg/):

```bash
FFDIR=/path/to/ffmpeg-*-amd64-static
touch /tmp/dummy.safetensors
nomos2-upscale samples/sample_short.mp4 --resolution 1080 --dry-run \
  --model-path /tmp/dummy.safetensors \
  --ffmpeg "$FFDIR/ffmpeg" --ffprobe "$FFDIR/ffprobe"
```

Default output path (no `-o`) is `samples/sample_short.nomos2.1080p.mp4` next to the input.

### Docker upscale (ROCm)

From the repo root (GPU + Hugging Face cache recommended):

```bash
docker build -f docker/Dockerfile.rocm -t nomos2-upscaler:rocm .
./scripts/docker-upscale.sh "$(readlink -f samples/sample_short.mp4)" --resolution 1080 --device cuda
```

The wrapper mounts the sample directory **read–write** when `-o` is omitted so the default output path is writable. The container runs as **root** by default, so the new MP4 may be **root-owned** on the host; adjust with `sudo chown` if needed.

Generated `*.nomos2.*` files under `samples/` are listed in `.gitignore` so they are not committed by accident (remove that line if you want to track an output).
