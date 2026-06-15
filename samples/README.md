# Sample media

## `sample_short.mp4`

- **Content:** ~2 second excerpt from [*Big Buck Bunny*](https://www.bigbuckbunny.org/) (Blender Foundation open movie).
- **Source file:** [Internet Archive — `film0001_512kb.mp4`](https://archive.org/download/BigBuckBunny_442/film0001_512kb.mp4) (trimmed from ~10 s, scaled to 640×360, no audio).
- **License:** [Creative Commons Attribution 3.0](https://creativecommons.org/licenses/by/3.0/) (CC BY 3.0).
- **Attribution:** `(c) copyright Blender Foundation | www.bigbuckbunny.org`

### Quick smoke test (FFmpeg 5+)

```bash
touch /tmp/dummy.safetensors
nomos2-upscale expert samples/sample_short.mp4 --resolution 1080 --dry-run \
  --model-path /tmp/dummy.safetensors --restore off
```

Expected dry-run completes in seconds (no GPU required).

### macOS (MPS)

```bash
nomos2-upscale samples/sample_short.mp4 --resolution 1080 --device mps
```

### Linux Docker

See [docs/docker.md](../docs/docker.md):

```bash
./scripts/docker-run.sh samples/sample_short.mp4 --resolution 1080
```

On a healthy GPU, a short clip should finish in well under a minute; full HD/4K films are hours-scale.

Generated `*.nomos2.*` under `samples/` are gitignored.
