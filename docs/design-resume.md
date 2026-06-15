# Resume / checkpoint (design)

Long runs (6h+) can fail from power loss or OOM. Planned UX:

## Files

| File | Role |
|------|------|
| `{tmpdir}/video_only.mp4` | Partial encoded video (growing) |
| `{tmpdir}/resume.json` | Last completed frame index, output geometry, encoder settings |

## CLI (planned)

```bash
nomos2-upscale video.mp4 --resolution 4k --resume /path/to/workdir
```

- On start: if `resume.json` exists, seek decode to `frame_index + 1`, append to partial MP4.
- On each frame (or every N): atomically update `resume.json`.
- On success: mux as today and delete workdir.

## Constraints

- Same input, resolution, and model stack as the interrupted run.
- Changing `--preset`, restore, or tile settings mid-run is undefined.
- Mux only after all frames complete.

Not implemented in v1.0.0; track in issues if you need this first.
