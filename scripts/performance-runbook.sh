#!/usr/bin/env bash
# Plan runbook: probe/dry-run geometry, A/B command templates, tile-tuning hints.
# Usage from repo root: ./scripts/performance-runbook.sh gpu-sanity [video.mp4]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FFPROBE="${FFPROBE:-ffprobe}"
IMAGE="${NOMOS2_IMAGE:-nomos2-upscaler:rocm}"

cmd="${1:-}"
VIDEO="${2:-$ROOT/samples/sample_short.mp4}"
VIDEO_ABS="$(readlink -f "$VIDEO")"

case "$cmd" in
  gpu-sanity)
    echo "== Video probe (width, height, fps, duration)"
    "$FFPROBE" -v error -select_streams v:0 \
      -show_entries "stream=width,height,avg_frame_rate" \
      -show_entries "format=duration" -of json "$VIDEO_ABS"
    echo
    echo "== Progress total hint: est_frames = int(duration * fps_num / fps_den) (see ffprobe.py)"
    echo
    echo "== Dry-run geometry (needs FFmpeg >= 5; use docker image or static FFmpeg)"
    echo "    NOMOS2_IMAGE=$IMAGE \\"
    echo "      $ROOT/scripts/docker-upscale.sh --dry-run \"$VIDEO_ABS\" --resolution 4k"
    echo
    echo "== On the GPU host, while a real upscale runs, watch utilization:"
    echo "    watch -n1 rocm-smi"
    echo "    # or: nvidia-smi -l 1"
    ;;
  ab-timing)
    echo "== A/B templates (defaults: mosr + fbcnn, auto tile, bf16 on GPU when supported)"
    echo "    A — defaults (MoSR + FBCNN + metrics):"
    echo "    NOMOS2_IMAGE=$IMAGE $ROOT/scripts/docker-upscale.sh -o /tmp/nomos2_a.mp4 \\"
    echo "      \"$VIDEO_ABS\" --resolution 4k --device cuda --metrics --benchmark-frames 20"
    echo
    echo "    B — force fp32 (slower, max numerical safety):"
    echo "    NOMOS2_IMAGE=$IMAGE $ROOT/scripts/docker-upscale.sh -o /tmp/nomos2_b.mp4 \\"
    echo "      \"$VIDEO_ABS\" --resolution 4k --device cuda --fp32 --benchmark-frames 10"
    echo
    echo "    C — quality12h profile (DAT + FBCNN):"
    echo "    NOMOS2_IMAGE=$IMAGE $ROOT/scripts/docker-upscale.sh -o /tmp/nomos2_c.mp4 \\"
    echo "      \"$VIDEO_ABS\" --resolution 4k --device cuda --profile quality12h --metrics --benchmark-frames 20"
    echo
    echo "    D — VRAM probe only:"
    echo "    NOMOS2_IMAGE=$IMAGE $ROOT/scripts/docker-upscale.sh \\"
    echo "      \"$VIDEO_ABS\" --resolution 4k --device cuda --calibrate-only"
    echo
    echo "    Full matrix: ./scripts/calibrate-gpu.sh \"$VIDEO_ABS\""
    ;;
  tile-hints)
    echo "== Tile tuning (1080p+ sources, multi-tile path)"
    echo "  1. Compare dry-run -video_size on decode vs encode (4× HR size)."
    echo "  2. Raise --tile-size until OOM, then back off one successful step."
    echo "  3. Optionally lower --tile-pad slightly; check stills for seams."
    ;;
  *)
    echo "usage: $0 {gpu-sanity|ab-timing|tile-hints} [path/to/video.mp4]" >&2
    exit 2
    ;;
esac
