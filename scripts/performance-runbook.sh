#!/usr/bin/env bash
# Runbook: probe geometry, A/B templates, tile hints.
# Usage from repo root: ./scripts/performance-runbook.sh gpu-sanity [video.mp4]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# shellcheck source=lib/common.sh
source "$SCRIPT_DIR/lib/common.sh"

FFPROBE="${FFPROBE:-ffprobe}"

cmd="${1:-}"
VIDEO="${2:-$ROOT/samples/sample_short.mp4}"
VIDEO_ABS="$(nomos2_abspath "$VIDEO")"

case "$cmd" in
  gpu-sanity)
    echo "== Video probe (width, height, fps, duration)"
    "$FFPROBE" -v error -select_streams v:0 \
      -show_entries "stream=width,height,avg_frame_rate" \
      -show_entries "format=duration" -of json "$VIDEO_ABS"
    echo
    echo "== Dry-run geometry"
    if nomos2_is_macos; then
      echo "    nomos2-upscale --dry-run \"$VIDEO_ABS\" --resolution 4k"
    else
      echo "    NOMOS2_GPU=auto $ROOT/scripts/docker-run.sh --dry-run \"$VIDEO_ABS\" --resolution 4k"
    fi
    echo
    echo "== While a real upscale runs:"
    if nomos2_is_macos; then
      echo "    Activity Monitor → GPU History"
    else
      echo "    watch -n1 rocm-smi   # AMD"
      echo "    nvidia-smi -l 1      # NVIDIA"
    fi
    ;;
  ab-timing)
    echo "== A/B templates"
    if nomos2_is_macos; then
      echo "    A — defaults + metrics:"
      echo "    nomos2-upscale -o \"\${TMPDIR:-/tmp}/nomos2_a.mp4\" \\"
      echo "      \"$VIDEO_ABS\" --resolution 4k --device auto --metrics"
      echo
      echo "    B — fp32 (expert):"
      echo "    nomos2-upscale expert -o \"\${TMPDIR:-/tmp}/nomos2_b.mp4\" \\"
      echo "      \"$VIDEO_ABS\" --resolution 4k --device mps --dtype fp32 --benchmark-frames 10"
      echo
      echo "    C — quality profile (MoSR+FBCNN, archival encode):"
      echo "    nomos2-upscale -o \"\${TMPDIR:-/tmp}/nomos2_c.mp4\" \\"
      echo "      \"$VIDEO_ABS\" --resolution 4k --device auto --profile quality --metrics"
      echo
      echo "    D — tile tuning (no VRAM probe on MPS):"
      echo "    nomos2-upscale expert \"$VIDEO_ABS\" --resolution 4k --device mps --tile-size 512 --dry-run"
      echo
      echo "    Matrix: ./scripts/calibrate-gpu.sh \"$VIDEO_ABS\""
    else
      echo "    A — defaults + metrics:"
      echo "    $ROOT/scripts/docker-run.sh -o /tmp/nomos2_a.mp4 \\"
      echo "      \"$VIDEO_ABS\" --resolution 4k --device cuda --metrics"
      echo
      echo "    B — fp32 (expert):"
      echo "    $ROOT/scripts/docker-run.sh expert -o /tmp/nomos2_b.mp4 \\"
      echo "      \"$VIDEO_ABS\" --resolution 4k --device cuda --dtype fp32 --benchmark-frames 10"
      echo
      echo "    C — quality profile (MoSR+FBCNN, archival encode):"
      echo "    $ROOT/scripts/docker-run.sh -o /tmp/nomos2_c.mp4 \\"
      echo "      \"$VIDEO_ABS\" --resolution 4k --device cuda --profile quality --metrics"
      echo
      echo "    D — VRAM probe:"
      echo "    $ROOT/scripts/docker-run.sh calibrate \"$VIDEO_ABS\" --resolution 4k --device cuda"
      echo
      echo "    Matrix: ./scripts/calibrate-gpu.sh \"$VIDEO_ABS\""
    fi
    ;;
  tile-hints)
    echo "== Tile tuning"
    if nomos2_is_macos; then
      echo "  MPS has no VRAM probe — set expert --tile-size if you OOM (try 512 or 768)."
    else
      echo "  Use nomos2-upscale calibrate … or expert --tile-size after VRAM probe."
    fi
    ;;
  *)
    echo "usage: $0 {gpu-sanity|ab-timing|tile-hints} [path/to/video.mp4]" >&2
    exit 2
    ;;
esac
