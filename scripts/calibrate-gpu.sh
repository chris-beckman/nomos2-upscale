#!/usr/bin/env bash
# Benchmark preset matrix on a short clip; writes JSONL metrics.
# Usage: ./scripts/calibrate-gpu.sh /abs/path/video.mp4 [--resolution 4k]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# shellcheck source=lib/common.sh
source "$SCRIPT_DIR/lib/common.sh"

VIDEO="${1:-$ROOT/samples/sample_short.mp4}"
shift || true

if [[ ! -f "$VIDEO" ]]; then
  echo "error: video not found: $VIDEO" >&2
  exit 2
fi

VIDEO_ABS="$(nomos2_abspath "$VIDEO")"
OUT_DIR="${TMPDIR:-/tmp}/nomos2-calibrate-$$"
mkdir -p "$OUT_DIR"

RUN=( "$ROOT/scripts/docker-run.sh" )
DEVICE="cuda"
if [[ -x "$ROOT/.venv/bin/nomos2-upscale" ]]; then
  RUN=( "$ROOT/.venv/bin/nomos2-upscale" )
  DEVICE="auto"
fi

benchmark() {
  local name="$1"
  shift
  local log="$OUT_DIR/${name}.metrics.jsonl"
  local out="$OUT_DIR/${name}.mp4"
  echo "== $name"
  "${RUN[@]}" expert "$VIDEO_ABS" --resolution 4k -o "$out" --device "$DEVICE" \
    --benchmark-frames 20 --metrics "$log" --metrics-every 1 "$@" || true
  if [[ -f "$log" ]]; then
    python3 - "$log" "$name" <<'PY'
import json, sys
path, name = sys.argv[1], sys.argv[2]
frames = []
summary = None
for line in open(path):
    row = json.loads(line)
    if row.get("type") == "frame":
        frames.append(row)
    elif row.get("type") == "summary":
        summary = row
if not summary and frames:
    walls = [f["wall_s"] for f in frames]
    summary = {
        "wall_mean_s": sum(walls)/len(walls),
        "pct_frames_sr_tiled": 100*sum(1 for f in frames if f.get("sr_path")=="tiled")/len(frames),
        "peak_vram_mb": max((f.get("vram_peak_mb") or 0) for f in frames),
        "projected_hours": (sum(walls)/len(walls))*24000/3600,
    }
if summary:
    print(f"{name}\t{summary.get('wall_mean_s',0):.3f}s/f\t"
          f"sr_tiled={summary.get('pct_frames_sr_tiled',0):.0f}%\t"
          f"peak={summary.get('peak_vram_mb') or 'n/a'}MB\t"
          f"~{summary.get('projected_hours',0):.1f}h@24k frames")
PY
  fi
  echo
}

echo "Calibration output dir: $OUT_DIR"
echo "Video: $VIDEO_ABS"
echo "Runner: ${RUN[0]} (--device $DEVICE)"
echo

benchmark "mosr_default" --preset mosr
benchmark "dat_restore" --preset dat
benchmark "mosr_no_restore" --preset mosr --restore off
benchmark "compressed" --profile compressed

echo "Done. Metrics in $OUT_DIR/*.metrics.jsonl"
echo "Projected hours assume 24k frames (~17min @ 24fps) for rough 10–30min scaling."
