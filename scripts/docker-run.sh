#!/usr/bin/env bash
# Run nomos2-upscale in Docker with NVIDIA (--gpus all) or AMD ROCm (/dev/kfd + /dev/dri).
# Usage: ./scripts/docker-run.sh /abs/path/in.mp4 --resolution 4k [CLI flags...]
# Env: NOMOS2_GPU=auto|nvidia|amd  NOMOS2_IMAGE_CUDA  NOMOS2_IMAGE_ROCM
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=lib/common.sh
source "$SCRIPT_DIR/lib/common.sh"

nomos2_require_linux_docker

gpu_mode="${NOMOS2_GPU:-auto}"
image_cuda="${NOMOS2_IMAGE_CUDA:-nomos2-upscaler:cuda}"
image_rocm="${NOMOS2_IMAGE_ROCM:-nomos2-upscaler:rocm}"

pick_image() {
  case "$gpu_mode" in
    nvidia) echo "$image_cuda" ;;
    amd | rocm) echo "$image_rocm" ;;
    auto)
      nomos2_auto_gpu_image "$image_cuda" "$image_rocm"
      ;;
    *)
      echo "error: NOMOS2_GPU must be auto, nvidia, or amd (got: $gpu_mode)" >&2
      exit 2
      ;;
  esac
}

IMAGE="$(pick_image)"

declare -a docker_cmd=(docker run --rm)
if [[ "$IMAGE" == "$image_cuda" || "$gpu_mode" == "nvidia" ]]; then
  docker_cmd+=(--gpus all)
else
  docker_cmd+=(--device=/dev/kfd --device=/dev/dri --group-add=video --group-add=render)
fi
docker_cmd+=(--ipc=host)

# -t when stdout/stderr is a TTY (Rich progress); -i only when stdin is a TTY.
if [[ -t 1 || -t 2 ]]; then
  docker_cmd+=(-t)
  if [[ -t 0 ]]; then
    docker_cmd+=(-i)
  fi
fi

hf_cache="${HF_HOME:-$HOME/.cache/huggingface}"
if [[ -d "$hf_cache" ]]; then
  docker_cmd+=(-v "$hf_cache:/root/.cache/huggingface")
fi

host_in=""
host_out=""
declare -a inner_args=()

while (($# > 0)); do
  case "$1" in
    -o | --output)
      out_flag=$1
      shift
      if (($# == 0)); then
        echo "error: ${out_flag} requires a path" >&2
        exit 2
      fi
      host_out=$(nomos2_abspath "$1")
      inner_args+=("$out_flag" "/work/out/$(basename "$host_out")")
      shift
      ;;
    *)
      if [[ -z "$host_in" && "$1" != -* ]]; then
        host_in=$(nomos2_abspath "$1")
        inner_args+=("/work/in/$(basename "$host_in")")
      else
        inner_args+=("$1")
      fi
      shift
      ;;
  esac
done

if [[ -z "$host_in" ]]; then
  echo "usage: $0 /abs/path/input.mp4 --resolution {1080|1440|4k} [...]" >&2
  exit 2
fi

in_dir=$(dirname "$host_in")
if [[ -n "$host_out" ]]; then
  docker_cmd+=(-v "$in_dir:/work/in:ro")
  docker_cmd+=(--mount "type=bind,source=$host_in,destination=/work/in/$(basename "$host_in"),ro")
  out_dir=$(dirname "$host_out")
  mkdir -p "$out_dir"
  docker_cmd+=(-v "$out_dir:/work/out")
else
  docker_cmd+=(-v "$in_dir:/work/in:rw")
fi

exec "${docker_cmd[@]}" "$IMAGE" "${inner_args[@]}"
