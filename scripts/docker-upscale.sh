#!/usr/bin/env bash
# Run nomos2-upscale inside the ROCm Docker image with GPU devices and path mounts.
# Usage: ./scripts/docker-upscale.sh /abs/path/in.mp4 --resolution 1080 [more CLI flags...]
set -euo pipefail

IMAGE="${NOMOS2_IMAGE:-nomos2-upscaler:rocm}"

declare -a docker_cmd=(docker run --rm)
docker_cmd+=(--device=/dev/kfd)
docker_cmd+=(--device=/dev/dri)
docker_cmd+=(--group-add=video)
docker_cmd+=(--group-add=render)
docker_cmd+=(--ipc=host)

if [[ -t 0 && -t 1 ]]; then
  docker_cmd+=(-it)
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
      host_out=$(readlink -f "$1")
      inner_args+=("$out_flag" "/work/out/$(basename "$host_out")")
      shift
      ;;
    *)
      if [[ -z "$host_in" && "$1" != -* ]]; then
        host_in=$(readlink -f "$1")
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
# Default CLI output is next to the input; that requires a writable mount of the input directory
# unless the user passed -o to a separate tree.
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
