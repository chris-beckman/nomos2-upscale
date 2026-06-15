#!/usr/bin/env bash
# Shared helpers for nomos2 shell scripts (Linux, macOS, WSL).

nomos2_abspath() {
  python3 - "$1" <<'PY'
import os
import sys

print(os.path.realpath(os.path.expanduser(sys.argv[1])))
PY
}

nomos2_is_macos() {
  [[ "$(uname -s)" == "Darwin" ]]
}

nomos2_is_wsl() {
  if [[ -n "${WSL_DISTRO_NAME:-}" ]]; then
    return 0
  fi
  if grep -qi microsoft /proc/version 2>/dev/null; then
    return 0
  fi
  [[ "$(uname -r 2>/dev/null)" == *microsoft* ]]
}

nomos2_is_windows_shell() {
  case "$(uname -s 2>/dev/null)" in
    MINGW* | MSYS* | CYGWIN*) return 0 ;;
  esac
  return 1
}

# WSL2 or Git Bash driving Docker Desktop — ROCm device nodes are unavailable.
nomos2_is_windows_docker_host() {
  nomos2_is_wsl || nomos2_is_windows_shell
}

nomos2_require_linux_docker() {
  if nomos2_is_macos; then
    cat >&2 <<'EOF'
error: Docker GPU is not available on macOS.
Install natively instead:
  python3 -m venv .venv && source .venv/bin/activate
  pip install -e .
  nomos2-upscale video.mp4 --resolution 4k --device mps
See docs/install.md
EOF
    exit 2
  fi
}

nomos2_auto_gpu_image() {
  local image_cuda="$1"
  local image_rocm="$2"
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "$image_cuda"
  elif nomos2_is_windows_docker_host; then
    echo "note: WSL/Windows host — using CUDA image (ROCm unavailable here)." >&2
    echo "      Enable GPU in Docker Desktop; use Linux paths under /home/… in WSL." >&2
    echo "$image_cuda"
  else
    echo "$image_rocm"
  fi
}
