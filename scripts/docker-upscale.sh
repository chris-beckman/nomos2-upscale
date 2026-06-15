#!/usr/bin/env bash
# Forwards to docker-run.sh (keeps ~/.local/bin symlinks working).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$SCRIPT_DIR/docker-run.sh" "$@"
