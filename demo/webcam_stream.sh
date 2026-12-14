#!/usr/bin/env bash
set -euo pipefail

# Demo: live colour image through the normal webcam driver (no RealSense SDK, no sudo, no depth).
# Usage: demo/webcam_stream.sh [--list] [--camera 1] [--width 640 --height 480]
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec uv run --project "$ROOT_DIR" python "$ROOT_DIR/demo/webcam_stream.py" "$@"
