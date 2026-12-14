#!/usr/bin/env bash
set -euo pipefail

# Demo: trained segmentation / detection models live on a camera stream (runs locally with uv, no Docker).
# Usage: demo/live_demo.sh [--sudo] [--source webcam|realsense] [--camera 1] [--mode s|d|b|c]
#   --sudo  run as root; macOS often needs it for USB access to a RealSense camera (--source realsense)
# The optional `camera` extra brings the RealSense SDK where a wheel exists; it is harmless for webcam use.
# -X faulthandler prints the Python stack if the native RealSense SDK crashes (segmentation fault).
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPT="$ROOT_DIR/demo/live_demo.py"

if [[ "${1:-}" == "--sudo" ]]; then
  shift
  # Install as the normal user, so the .venv does not end up owned by root; only the demo runs as root
  uv sync --project "$ROOT_DIR" --extra camera --inexact
  exec sudo "$ROOT_DIR/.venv/bin/python" -X faulthandler "$SCRIPT" "$@"
fi

exec uv run --project "$ROOT_DIR" --extra camera python -X faulthandler "$SCRIPT" "$@"
