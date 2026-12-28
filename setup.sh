#!/usr/bin/env bash
# One-time setup for yt2tab (Linux / macOS, Python 3.10+ and ffmpeg required).
set -euo pipefail
cd "$(dirname "$0")"

if command -v ffmpeg >/dev/null 2>&1; then
  echo "ffmpeg found: $(ffmpeg -version | head -1)"
else
  echo "ERROR: ffmpeg is not installed or not on PATH." >&2
  echo "  Ubuntu/Debian: sudo apt install ffmpeg" >&2
  echo "  macOS: brew install ffmpeg" >&2
  exit 1
fi

python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip

echo "Installing PyTorch (CPU build)..."
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

echo "Installing pipeline dependencies..."
pip install -r requirements.txt

echo "Installing Spotify Basic Pitch (ONNX backend, no TensorFlow)..."
pip install --no-deps basic-pitch==0.4.0

echo "Installing yt2tab..."
pip install -e . --no-deps

echo
echo "Done. Run:"
echo "  .venv/bin/yt2tab \"https://www.youtube.com/watch?v=...\""
echo "Or without activating the venv:"
echo "  .venv/bin/python -m yt2tab <source>"
