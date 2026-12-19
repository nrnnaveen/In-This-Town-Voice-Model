#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$PROJECT_DIR/backend"
FRONTEND_DIR="$PROJECT_DIR/frontend"
VENV_PYTHON="$BACKEND_DIR/.venv/bin/python"
PORT="${PORT:-8000}"

if [[ ! -x "$VENV_PYTHON" ]]; then
  echo "ERROR: Python virtual environment not found at $BACKEND_DIR/.venv"
  echo "Run the setup commands from README.md first."
  exit 1
fi

if [[ ! -f "$BACKEND_DIR/model/runtime_manifest.json" ]]; then
  echo "ERROR: Model files not found in $BACKEND_DIR/model"
  exit 1
fi

if [[ ! -f "$BACKEND_DIR/voices/fixed_voice/codes.npy" ]]; then
  echo "ERROR: Fixed reference voice is not configured."
  echo "Run: $VENV_PYTHON $BACKEND_DIR/prepare_reference.py"
  exit 1
fi

# Build frontend automatically if dist/ does not exist yet
if [[ ! -d "$FRONTEND_DIR/dist" ]]; then
  echo "Building frontend..."
  (cd "$FRONTEND_DIR" && npm run build)
fi

echo "Starting In This Town Voice Generator at http://127.0.0.1:${PORT}"
cd "$BACKEND_DIR"
exec "$VENV_PYTHON" -m uvicorn app:app --host 127.0.0.1 --port "$PORT"
