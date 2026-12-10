#!/usr/bin/env bash

# Start the ContextHub API and Streamlit UI together.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="$PROJECT_ROOT/.venv/bin/python"
BACKEND_URL="http://127.0.0.1:8000"
FRONTEND_URL="http://127.0.0.1:8501"

if [[ ! -x "$PYTHON" ]]; then
  echo "Virtual environment not found at .venv."
  echo "Create it and install dependencies before starting ContextHub."
  exit 1
fi

ensure_port_is_free() {
  local port="$1"
  local service_name="$2"

  if command -v lsof >/dev/null 2>&1 && lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null; then
    echo "$service_name cannot start because port $port is already in use."
    echo "Stop the process using that port, then run ./run.sh again."
    exit 1
  fi
}

cleanup() {
  if [[ -n "${BACKEND_PID:-}" ]] && kill -0 "$BACKEND_PID" 2>/dev/null; then
    kill "$BACKEND_PID" 2>/dev/null || true
    wait "$BACKEND_PID" 2>/dev/null || true
  fi
}

cd "$PROJECT_ROOT"
trap cleanup EXIT INT TERM

ensure_port_is_free 8000 "ContextHub backend"
ensure_port_is_free 8501 "ContextHub frontend"

echo "Starting ContextHub backend at $BACKEND_URL..."
"$PYTHON" -m uvicorn app.main:app --host 127.0.0.1 --port 8000 &
BACKEND_PID=$!

for _ in {1..30}; do
  if curl --fail --silent "$BACKEND_URL/" >/dev/null; then
    echo "Backend is ready."
    break
  fi

  if ! kill -0 "$BACKEND_PID" 2>/dev/null; then
    echo "Backend stopped before it became ready."
    exit 1
  fi

  sleep 1
done

if ! curl --fail --silent --show-error "$BACKEND_URL/" >/dev/null; then
  echo "Backend did not become ready within 30 seconds."
  exit 1
fi

echo "Starting ContextHub frontend at $FRONTEND_URL..."
echo "Press Ctrl+C once to stop both services."
BACKEND_URL="$BACKEND_URL" "$PYTHON" -m streamlit run ui/app.py \
  --server.address 127.0.0.1 \
  --server.port 8501
