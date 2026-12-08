#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PID_FILE="$SCRIPT_DIR/.server.pid"

if [ -f "$PID_FILE" ]; then
  PID="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [ -n "$PID" ] && kill -0 "$PID" >/dev/null 2>&1; then
    kill "$PID"
    rm -f "$PID_FILE"
    echo "Stopped AI Language Transformer (PID $PID)."
    exit 0
  fi
  rm -f "$PID_FILE"
fi

if pkill -f "uvicorn app:app" >/dev/null 2>&1; then
  echo "Stopped AI Language Transformer."
else
  echo "AI Language Transformer is not currently running."
fi
