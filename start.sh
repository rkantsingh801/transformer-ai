#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

HOST="${TRANSLATOR_HOST:-127.0.0.1}"
PORT="${TRANSLATOR_PORT:-8000}"
VENV_DIR="$SCRIPT_DIR/.venv"
VENV_PY="$VENV_DIR/bin/python"
PID_FILE="$SCRIPT_DIR/.server.pid"
LOG_FILE="$SCRIPT_DIR/app.log"

open_browser() {
  local url="$1"
  if command -v xdg-open >/dev/null 2>&1; then
    nohup xdg-open "$url" >/dev/null 2>&1 < /dev/null &
  elif command -v gio >/dev/null 2>&1; then
    nohup gio open "$url" >/dev/null 2>&1 < /dev/null &
  elif command -v sensible-browser >/dev/null 2>&1; then
    nohup sensible-browser "$url" >/dev/null 2>&1 < /dev/null &
  fi
}

notify_user() {
  local title="$1"
  local body="$2"
  if command -v notify-send >/dev/null 2>&1; then
    notify-send "$title" "$body" >/dev/null 2>&1 || true
  fi
}

is_app_healthy() {
  local url="$1"
  python3 - "$url" <<'PY' >/dev/null 2>&1
import sys, urllib.request
with urllib.request.urlopen(sys.argv[1] + "/api/health", timeout=1.5) as resp:
    sys.exit(0 if resp.status == 200 else 1)
PY
}

is_port_in_use() {
  local host="$1"
  local port="$2"
  python3 - "$host" "$port" <<'PY' >/dev/null 2>&1
import socket, sys
s = socket.socket()
s.settimeout(0.5)
try:
    s.connect((sys.argv[1], int(sys.argv[2])))
    sys.exit(0)
except OSError:
    sys.exit(1)
finally:
    s.close()
PY
}

# If an instance of this app is already running on HOST:PORT, just open it in the browser.
if is_app_healthy "http://${HOST}:${PORT}"; then
  URL="http://${HOST}:${PORT}"
  notify_user "AI Language Transformer" "Already running at ${URL}"
  open_browser "$URL"
  if [ -t 1 ]; then
    echo "AI Language Transformer is already running at $URL"
  fi
  exit 0
fi

# Find a free port if the default port is used by another service.
while is_port_in_use "$HOST" "$PORT"; do
  PORT=$((PORT + 1))
done
URL="http://${HOST}:${PORT}"

# Bootstrap virtual environment and dependencies if missing.
if [ ! -x "$VENV_PY" ]; then
  notify_user "AI Language Transformer" "Setting up Python environment (first run)..."
  python3 -m venv "$VENV_DIR"
  "$VENV_DIR/bin/pip" install --upgrade pip
  "$VENV_DIR/bin/pip" install -r "$SCRIPT_DIR/requirements.txt"
elif ! "$VENV_PY" -c "import fastapi, uvicorn, transformers, ctranslate2" >/dev/null 2>&1; then
  notify_user "AI Language Transformer" "Installing missing Python packages..."
  "$VENV_DIR/bin/pip" install -r "$SCRIPT_DIR/requirements.txt"
fi

# Stop any stale previous instance tracked by PID_FILE.
if [ -f "$PID_FILE" ]; then
  OLD_PID="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [ -n "$OLD_PID" ] && kill -0 "$OLD_PID" >/dev/null 2>&1; then
    kill "$OLD_PID" >/dev/null 2>&1 || true
    sleep 1
  fi
  rm -f "$PID_FILE"
fi

# Always run detached so closing a terminal window never kills the server.
nohup "$VENV_PY" -m uvicorn app:app --host "$HOST" --port "$PORT" > "$LOG_FILE" 2>&1 < /dev/null &
SERVER_PID=$!
echo "$SERVER_PID" > "$PID_FILE"

for _ in $(seq 1 60); do
  if ! kill -0 "$SERVER_PID" >/dev/null 2>&1; then
    notify_user "AI Language Transformer" "Server exited unexpectedly. Check app.log."
    if [ -t 1 ]; then
      echo "Server exited unexpectedly. Last log lines:"
      tail -n 20 "$LOG_FILE" || true
    fi
    exit 1
  fi
  if is_app_healthy "$URL"; then
    open_browser "$URL"
    notify_user "AI Language Transformer" "Started at ${URL}"
    if [ -t 1 ]; then
      echo "=============================================="
      echo "  AI Language Transformer (EN / HI / MR)"
      echo "  URL:  $URL"
      echo "  PID:  $SERVER_PID"
      echo "  Log:  $LOG_FILE"
      echo "  Stop: ./stop.sh"
      echo "=============================================="
    fi
    exit 0
  fi
  sleep 0.5
done

notify_user "AI Language Transformer" "Timed out waiting to start. Check app.log."
if [ -t 1 ]; then
  echo "Timed out waiting for $URL. Check $LOG_FILE."
fi
exit 1
