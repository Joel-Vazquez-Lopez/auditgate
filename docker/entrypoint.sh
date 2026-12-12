#!/bin/sh
# Starts the model service on loopback, waits until it answers, then runs the Rust API in the foreground.
set -eu
uvicorn model_service.app:app --host 127.0.0.1 --port 8001 &
MODEL_PID=$!
trap 'kill $MODEL_PID 2>/dev/null || true' EXIT INT TERM
for i in $(seq 1 120); do
  python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8001/health')" 2>/dev/null && break
  sleep 1
done
exec auditgate serve --addr 0.0.0.0:3000 --corpus "$AUDITGATE_CORPUS" --policy "$AUDITGATE_POLICY" "$@"
