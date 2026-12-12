#!/bin/bash
# Runs the model service (loopback only) and the Rust API. If either stops, the container stops,
# so a restart policy can recover it.
set -eu
uvicorn model_service.app:app --host 127.0.0.1 --port 8001 &
trap 'kill $(jobs -p) 2>/dev/null || true' EXIT
trap 'exit 143' INT TERM
for _ in $(seq 1 120); do
  python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8001/health')" 2>/dev/null && break
  sleep 1
done
auditgate serve --addr 0.0.0.0:3000 --corpus "$AUDITGATE_CORPUS" --policy "$AUDITGATE_POLICY" "$@" &
wait -n
exit 1
