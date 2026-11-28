#!/usr/bin/env bash
# Local (non-Docker) launcher: three OS processes sharing one weight file.
set -euo pipefail
cd "$(dirname "$0")"

PY=${PYTHON:-python3}
DATA_DIR=${DATA_DIR:-$(pwd)/data}
mkdir -p "$DATA_DIR"
export MODEL_WEIGHTS="$DATA_DIR/weights.npz"

if [ ! -f "$MODEL_WEIGHTS" ]; then
  "$PY" app/init_weights.py "$MODEL_WEIGHTS"
fi

export PREFILL_URL=http://127.0.0.1:8001
export DECODE_URL=http://127.0.0.1:8002

PORT=8001 "$PY" app/prefill_app.py > /tmp/pf.log 2>&1 &
echo $! > /tmp/pd_pf.pid
PORT=8002 "$PY" app/decode_app.py > /tmp/dc.log 2>&1 &
echo $! > /tmp/pd_dc.pid
PORT=8000 "$PY" app/web_app.py > /tmp/web.log 2>&1 &
echo $! > /tmp/pd_web.pid

echo "prefill(:8001)=$(cat /tmp/pd_pf.pid) decode(:8002)=$(cat /tmp/pd_dc.pid) web(:8000)=$(cat /tmp/pd_web.pid)"
trap 'bash stop_local.sh' EXIT
wait
