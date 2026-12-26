#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
MODEL="${MODEL:-ffnn}"
STRATEGY="${STRATEGY:-weighted}"
ROUNDS="${ROUNDS:-3}"
CLIENTS="${CLIENTS:-3}"
PORT="${PORT:-8080}"
DATA_DIR="${DATA_DIR:-processed/ausgrid}"
OUTPUT="${OUTPUT:-results/global_model.npz}"
if ! [[ "$CLIENTS" =~ ^[1-9][0-9]*$ ]]; then
  echo "CLIENTS must be a positive integer" >&2; exit 2
fi
for cert in ca_crt server_crt server_key; do
  [[ -s "certs/${cert}.pem" ]] || { echo "Generate TLS certificates first: bash flower_implementation/generate_certs.sh" >&2; exit 2; }
done
for ((i=0; i<CLIENTS; i++)); do
  [[ -s "$DATA_DIR/client_$i.npz" ]] || { echo "Missing $DATA_DIR/client_$i.npz; run preprocessing first." >&2; exit 2; }
done
"$PYTHON" -c 'import tensorflow, flwr' || { echo "Install requirements.txt first." >&2; exit 2; }
mkdir -p results/logs
pids=()
cleanup() {
  if (("${#pids[@]}")); then kill "${pids[@]}" 2>/dev/null || true; fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
"$PYTHON" -m flower_implementation.flower_server_ssl --host 127.0.0.1 --port "$PORT" --model "$MODEL" --strategy "$STRATEGY" --rounds "$ROUNDS" --min_available "$CLIENTS" --output "$OUTPUT" > results/logs/server.log 2>&1 &
pids+=("$!")
# Wait until the listening socket opens rather than guessing a startup delay.
"$PYTHON" - "$PORT" "${pids[0]}" <<'PY'
import os, socket, sys, time
port, pid = map(int, sys.argv[1:])
for _ in range(120):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        raise SystemExit("Server exited; see results/logs/server.log")
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            break
    except OSError:
        time.sleep(0.5)
else:
    raise SystemExit("Server startup timed out; see results/logs/server.log")
PY
for ((i=0; i<CLIENTS; i++)); do
  "$PYTHON" -m flower_implementation.flower_client_ssl --server "127.0.0.1:$PORT" --data "$DATA_DIR/client_$i.npz" --model "$MODEL" > "results/logs/client_$i.log" 2>&1 &
  pids+=("$!")
done
# If any process fails, terminate only the processes launched by this script.
for ((remaining=${#pids[@]}; remaining>0; remaining--)); do
  if ! wait -n; then echo "Flower process failed; inspect results/logs/" >&2; exit 1; fi
done
echo "Training completed. Checkpoint: $OUTPUT"
