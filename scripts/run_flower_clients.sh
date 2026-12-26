#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
: "${SERVER_ADDR:?Set SERVER_ADDR to the TLS server hostname and port}"
CLIENT_INDEX="${CLIENT_INDEX:-0}"
python3 flower_implementation/flower_client_ssl.py --server "$SERVER_ADDR" --data "processed/ausgrid/client_${CLIENT_INDEX}.npz" --model ffnn "$@"
