#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
python3 flower_implementation/flower_server_ssl.py --model ffnn --rounds 10 --min_available 3 "$@"
