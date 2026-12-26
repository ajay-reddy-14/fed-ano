#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for model in logistic ffnn conv1d rnn lstm gru; do
  python -m tff_implementation.tff_train --model "$model" --output "results/tff-$model.npz" "$@"
done
