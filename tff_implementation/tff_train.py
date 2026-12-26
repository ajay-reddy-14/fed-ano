"""Experimental TFF 0.71 simulation using the same chronological train partitions."""
import argparse
from pathlib import Path
import sys

import numpy as np
import tensorflow as tf
import tensorflow_federated as tff

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from flower_implementation.aggregation import save_checkpoint
from flower_implementation.util import MODELS, load_client_partition, reshape_for_model
from models.model_utils import get_model_by_name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=ROOT / "processed/ausgrid")
    parser.add_argument("--model", choices=MODELS, default="ffnn")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--clients_per_round", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--local_epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("results/tff_model.npz"))
    args = parser.parse_args()
    if min(args.rounds, args.clients_per_round, args.batch_size, args.local_epochs) < 1:
        parser.error("Rounds, client count, batch size and epochs must be positive.")
    files = sorted(args.processed.glob("client_*.npz"))
    if not files:
        parser.error("No client partitions found. Run Ausgrid preprocessing first.")
    tf.keras.utils.set_random_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    datasets = []
    input_dim = None
    for file in files:
        X, y, train, _ = load_client_partition(file, args.seed)
        if input_dim is None:
            input_dim = X.shape[1]
        if X.shape[1] != input_dim:
            raise ValueError("Client feature dimensions do not match.")
        ds = tf.data.Dataset.from_tensor_slices(
            (reshape_for_model(X[train], args.model), y[train].astype(np.int32)))
        ds = ds.shuffle(len(train), seed=args.seed).batch(args.batch_size).repeat(args.local_epochs)
        datasets.append(ds)

    def model_fn():
        return tff.learning.models.from_keras_model(
            tf.keras.models.clone_model(get_model_by_name(args.model, input_dim)),
            input_spec=datasets[0].element_spec,
            loss=tf.keras.losses.SparseCategoricalCrossentropy(),
            metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
        )

    process = tff.learning.algorithms.build_weighted_fed_avg(
        model_fn=model_fn,
        client_optimizer_fn=lambda: tf.keras.optimizers.Adam(1e-3),
        server_optimizer_fn=lambda: tf.keras.optimizers.SGD(1.0),
    )
    state = process.initialize()
    for round_num in range(1, args.rounds + 1):
        indices = rng.choice(len(datasets), size=min(args.clients_per_round, len(datasets)), replace=False)
        result = process.next(state, [datasets[i] for i in indices])
        state = result.state
        print(f"Round {round_num}: {result.metrics}")
    model = get_model_by_name(args.model, input_dim)
    process.get_model_weights(state).assign_weights_to(model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(args.output, model.get_weights(), args.model, input_dim)


if __name__ == "__main__":
    main()
