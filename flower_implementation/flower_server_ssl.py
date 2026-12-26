"""Flower server with selectable aggregation and consistent model checkpoints."""

import argparse
import sys
from pathlib import Path

import flwr as fl
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server import ServerConfig
from flwr.server.strategy import FedAvg

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from flower_implementation.aggregation import (
    calc_weight, compute_divergence, save_checkpoint, weighted_parameters,
)
from flower_implementation.util import MODELS, aggregate_evaluation
from models.model_utils import get_model_by_name


class CheckpointFedAvg(FedAvg):
    """Keep the actual latest global model, including standard FedAvg runs."""

    def __init__(self, initial_weights, **kwargs):
        super().__init__(initial_parameters=ndarrays_to_parameters(initial_weights), **kwargs)
        self.global_params = [p.copy() for p in initial_weights]
        self.completed_rounds = 0

    def aggregate_fit(self, server_round, results, failures):
        for _, fit_res in results:
            compute_divergence(parameters_to_ndarrays(fit_res.parameters), self.global_params)
        parameters, metrics = super().aggregate_fit(server_round, results, failures)
        if parameters is not None:
            self.global_params = parameters_to_ndarrays(parameters)
            self.completed_rounds += 1
        return parameters, metrics


class WeightedFedAvg(CheckpointFedAvg):
    """Aggregate validation accuracy, anomaly recall, and model similarity."""

    def aggregate_fit(self, server_round, results, failures):
        if not results or (failures and not self.accept_failures):
            return None, {}
        params, scores = [], []
        for _, fit_res in results:
            local = parameters_to_ndarrays(fit_res.parameters)
            divergence = compute_divergence(local, self.global_params)
            score = calc_weight(fit_res.metrics, divergence)
            params.append(local)
            scores.append(score)
        self.global_params, influence = weighted_parameters(params, scores)
        self.completed_rounds += 1
        print(f"Round {server_round} normalized client influence: {influence}")
        metrics = aggregate_evaluation([(fit_res.num_examples, fit_res.metrics)
                                        for _, fit_res in results])
        return ndarrays_to_parameters(self.global_params), metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model", choices=MODELS, default="ffnn")
    parser.add_argument("--input-dim", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--min_available", type=int, default=3)
    parser.add_argument("--strategy", choices=["weighted", "fedavg"], default="weighted")
    parser.add_argument("--output", type=Path, default=Path("results/global_model.npz"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cert", type=Path, default=PROJECT_ROOT / "certs/server_crt.pem")
    parser.add_argument("--key", type=Path, default=PROJECT_ROOT / "certs/server_key.pem")
    parser.add_argument("--client_ca", type=Path, default=PROJECT_ROOT / "certs/ca_crt.pem")
    args = parser.parse_args()

    if min(args.input_dim, args.rounds, args.min_available) < 1 or not 1 <= args.port <= 65535:
        parser.error("input dimension, rounds, client count and port must be positive and valid")
    if args.output.suffix != ".npz":
        parser.error("output must end in .npz")
    import tensorflow as tf
    tf.keras.utils.set_random_seed(args.seed)
    initial = get_model_by_name(args.model, args.input_dim).get_weights()
    strategy_class = WeightedFedAvg if args.strategy == "weighted" else CheckpointFedAvg
    strategy = strategy_class(
        initial_weights=initial, fraction_fit=1.0, fraction_evaluate=1.0,
        min_fit_clients=args.min_available, min_evaluate_clients=args.min_available,
        min_available_clients=args.min_available,
        fit_metrics_aggregation_fn=aggregate_evaluation,
        evaluate_metrics_aggregation_fn=aggregate_evaluation,
    )
    fl.server.start_server(
        server_address=f"{args.host}:{args.port}",
        config=ServerConfig(num_rounds=args.rounds), strategy=strategy,
        certificates=(args.client_ca.read_bytes(), args.cert.read_bytes(), args.key.read_bytes()),
    )
    if strategy.completed_rounds:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        save_checkpoint(args.output, strategy.global_params, args.model, args.input_dim)
        print(f"Saved {args.model} checkpoint to {args.output}")
    else:
        raise RuntimeError("No successful aggregation; no checkpoint written.")


if __name__ == "__main__":
    main()
