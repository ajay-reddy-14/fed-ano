"""Flower client: local training and validation (test set remains external)."""

import argparse
import sys
from pathlib import Path

import flwr as fl
from flwr.client import NumPyClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from flower_implementation.util import (
    MODELS, classification_metrics, reshape_for_model, load_client_partition, validate_labels,
)
from models.model_utils import get_model_by_name


class FlowerSmartGridClient(NumPyClient):
    def __init__(self, model, X, y, model_name, train, validation, batch_size=32, epochs=1):
        self.model = model
        self.X = reshape_for_model(X, model_name)
        self.y = validate_labels(y)
        self.train, self.validation = train, validation
        self.batch_size = batch_size
        self.epochs = epochs

    def get_parameters(self, config):
        return self.model.get_weights()

    def fit(self, parameters, config):
        self.model.set_weights(parameters)
        # A fresh optimizer prevents momentum from a previous global model
        # carrying into the next FedAvg local update.
        self.model.compile(optimizer=self.model.optimizer.__class__.from_config(
            self.model.optimizer.get_config()), loss=self.model.loss,
            metrics=["sparse_categorical_accuracy"])
        self.model.fit(self.X[self.train], self.y[self.train],
                       epochs=self.epochs, batch_size=self.batch_size, verbose=0)
        predictions = self.model.predict(self.X[self.validation], verbose=0).argmax(axis=1)
        metrics = classification_metrics(self.y[self.validation], predictions)
        return self.model.get_weights(), len(self.train), metrics

    def evaluate(self, parameters, config):
        self.model.set_weights(parameters)
        X, y = self.X[self.validation], self.y[self.validation]
        loss = self.model.evaluate(X, y, verbose=0, return_dict=True)["loss"]
        predictions = self.model.predict(X, verbose=0).argmax(axis=1)
        metrics = classification_metrics(y, predictions)
        print("Global validation:", {k: v for k, v in metrics.items() if not k.startswith("cm_")})
        return float(loss), len(y), metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="127.0.0.1:8080")
    parser.add_argument("--data", default="processed/ausgrid/client_0.npz")
    parser.add_argument("--model", choices=MODELS, default="ffnn")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ca", type=Path, default=PROJECT_ROOT / "certs/ca_crt.pem")
    args = parser.parse_args()

    import tensorflow as tf
    tf.keras.utils.set_random_seed(args.seed)
    if args.batch_size < 1 or args.epochs < 1:
        parser.error("batch_size and epochs must be positive")
    X, y, train, validation = load_client_partition(args.data, args.seed)
    client = FlowerSmartGridClient(get_model_by_name(args.model, X.shape[1]),
                                  X, y, args.model, train, validation,
                                  args.batch_size, args.epochs)
    fl.client.start_numpy_client(server_address=args.server, client=client,
                                 root_certificates=args.ca.read_bytes())


if __name__ == "__main__":
    main()
