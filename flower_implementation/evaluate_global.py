"""Evaluate a new Flower checkpoint on an independent NPZ dataset."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flower_implementation.aggregation import load_checkpoint
from flower_implementation.util import classification_metrics, reshape_for_model, validate_labels
from models.model_utils import get_model_by_name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Independent evaluation NPZ with X and y")
    parser.add_argument("--weights", required=True, help="New server checkpoint")
    parser.add_argument("--output", help="Optional JSON report path")
    args = parser.parse_args()

    model_name, input_dim, weights = load_checkpoint(args.weights)
    with np.load(args.data, allow_pickle=False) as data:
        X, y = data["X"].astype(np.float32), validate_labels(data["y"])
    if X.ndim != 2 or X.shape[1] != input_dim or len(X) != len(y) or not len(y) or not np.isfinite(X).all():
        raise ValueError("Evaluation dataset does not match the checkpoint input.")
    model = get_model_by_name(model_name, input_dim)
    model.set_weights(weights)
    prediction = model.predict(reshape_for_model(X, model_name), verbose=0).argmax(axis=1)
    report = json.dumps({"model": model_name, **classification_metrics(y, prediction)}, indent=2)
    print(report)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
