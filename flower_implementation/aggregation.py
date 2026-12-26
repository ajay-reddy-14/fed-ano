"""Numerical helpers for the custom strategy (no Flower dependency)."""

import numpy as np

from flower_implementation.util import ANOMALIES


def compute_divergence(local, global_params):
    if len(local) != len(global_params):
        raise ValueError("Client model parameter count differs from server model.")
    if any(a.shape != b.shape for a, b in zip(local, global_params)):
        raise ValueError("Client model parameter shape differs from server model.")
    if any(not np.isfinite(a).all() for a in [*local, *global_params]):
        raise ValueError("Model contains non-finite parameters.")
    return float(sum(np.linalg.norm(a.astype(np.float64) - b.astype(np.float64))
                     for a, b in zip(local, global_params)))


def calc_weight(metrics, divergence):
    """Use real validation scores and ignore recall for absent classes."""
    accuracy = float(metrics["accuracy"])
    recalls = [
        float(metrics[f"recall_{name}"])
        for name in ANOMALIES.values()
        if metrics[f"support_{name}"] > 0
    ]
    components = [accuracy, *recalls]
    if any(not np.isfinite(v) or not 0 <= v <= 1 for v in components):
        raise ValueError("Validation metrics must be finite values in [0, 1].")
    if not np.isfinite(divergence) or divergence < 0:
        raise ValueError("Divergence must be finite and non-negative.")
    average_recall = float(np.mean(recalls)) if recalls else 0.0
    similarity = max(0., 1. - divergence / 10.)
    return 0.5 * accuracy + 0.4 * average_recall + 0.1 * similarity


def weighted_parameters(client_params, scores):
    if not client_params or len(client_params) != len(scores):
        raise ValueError("Expected matching non-empty client parameters and scores.")
    scores = np.asarray(scores, dtype=float)
    if np.any(~np.isfinite(scores)) or np.any(scores < 0):
        raise ValueError("Aggregation scores must be finite and non-negative.")
    if scores.ndim != 1:
        raise ValueError("Expected a one-dimensional score vector.")
    maximum = scores.max()
    scaled = scores / maximum if maximum else np.ones(len(scores))
    influence = scaled / scaled.sum()
    for params in client_params:
        compute_divergence(params, client_params[0])
    result = [
        sum((weight * params[i] for weight, params in zip(influence, client_params)),
            np.zeros_like(layer))
        for i, layer in enumerate(client_params[0])
    ]
    return result, influence


def save_checkpoint(path, params, model, input_dim):
    if not str(path).endswith(".npz") or input_dim < 1 or not params:
        raise ValueError("Expected an NPZ path, positive input dimension and model weights.")
    compute_divergence(params, params)
    np.savez_compressed(path, model=np.array(model), input_dim=np.array(input_dim),
                        **{f"weight_{i:04d}": array for i, array in enumerate(params)})


def load_checkpoint(path):
    with np.load(path, allow_pickle=False) as archive:
        model = str(archive["model"].item())
        input_dim = int(archive["input_dim"].item())
        keys = sorted(key for key in archive.files if key.startswith("weight_"))
        if not keys:
            raise ValueError("Checkpoint contains no model parameters.")
        if keys != [f"weight_{i:04d}" for i in range(len(keys))] or input_dim < 1:
            raise ValueError("Invalid checkpoint metadata or missing weight arrays.")
        params = [archive[key] for key in keys]
        compute_divergence(params, params)
        return model, input_dim, params
