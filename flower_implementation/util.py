"""Deterministic data splitting and honest multiclass metrics for Flower."""

import numpy as np
from sklearn.metrics import confusion_matrix

LABELS = (0, 1, 2, 3)
ANOMALIES = {1: "spike", 2: "season", 3: "outlier"}
MODELS = ("logistic", "ffnn", "conv1d", "rnn", "lstm", "gru", "hybrid")


def validate_labels(y):
    y = np.asarray(y)
    if y.ndim != 1 or y.dtype.kind not in "iuf" or not np.isin(y, LABELS).all():
        raise ValueError("Expected one-dimensional integer class labels 0–3.")
    return y.astype(np.int64)


def split_indices(y, seed=42):
    """Return disjoint train, validation and test indices.

    Stratify within each class, keeping tiny classes in training if there
    are insufficient examples for three splits. Validation influences
    aggregation; test data must not influence model selection or weights.
    """
    y = validate_labels(y)
    rng = np.random.default_rng(seed)
    train, validation, test = [], [], []
    for label in LABELS:
        indices = rng.permutation(np.flatnonzero(y == label))
        n = len(indices)
        if n < 3:
            train.extend(indices)
            continue
        heldout = min(max(1, int(round(n * 0.15))), (n - 1) // 2)
        validation.extend(indices[:heldout])
        test.extend(indices[heldout:2 * heldout])
        train.extend(indices[2 * heldout:])
    if not train or not validation or not test:
        raise ValueError("Partition is too small for disjoint train/validation/test splits.")
    return tuple(rng.permutation(indices) for indices in (train, validation, test))


def reshape_for_model(X, model):
    if model == "conv1d":
        return X[..., np.newaxis]
    if model in ("rnn", "lstm", "gru", "hybrid"):
        return X[:, np.newaxis, :]
    return X


def summarize_confusion(matrix):
    """Compute metrics from counts; undefined class metrics are zero."""
    matrix = np.asarray(matrix)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all() or
            np.any(matrix < 0) or np.any(matrix != np.floor(matrix))):
        raise ValueError("Expected a non-negative 4-by-4 confusion matrix.")
    diagonal = matrix.diagonal()
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    recall = np.divide(diagonal, support, out=np.zeros(4), where=support != 0)
    precision = np.divide(diagonal, predicted, out=np.zeros(4), where=predicted != 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(4), where=(precision + recall) != 0)
    total = matrix.sum()
    anomaly_total = support[1:].sum()
    metrics = {
        "accuracy": float(diagonal.sum() / total) if total else 0.0,
        "macro_f1": float(f1.mean()),
        "anomaly_recall": float(matrix[1:, 1:].sum() / anomaly_total) if anomaly_total else 0.0,
        "majority_baseline": float(support.max() / total) if total else 0.0,
    }
    for label, name in {0: "normal", **ANOMALIES}.items():
        metrics[f"precision_{name}"] = float(precision[label])
        metrics[f"recall_{name}"] = float(recall[label])
        metrics[f"support_{name}"] = int(support[label])
    for row in LABELS:
        for col in LABELS:
            metrics[f"cm_{row}_{col}"] = int(matrix[row, col])
    return metrics


def classification_metrics(y_true, y_pred):
    return summarize_confusion(
        confusion_matrix(validate_labels(y_true), validate_labels(y_pred), labels=LABELS)
    )


def aggregate_evaluation(metrics):
    """Pool confusion counts rather than averaging per-client F1 scores."""
    matrix = np.zeros((4, 4), dtype=np.int64)
    for _, client_metrics in metrics:
        for row in LABELS:
            for col in LABELS:
                value = client_metrics[f"cm_{row}_{col}"]
                if not isinstance(value, (int, np.integer)) or value < 0:
                    raise ValueError("Confusion counts must be non-negative integers.")
                matrix[row, col] += value
    return summarize_confusion(matrix)


def validate_partition_splits(size, train, validation):
    """Check explicit preprocessing splits are complete, disjoint and non-empty."""
    train, validation = np.asarray(train), np.asarray(validation)
    for indices in (train, validation):
        if (indices.ndim != 1 or not len(indices) or
                not np.issubdtype(indices.dtype, np.integer) or
                (indices < 0).any() or (indices >= size).any()):
            raise ValueError("Invalid train/validation indices in client partition.")
    if not np.array_equal(np.sort(np.concatenate((train, validation))), np.arange(size)):
        raise ValueError("Train/validation indices must be disjoint and cover the partition.")
    return train, validation


def load_client_partition(path, seed=42):
    """Load a numeric client NPZ and reject inconsistent or unsafe data."""
    with np.load(path, allow_pickle=False) as data:
        X, y = data["X"].astype(np.float32), validate_labels(data["y"])
        if X.ndim != 2 or not X.shape[1] or len(X) != len(y) or not np.isfinite(X).all():
            raise ValueError("Expected finite two-dimensional features and matching labels.")
        if "train_indices" in data or "validation_indices" in data:
            if not {"train_indices", "validation_indices"} <= set(data.files):
                raise ValueError("Expected both explicit split arrays.")
            train, validation = validate_partition_splits(len(y), data["train_indices"],
                                                          data["validation_indices"])
        else:
            # Historical client arrays: deterministic fallback, not an independent benchmark.
            train, validation, _ = split_indices(y, seed)
    return X, y, train, validation
