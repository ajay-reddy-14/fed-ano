import tempfile
import unittest
from pathlib import Path

import numpy as np

from flower_implementation.aggregation import (
    calc_weight, compute_divergence, load_checkpoint, save_checkpoint, weighted_parameters,
)
from flower_implementation.util import aggregate_evaluation, classification_metrics, split_indices


class MetricsTests(unittest.TestCase):
    def test_majority_predictions_do_not_invent_recall(self):
        metrics = classification_metrics([0, 0, 1, 2, 3], [0, 0, 0, 0, 0])
        self.assertEqual(metrics["accuracy"], 0.4)
        self.assertEqual(metrics["anomaly_recall"], 0.0)
        self.assertEqual(metrics["recall_spike"], 0.0)
        self.assertEqual(metrics["precision_outlier"], 0.0)

    def test_pool_counts(self):
        a = classification_metrics([0, 0, 1], [0, 1, 1])
        b = classification_metrics([0, 2, 3], [0, 0, 2])
        pooled = aggregate_evaluation([(3, a), (3, b)])
        expected = classification_metrics([0, 0, 1, 0, 2, 3], [0, 1, 1, 0, 0, 2])
        self.assertEqual(pooled, expected)

    def test_split_disjoint_and_reproducible(self):
        y = np.repeat(np.arange(4), [100, 20, 20, 20])
        first = split_indices(y, 123)
        second = split_indices(y, 123)
        for left, right in zip(first, second):
            np.testing.assert_array_equal(left, right)
            self.assertEqual(set(y[left]), {0, 1, 2, 3})
        np.testing.assert_array_equal(np.sort(np.concatenate(first)), np.arange(len(y)))

    def test_rare_classes_remain_in_training(self):
        y = np.array([0] * 30 + [1, 2, 2])
        train, validation, test = split_indices(y)
        self.assertTrue({30, 31, 32}.issubset(train))
        self.assertTrue(np.all(y[validation] == 0))
        self.assertTrue(np.all(y[test] == 0))

    def test_tiny_partition_fails_clearly(self):
        with self.assertRaises(ValueError):
            split_indices([0, 1])

    def test_invalid_labels(self):
        with self.assertRaises(ValueError):
            classification_metrics([0, 4], [0, 0])


class AggregationTests(unittest.TestCase):
    def test_weight_validation_recall_changes_influence(self):
        poor = classification_metrics([0, 0, 1, 2, 3], [0, 0, 0, 0, 0])
        strong = classification_metrics([0, 0, 1, 2, 3], [0, 0, 1, 2, 3])
        self.assertGreater(calc_weight(strong, 0.5), calc_weight(poor, 0.5))
        self.assertAlmostEqual(calc_weight(strong, 0), 1.0)
        with self.assertRaises(KeyError):
            calc_weight({}, 0)

    def test_unsupported_classes_excluded_from_recall_score(self):
        metrics = classification_metrics([0, 1], [0, 1])
        self.assertAlmostEqual(calc_weight(metrics, 0), 1.0)

    def test_weighted_parameters(self):
        arrays = [[np.array([1., 3.])], [np.array([5., 7.])]]
        result, influence = weighted_parameters(arrays, [1., 3.])
        np.testing.assert_allclose(influence, [0.25, 0.75])
        np.testing.assert_allclose(result[0], [4., 6.])
        result, influence = weighted_parameters(arrays, [0., 0.])
        np.testing.assert_allclose(result[0], [3., 5.])
        np.testing.assert_allclose(influence, [0.5, 0.5])

    def test_shape_mismatch(self):
        with self.assertRaises(ValueError):
            compute_divergence([np.zeros(2)], [np.zeros(3)])
        with self.assertRaises(ValueError):
            compute_divergence([np.zeros(2)], [np.zeros(2), np.zeros(2)])

    def test_bad_weights_rejected(self):
        with self.assertRaises(ValueError):
            weighted_parameters([[np.ones(2)]], [float("nan")])
        with self.assertRaises(ValueError):
            compute_divergence([np.array([float("nan")])], [np.zeros(1)])

    def test_checkpoint_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "global.npz"
            original = [np.ones((3, 4)), np.zeros(4)]
            save_checkpoint(p, original, "logistic", 3)
            arch, dim, restored = load_checkpoint(p)
            self.assertEqual((arch, dim), ("logistic", 3))
            for left, right in zip(original, restored):
                np.testing.assert_array_equal(left, right)


if __name__ == "__main__":
    unittest.main()
