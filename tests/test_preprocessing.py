import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from flower_implementation.util import load_client_partition, validate_partition_splits
from preprocessing.preprocess_ausgrid import (
    build_features_labels, chronological_split, inject_anomalies,
    load_ausgrid_summary, prepare_partitions, simulate_daily_series,
)


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.groups = pd.DataFrame({"LGA": ["a", "b", "c"], "res_mwh_2011": [100, 200, 300]})
        self.df = simulate_daily_series(self.groups, days=30, anomaly_frac=0.1)

    def test_chronological_split(self):
        train, validation, test = chronological_split(self.df)
        np.testing.assert_array_equal(np.sort(np.concatenate((train, validation, test))),
                                      np.arange(len(self.df)))
        for lga in self.groups.LGA:
            days = []
            for indices in (train, validation, test):
                subset = self.df.iloc[indices]
                days.append(subset.loc[subset["LGA"] == lga, "day_of_year"])
            self.assertLess(days[0].max(), days[1].min())
            self.assertLess(days[1].max(), days[2].min())

    def test_scaler_does_not_fit_test_or_validation(self):
        train, validation, test = chronological_split(self.df)
        _, _, original = build_features_labels(self.df, train)
        changed = self.df.copy()
        changed.loc[np.concatenate((validation, test)), "GC"] *= 1000000
        _, _, altered = build_features_labels(changed, train)
        np.testing.assert_array_equal(original.mean_, altered.mean_)
        np.testing.assert_array_equal(original.scale_, altered.scale_)

    def test_zero_anomaly_fraction(self):
        df = inject_anomalies(self.df, 0, np.random.default_rng(42))
        self.assertEqual(df["anomaly_type"].sum(), 0)
        self.assertEqual(df["is_anomaly"].sum(), 0)

    def test_invalid_fraction_and_client_count(self):
        with self.assertRaises(ValueError):
            inject_anomalies(self.df, -0.1, np.random.default_rng(42))
        with tempfile.TemporaryDirectory() as out:
            for n in (0, 4):
                with self.assertRaises(ValueError):
                    prepare_partitions(self.df, n, out)

    def test_partition_round_trip_and_no_test_rows_in_clients(self):
        with tempfile.TemporaryDirectory() as out:
            prepare_partitions(self.df, 3, out)
            _, _, test = chronological_split(self.df)
            counts = 0
            for path in Path(out).glob("client_*.npz"):
                X, y, train, val = load_client_partition(path)
                counts += len(X)
                self.assertEqual(len(train) + len(val), len(y))
            with np.load(Path(out) / "test_set.npz", allow_pickle=False) as data:
                self.assertEqual(len(data["X"]), len(test))
                self.assertEqual(counts + len(data["X"]), len(self.df))
            with self.assertRaises(ValueError):
                prepare_partitions(self.df, 3, out)

    def test_reject_overlapping_or_missing_indices(self):
        for train, val in [([0, 1], [1, 2]), ([0], [2]), ([0, 1], [3]), ([], [0, 1, 2])]:
            with self.assertRaises(ValueError):
                validate_partition_splits(3, train, val)

    def test_real_csv(self):
        df = load_ausgrid_summary(str(Path(__file__).resolve().parents[1] / "data/ausgrid.csv"))
        self.assertGreater(len(df), 3)
        self.assertTrue((df.res_mwh_2011 > 0).all())


if __name__ == "__main__":
    unittest.main()
