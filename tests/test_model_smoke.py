"""Optional Keras/Flower smoke tests, enabled in CI with the full dependencies."""
import importlib.util
import unittest

import numpy as np

from flower_implementation.util import MODELS, reshape_for_model

HAS_STACK = all(importlib.util.find_spec(name) is not None for name in ("tensorflow", "flwr"))


@unittest.skipUnless(HAS_STACK, "TensorFlow and Flower are not installed")
class ModelSmokeTests(unittest.TestCase):
    def test_every_model_builds_and_predicts(self):
        from models.model_utils import get_model_by_name

        for name in MODELS:
            with self.subTest(model=name):
                model = get_model_by_name(name, 3)
                out = model(reshape_for_model(np.ones((4, 3), dtype=np.float32), name),
                            training=False).numpy()
                self.assertEqual(out.shape, (4, 4))
                np.testing.assert_allclose(out.sum(axis=1), 1, atol=1e-5)

    def test_client_training_and_validation(self):
        from flower_implementation.flower_client_ssl import FlowerSmartGridClient
        from models.model_utils import get_model_by_name

        X = np.random.default_rng(42).normal(size=(24, 3)).astype(np.float32)
        y = np.tile(np.arange(4), 6)
        model = get_model_by_name("logistic", 3)
        client = FlowerSmartGridClient(model, X, y, "logistic", np.arange(16), np.arange(16, 24))
        params, count, metrics = client.fit(model.get_weights(), {})
        self.assertEqual(count, 16)
        self.assertEqual(sum(metrics[f"cm_{r}_{c}"] for r in range(4) for c in range(4)), 8)
        _, n, metrics = client.evaluate(params, {})
        self.assertEqual(n, 8)


if __name__ == "__main__":
    unittest.main()
