"""Offline regression tests for the custom classifiers and model wiring."""

import unittest
import io
from contextlib import redirect_stderr
from unittest.mock import patch

import numpy as np

from mnist_benchmark import AdaBoost, DecisionStump, MulticlassAdaBoost, main


class AdaBoostTests(unittest.TestCase):
    def setUp(self):
        self.X = np.array([[0.0], [0.1], [0.9], [1.0]])
        self.y = np.array([-1, -1, 1, 1])

    def test_stump_polarity_and_boundary(self):
        X = np.array([[0.0], [0.5], [1.0]])
        np.testing.assert_array_equal(DecisionStump(0, 0.5, 1).predict(X), [-1, 1, 1])
        np.testing.assert_array_equal(DecisionStump(0, 0.5, -1).predict(X), [1, 1, -1])

    def test_perfect_stump_has_finite_weight(self):
        model = AdaBoost(10, 100, seed=2).fit(self.X, self.y)
        np.testing.assert_array_equal(model.predict(self.X), self.y)
        self.assertTrue(np.all(np.isfinite(model.alphas)))
        self.assertEqual(len(model.stumps), 1)

    def test_refitting_resets_ensemble_and_rng(self):
        model = AdaBoost(8, 20, seed=7).fit(self.X, self.y)
        initial = model.decision_function(self.X).copy()
        count = len(model.stumps)
        model.fit(self.X, self.y)
        self.assertEqual(count, len(model.stumps))
        np.testing.assert_array_equal(initial, model.decision_function(self.X))

    def test_sampled_search_accepts_small_datasets(self):
        model = AdaBoost(5, 100, search=True).fit(self.X, self.y)
        np.testing.assert_array_equal(model.predict(self.X), self.y)

    def test_uninformative_features_produce_binary_labels(self):
        model = AdaBoost(3, 5).fit(np.zeros((4, 1)), self.y)
        self.assertTrue(np.all(np.isin(model.predict(np.zeros((4, 1))), [-1, 1])))

    def test_invalid_training_inputs(self):
        for X, y in [(self.X, [0, 0, 1, 1]), (self.X, [1]),
                     (np.array([[np.nan]]), [1]), (np.array([[2.0]]), [1])]:
            with self.subTest(X=X, y=y), self.assertRaises(ValueError):
                AdaBoost().fit(X, y)

    def test_unfitted_prediction_fails_clearly(self):
        with self.assertRaisesRegex(ValueError, "Fit"):
            AdaBoost().predict(self.X)

    def test_multiclass_maps_labels_and_passes_parameters(self):
        X = np.tile(np.eye(3), (10, 1))
        y = np.tile([2, 5, 9], 10)
        model = MulticlassAdaBoost(n_estimators=7, candidates=80, seed=5).fit(X, y)
        np.testing.assert_array_equal(model.predict(X), y)
        self.assertEqual(len(model.classifiers_), 3)
        self.assertTrue(all(c.n_estimators == 7 and c.candidates == 80 for c in model.classifiers_))

    def test_cli_rejects_bad_values_before_download(self):
        with patch("mnist_benchmark.load_mnist") as loader:
            for arguments in [["--epochs", "0"], ["--digit", "10"], ["--seed", "-1"]]:
                with self.subTest(arguments=arguments), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    main(arguments)
            loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
