"""Offline forward/backward checks; no MNIST download or full training."""

import unittest
import numpy as np
from mnist_benchmark import build_network


class NetworkTests(unittest.TestCase):
    def test_mlp_honors_hidden_layer_count(self):
        model = build_network("mlp", hidden_layers=2, units=16)
        self.assertEqual(len(model.layers), 3)
        probabilities = model(np.zeros((2, 784), dtype="float32")).numpy()
        self.assertEqual(probabilities.shape, (2, 10))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
        loss, accuracy = model.train_on_batch(np.zeros((2, 784), dtype="float32"), np.array([0, 1]))
        self.assertTrue(np.isfinite(loss))
        self.assertTrue(0 <= accuracy <= 1)

    def test_cnn_accepts_images_and_trains(self):
        model = build_network("cnn")
        images = np.zeros((2, 28, 28, 1), dtype="float32")
        self.assertEqual(model(images).shape, (2, 10))
        loss, accuracy = model.train_on_batch(images, np.array([0, 1]))
        self.assertTrue(np.isfinite(loss))
        self.assertTrue(0 <= accuracy <= 1)


if __name__ == "__main__":
    unittest.main()
