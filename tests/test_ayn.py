import unittest

import numpy as np

from ayn.augment import augment_batch, shift_image
from ayn.data import LABELS
from ayn.predict import format_top_k, predict_pixels, validate_pixels


class TestAugmentation(unittest.TestCase):
    def test_shift_moves_pixels_and_zero_fills(self):
        image = np.zeros(784, dtype=np.float32)
        image[0] = 1.0  # top-left corner
        shifted = shift_image(image, dx=2, dy=1).reshape(28, 28)
        self.assertEqual(shifted[1, 2], 1.0)
        self.assertEqual(shifted.sum(), 1.0)

    def test_shift_off_edge_drops_pixels(self):
        image = np.zeros(784, dtype=np.float32)
        image[27] = 1.0  # top-right corner
        self.assertEqual(shift_image(image, dx=2, dy=0).sum(), 0.0)

    def test_augment_preserves_shape_and_range(self):
        rng = np.random.default_rng(0)
        X = rng.random((16, 784), dtype=np.float32)
        augmented = augment_batch(X, seed=1)
        self.assertEqual(augmented.shape, X.shape)
        self.assertGreaterEqual(float(augmented.min()), 0.0)
        self.assertLessEqual(float(augmented.max()), 1.0)
        self.assertFalse(np.array_equal(augmented, X))


class TestLabelsAndFormatting(unittest.TestCase):
    def test_label_mapping(self):
        self.assertEqual(len(LABELS), 10)
        self.assertEqual(LABELS[0], "T-shirt/top")
        self.assertEqual(LABELS[7], "Sneaker")
        self.assertEqual(LABELS[9], "Ankle boot")

    def test_top_k_sorted_descending(self):
        probs = np.array([0.05, 0.60, 0.02, 0.01, 0.02,
                          0.10, 0.05, 0.10, 0.03, 0.02])
        top = format_top_k(probs, k=3)
        self.assertEqual(top[0]["label"], "Trouser")
        self.assertEqual([t["probability"] for t in top],
                         sorted((t["probability"] for t in top), reverse=True))


class _StubModel:
    def predict_proba(self, X):
        probs = np.full((len(X), 10), 0.02)
        probs[:, 8] = 0.82  # Bag
        return probs


class TestPredict(unittest.TestCase):
    def test_predict_on_synthetic_vector(self):
        result = predict_pixels(np.zeros(784), model=_StubModel())
        self.assertEqual(result["label"], "Bag")
        self.assertEqual(len(result["top_3"]), 3)
        self.assertAlmostEqual(result["top_3"][0]["probability"], 0.82, places=4)

    def test_raw_255_pixels_are_scaled(self):
        arr = validate_pixels([255] * 784)
        self.assertTrue(np.allclose(arr, 1.0))

    def test_wrong_length_rejected(self):
        with self.assertRaises(ValueError):
            validate_pixels([0.5] * 100)


if __name__ == "__main__":
    unittest.main()
