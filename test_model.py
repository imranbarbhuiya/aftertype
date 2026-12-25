# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Offline numerical checks. Run with uv run --python 3.13 test_model.py."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import checkpoint
import train


class ModelTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.params = train.initialize(rng)
        self.tokens = rng.integers(train.V, size=(3, train.T))
        # Repeated contexts exercise gradient accumulation for shared embeddings.
        self.tokens[1] = self.tokens[0]
        self.tokens[2, :-1] = 0

    def test_checkpoint(self):
        self.params["up"][:, 0] = 0
        with TemporaryDirectory() as folder:
            path = Path(folder) / "weights.json"
            checkpoint.save(self.params, path)
            encoded, loaded = checkpoint.read(path), checkpoint.load(path)

        self.assertEqual(loaded.keys(), self.params.keys())
        self.assertIn("scale", encoded["up"])
        for name, original in self.params.items():
            with self.subTest(tensor=name):
                entry = encoded[name]
                self.assertEqual(original.shape, loaded[name].shape)
                if "scale" not in entry:
                    np.testing.assert_allclose(loaded[name], original, atol=1e-8)
                    continue
                codes = np.asarray(entry["values"])
                scale = np.asarray(entry["scale"])
                self.assertTrue(np.issubdtype(codes.dtype, np.integer))
                self.assertLessEqual(np.abs(codes).max(), 127)
                self.assertEqual(scale.shape, original.shape[1:])
                self.assertTrue(np.all(np.isfinite(scale) & (scale > 0)))
                self.assertTrue(np.all(np.abs(loaded[name] - original) <= scale / 2 + 1e-12))

    def test_last_query_attention(self):
        p, tokens = self.params, self.tokens
        probs, attention = train.forward(p, tokens)
        self.assertEqual(probs.shape, (len(tokens), train.V))
        self.assertEqual(attention.shape, (len(tokens), train.T, train.H))
        for distribution in (probs, attention):
            self.assertTrue(np.all(distribution >= 0))
            np.testing.assert_allclose(distribution.sum(axis=1), 1, atol=1e-6)
        query = p["q"][tokens[:, -1], None]
        scores = (query * p["k"][tokens]).sum(axis=-1) / np.sqrt(train.D) + p["pos"]
        expected = np.exp(scores)
        np.testing.assert_allclose(
            attention, expected / expected.sum(axis=1, keepdims=True), atol=1e-6
        )

    def test_gradients(self):
        params = {k: v.astype(float) for k, v in self.params.items()}
        targets = np.arange(len(self.tokens)) % train.V

        def evaluate():
            # The training pass returns gradients only. Observe its final softmax
            # to measure cross-entropy with the same dropout mask at every probe.
            softmax = train.softmax

            def observe(x, axis):
                nonlocal probs
                probs = softmax(x, axis)
                return probs

            probs = None
            with patch.object(train, "softmax", observe):
                grads = train.forward(params, self.tokens, targets, rng=np.random.default_rng(7))
            return -np.log(probs[np.arange(len(targets)), targets]).mean(), grads

        _, grads = evaluate()
        self.assertEqual(grads.keys(), params.keys())
        epsilon = 1e-6
        for name, tensor in params.items():
            with self.subTest(tensor=name):
                grad = grads[name]
                self.assertEqual(grad.shape, tensor.shape)
                # Probe an active entry even in a sparsely selected pair table.
                index = np.unravel_index(np.abs(grad).argmax(), grad.shape)
                self.assertNotEqual(grad[index], 0)
                original = tensor[index]
                tensor[index] = original + epsilon
                plus, _ = evaluate()
                tensor[index] = original - epsilon
                minus, _ = evaluate()
                tensor[index] = original
                numerical = (plus - minus) / (2 * epsilon)
                np.testing.assert_allclose(grad[index], numerical, rtol=1e-5, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
