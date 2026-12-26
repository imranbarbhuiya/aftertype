# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Independent algebra and state checks for the online associative network."""

import unittest

import numpy as np

from learn.char_model import ALPHABET
from learn.online_model import (
    CAPACITY,
    FEATURES,
    KNOWN,
    NOVEL,
    RIDGE,
    D,
    hidden,
    initial,
    padded,
    predict,
    train,
)


def quantize(state, scale):
    s, weights, count = state
    return np.rint(s * scale) / scale, np.rint(weights * scale) / scale, count


class OnlineTests(unittest.TestCase):
    def test_character_positions_and_features(self):
        self.assertEqual(padded("A w,.'!").tolist(), [1, 27, 23, 29, 28, 30, 31, 0])
        self.assertEqual(padded("ABCDEFGH").tolist(), list(range(1, 9)))
        self.assertEqual(FEATURES.shape, (D, 9))
        expected = np.sin(FEATURES[:, 0] + 2 * FEATURES[:, 1] + FEATURES[:, 8])
        np.testing.assert_allclose(hidden("Ab"), expected)
        for text in ("", "abcdefghi", "hi?", "ß", "a\n"):
            with self.assertRaises(ValueError):
                train(initial(), text, "x")
            with self.assertRaises(ValueError):
                train(initial(), "x", text)
            with self.assertRaises(ValueError):
                predict(initial(), text)

    def test_learn_and_correct(self):
        for scale in [2**18, 2**20]:
            state = initial()
            self.assertIsNone(predict(state, "Lily"))
            expected = {}
            for key, value in [
                ("Lily", "kite"),
                ("Max", "Ball"),
                ("Mia", "apple"),
                ("Ben", "moon"),
                ("lily", "sun"),
            ]:
                state = quantize(train(state, key, value), scale)
                expected[key.lower()] = value.lower()
                self.assertEqual(state[2], len(expected))
                self.assertIsNone(predict(state, "Sam"))
                for old_key, old_value in expected.items():
                    self.assertEqual(predict(state, old_key), old_value)

    def test_inverse_covariance_and_normalized_write(self):
        state = initial()
        gram = np.eye(D) * RIDGE
        for key in ["ape", "bat", "cat", "dog", "ant"]:
            h = hidden(key)
            gram += np.outer(h, h)
            state = train(state, key, "az, .!'s")
            s, weights, _ = state
            np.testing.assert_allclose(s @ gram, np.eye(D) * RIDGE, atol=1e-13)
            np.testing.assert_allclose(s, s.T)
            np.testing.assert_allclose(weights @ h, padded("az, .!'s") / 31)
        updated = train(state, "dog", "cat")
        np.testing.assert_array_equal(updated[0], state[0])
        self.assertEqual(predict(state, "dog"), "az, .!'s")
        self.assertEqual(predict(updated, "dog"), "cat")

    def test_ambiguous_direction(self):
        # Construct a state in the gap between correction and admission.
        h = hidden("a")
        s = np.eye(D) * ((KNOWN + NOVEL) / 2) / (h @ h)
        state = s, np.zeros((8, D)), 1
        self.assertIsNone(predict(state, "a"))
        self.assertIs(train(state, "a", "x"), state)

    def test_capacity_and_corrections(self):
        rng = np.random.default_rng(240)
        for _ in range(16):
            state = initial()
            expected = {}
            for _ in range(CAPACITY):
                key = "".join(rng.choice(list(ALPHABET), size=8))
                value = "".join(rng.choice(list(ALPHABET), size=8))
                expected[key] = value
                state = quantize(train(state, key, value), 2**20)
            self.assertEqual(state[2], CAPACITY)
            self.assertIs(train(state, "extra", "target"), state)
            self.assertIsNone(predict(state, "extra"))
            for key, value in expected.items():
                self.assertEqual(predict(state, key), value)
                expected[key] = value[:4]
                state = quantize(train(state, key, value[:4]), 2**20)
            self.assertEqual(state[2], CAPACITY)
            for key, value in expected.items():
                self.assertEqual(predict(state, key), value)


if __name__ == "__main__":
    unittest.main()
