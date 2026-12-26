# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Verify the reference and its controls separately from the browser run."""

import unittest

import numpy as np

from learn.char_model import generate, gradients
from learn.continual_model import FIRST_RATE, State, batch, initial, teach


class ContinualTests(unittest.TestCase):
    def test_first_adam_update(self):
        line = "My cat is black."
        start = initial()
        _, g = gradients(start.weights, line, skip_first=True)
        expected = start.weights - FIRST_RATE * g / (abs(g) + 1e-8)
        np.testing.assert_allclose(
            teach(start, line, steps=1).weights, expected, atol=1e-10
        )

    def test_sentences_have_independent_contexts(self):
        w = initial().weights
        a, b = "I fly.", "My cat is gray."
        loss, g = batch(w, (a, b))
        la, ga = gradients(w, a, skip_first=True)
        lb, gb = gradients(w, b, skip_first=True)
        self.assertAlmostEqual(loss, (5 * la + 14 * lb) / 19)
        np.testing.assert_allclose(g, (5 * ga + 14 * gb) / 19)
        self.assertGreater(np.linalg.norm(g - gradients(w, a + b)[1]), 0.05)

    def test_continuation_and_rolling_window(self):
        state = initial()
        first = state.weights.copy()
        for i, line in enumerate(
            ("The kite is red.", "My cat is gray.", "A star is gold."), 1
        ):
            state = teach(state, line)
            self.assertEqual(i, state.lessons)
            for previous in state.recent:
                prefix = previous.split()[0]
                self.assertEqual(
                    generate(state.weights, prefix, len(previous) - len(prefix)),
                    previous[len(prefix) :],
                )
        extra = teach(state, "Snow is white.")
        self.assertEqual(
            extra.recent, ("snow is white.", "a star is gold.", "my cat is gray.")
        )
        np.testing.assert_array_equal(first, initial().weights)

    def test_practice_is_optional_but_weights_are_carried(self):
        a = teach(initial(), "The kite is red.")
        b = teach(a, "My cat is gray.", False)
        same = teach(
            State(a.weights, ("a made up line.",), 1), "My cat is gray.", False
        )
        np.testing.assert_array_equal(same.weights, b.weights)
        self.assertFalse(np.allclose(b.weights, teach(a, "My cat is gray.").weights))
        self.assertFalse(
            np.allclose(
                b.weights,
                teach(
                    State(initial().weights, (), 1), "My cat is gray.", False
                ).weights,
            )
        )

    def test_invalid_lesson(self):
        for bad in ("", "a", "a" * 17, "hi?", "café"):
            with self.assertRaises(ValueError):
                teach(initial(), bad)


if __name__ == "__main__":
    unittest.main()
