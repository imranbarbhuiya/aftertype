# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Numerical checks for the CSS character decoder and its training loop."""

import unittest

import numpy as np

from learn.char_model import (
    ALPHABET,
    OFFSETS,
    encode,
    examples,
    forward,
    generate,
    gradients,
    initial,
    train,
)


class CharacterTests(unittest.TestCase):
    def test_ids_and_causal_windows(self):
        self.assertEqual(ALPHABET, "abcdefghijklmnopqrstuvwxyz .,'!")
        self.assertEqual(encode(ALPHABET.upper()), list(range(1, 32)))
        text = "Ab  cdeFgh!"
        rows, targets = examples(text)
        self.assertEqual(rows.shape, (len(text), 8))
        np.testing.assert_array_equal(targets, np.array(encode(text)) - 1)
        for i, row in enumerate(rows):
            self.assertEqual(row.tolist(), ([0] * 8 + encode(text[:i]))[-8:])
        self.assertEqual(examples("a")[0].tolist(), [[0] * 8])
        self.assertEqual(examples("a" * 48)[0].shape, (48, 8))

    def test_initial_values_and_padding(self):
        weights = initial(11)
        self.assertEqual(weights.shape, (1080,))
        self.assertEqual(
            OFFSETS.tolist(), [0, 256, 320, 384, 448, 512, 576, 704, 832, 1080]
        )
        draws = np.random.default_rng(11).standard_normal(1080)
        scales = np.full(1080, 8)
        scales[704:832] = 16
        np.testing.assert_allclose(weights, draws / np.sqrt(scales))
        p, attention = forward(weights, [[0] * 8])
        self.assertEqual(p.shape, (1, 31))
        self.assertEqual(attention.shape, (1, 8))
        self.assertTrue(np.all(attention > 0))
        self.assertGreater(np.ptp(attention), 0)
        np.testing.assert_allclose(attention.sum(axis=1), 1)
        np.testing.assert_allclose(p.sum(axis=1), 1)

    def test_all_derivatives(self):
        # The repeated letters and BOS share embedding rows across windows.
        text = "The quick brown fox jumps over a lazy dog.,'! "
        rows, targets = examples(text)
        weights = initial(5)
        loss, grad = gradients(weights, text)

        def objective(w):
            p, _ = forward(w, rows)
            return -np.log(p[np.arange(len(rows)), targets]).mean()

        self.assertAlmostEqual(loss, objective(weights))
        delta = 1e-5
        numeric = []
        for i in range(len(weights)):
            step = np.zeros_like(weights)
            step[i] = delta
            numeric.append(
                (objective(weights + step) - objective(weights - step)) / (2 * delta)
            )
        np.testing.assert_allclose(grad, numeric, rtol=0, atol=1e-8)

    def test_adam_first_step_and_freeze(self):
        weights = initial(1)
        text = "hi!"
        _, g = gradients(weights, text)
        expected = weights - 0.055 * g / (abs(g) + 1e-8)
        np.testing.assert_allclose(train(1, text, steps=1)[1], expected)
        self.assertEqual(len(train(1, text, steps=0)), 1)
        np.testing.assert_array_equal(train(1, text, rate=0)[-1], weights)

    def test_retraining_changes_greedy_completion(self):
        for text in (
            "The kite is red. A ball is blue.",
            "The kite is blue. A ball is red.",
        ):
            history = train(11, text)
            self.assertEqual(len(history), 33)
            np.testing.assert_array_equal(history[0], initial(11))
            self.assertLess(gradients(history[-1], text)[0], 0.06)
            self.assertEqual(generate(history[-1], "The kite"), text[8:].lower())
            self.assertEqual(generate(history[-1], "", length=8), "the kite")

    def test_seeded_sampling(self):
        zeros = np.zeros(1080)
        self.assertEqual(generate(zeros, "", length=3), "aaa")
        self.assertEqual(generate(zeros, "", temperature=1), "bh,i'tegjv mj lym!ceqbeg")
        # The same eight-character context occurs before both 'cats' and 'dogs'.
        weights = train(11, "We love cats! We love dogs! We love cats!")[-1]
        for seed, first in [(27164, "cats"), (30000, "dogs")]:
            output = generate(weights, "we love ", temperature=1, seed=seed)
            self.assertEqual(output, f"{first}! we love cats! we l")

    def test_temperature_and_minimum_mass(self):
        # At the empty prompt, logits are proportional to the first output row.
        weights = np.zeros(1080)
        weights[:8] = 1
        weights[OFFSETS[-2] :] = -100
        weights[OFFSETS[-2] : OFFSETS[-2] + 3] = np.log([4, 1, 0.19])
        # A draw near 0.86 falls inside 'a' only when sharpened.
        self.assertEqual(generate(weights, "", 1, 1, 225), "b")
        self.assertEqual(generate(weights, "", 1, 0.7, 225), "a")
        # Without the 5% cut, a draw near 0.98 would select 'c'.
        self.assertEqual(generate(weights, "", 1, 1, 256), "b")

    def test_extreme_logits(self):
        weights = initial(9)
        weights[OFFSETS[-2] :] *= 1000
        rows, targets = examples("hello!")
        p, attention = forward(weights, rows)
        self.assertEqual(p[np.arange(len(rows)), targets].min(), 0)
        self.assertTrue(np.isfinite(attention).all())
        loss, grad = gradients(weights, "hello!")
        self.assertTrue(np.isfinite(loss) and np.isfinite(grad).all())

    def test_invalid_inputs(self):
        weights = initial(9)
        for text in "", "a" * 49, "dogs?", "hello\n", "K":
            with self.assertRaises(ValueError):
                gradients(weights, text)
        for row in [0] * 7, [-1] * 8, [32] * 8, [0.5] * 8:
            with self.assertRaises(ValueError):
                forward(weights, [row])
        with self.assertRaises(ValueError):
            forward(weights[:-1], [[0] * 8])
        with self.assertRaises(ValueError):
            generate(weights, "a" * 9)
        with self.assertRaises(ValueError):
            generate(weights, "", temperature=-1)
        with self.assertRaises(ValueError):
            train(1, "a", steps=-1)


if __name__ == "__main__":
    unittest.main()
