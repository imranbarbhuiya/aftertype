# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Numerical checks for the CSS training reference."""

import unittest

import numpy as np

from learn.reference import TEST, TRAIN, forward, gradients, initial, labels, train


class LearningTests(unittest.TestCase):
    def test_split(self):
        self.assertEqual(TRAIN.shape, (32, 3))
        self.assertEqual(TEST.shape, (48, 3))
        np.testing.assert_array_equal(
            TRAIN[:4], [[0, 1, 8], [0, 1, 9], [0, 2, 8], [0, 2, 9]]
        )
        for rows in TRAIN, TEST:
            self.assertEqual(len(set(map(tuple, rows))), len(rows))
            self.assertTrue(np.all(rows[:, 0] != rows[:, 1]))
        seen = {frozenset(row[:2]) for row in TRAIN}
        self.assertFalse(any(frozenset(row[:2]) in seen for row in TEST))
        np.testing.assert_array_equal(labels()[:4], [0, 1, 0, 2])
        np.testing.assert_array_equal(labels(True)[:4], [1, 0, 2, 0])

    def test_all_derivatives_on_edited_data(self):
        weights = initial(5)
        self.assertEqual(weights.shape, (376,))
        # Some correct answers are neither of the two prompt names.
        targets = np.random.default_rng(6).integers(8, size=len(TRAIN))
        loss, grad = gradients(weights, targets)

        def objective(w):
            p, _ = forward(w, TRAIN)
            return -np.log(p[np.arange(len(TRAIN)), targets]).mean()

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

    def test_reversing_answers_changes_unseen_predictions(self):
        start = initial(11)
        for reverse in False, True:
            targets = labels(reverse)
            history = train(11, targets)
            self.assertEqual(len(history), 33)
            np.testing.assert_array_equal(history[0], start)
            expected = [row[(op == 9) ^ reverse] for *row, op in TEST.tolist()]
            for t in 16, 32:
                p, a = forward(history[t], TEST)
                np.testing.assert_array_equal(p.argmax(axis=1), expected)
                np.testing.assert_allclose(p.sum(axis=1), 1)
                np.testing.assert_allclose(a.sum(axis=1), 1)
                self.assertLess(gradients(history[t], targets)[0], 0.12)

    def test_constant_target(self):
        # A single target for every row breaks both default rules.
        weights = train(2, [5] * len(TRAIN), steps=16)[-1]
        p, _ = forward(weights, TEST)
        self.assertTrue(np.all(p.argmax(axis=1) == 5))

    def test_adam_first_step_and_freeze(self):
        weights = initial(1)
        targets = labels()
        _, g = gradients(weights, targets)
        expected = weights - 0.055 * g / (abs(g) + 1e-8)
        np.testing.assert_allclose(train(1, targets, steps=1)[1], expected)
        self.assertEqual(len(train(1, targets, steps=0)), 1)
        np.testing.assert_array_equal(train(1, targets, rate=0)[-1], weights)

    def test_extreme_logits(self):
        weights = initial(9) * 100
        p, attn = forward(weights, TRAIN)
        self.assertEqual(p.min(), 0)
        self.assertTrue(np.isfinite(attn).all())
        loss, g = gradients(weights, labels())
        self.assertTrue(np.isfinite(loss) and np.isfinite(g).all())

    def test_invalid_inputs(self):
        weights = initial(9)
        for bad in [8] * 32, [-1] * 32, [0] * 31, [0.5] * 32:
            with self.assertRaises(ValueError):
                gradients(weights, bad)
        for bad in [[0, -1, 9]], [[0, 1, 10]], [[0, 1]]:
            with self.assertRaises(ValueError):
                forward(weights, bad)
        with self.assertRaises(ValueError):
            forward(weights[:-1], TEST)
        with self.assertRaises(ValueError):
            train(1, labels(), steps=-1)


if __name__ == "__main__":
    unittest.main()
