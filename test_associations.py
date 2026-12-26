# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Prefix isolation, training gradients and swap sensitivity of CSS retrieval."""

import unittest

import numpy as np

import association_stories as model
import checkpoint
import deep_stories
import memory_stories
import train_associations as training
from story import PERIOD, VOCAB
from story.association import MIN_AGE, QUERY, RADIUS
from story.association_ui import OPENING
from story.depth import WIDTH
from story.memory import HISTORY


class AssociationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = model.load()
        cls.words = data["words"]
        cls.params = checkpoint.decode(data["weights"])
        cls.base = checkpoint.decode(memory_stories.load()["weights"])
        cls.kinds, cls.salience = model.tables()

    def test_offsets_and_boundaries(self):
        key = self.words.index("lily")
        answer = self.words.index("kite")

        def match(age, offset, lag=0, *, edits=(), window=HISTORY):
            x = np.full((1, HISTORY), self.words.index("the"))
            x[0, -age] = answer
            x[0, -(age + offset)] = x[0, -1 - lag] = key
            for position, value in edits:
                x[0, -position] = value
            _, _, word, t, band, _ = model.matches(x[:, -window:], self.kinds, self.salience)
            return list(zip(t[word == answer], band[word == answer], strict=True))

        self.assertEqual(match(MIN_AGE, -RADIUS, QUERY - 1), [(QUERY - 1, 2 * RADIUS - 1)])
        self.assertEqual(match(MIN_AGE - 1, 1), [])
        self.assertEqual(match(128, -1), [(0, RADIUS)])
        self.assertEqual(match(32, -2, window=32), [(0, RADIUS + 1)])
        self.assertEqual(match(33, -2, window=32), [])
        self.assertEqual(match(32, 1, window=32), [])
        self.assertEqual(match(90, 5), [(0, 4)])
        self.assertEqual(match(90, 6), [])
        self.assertEqual(match(90, 4, edits=[(92, PERIOD)]), [])
        self.assertEqual(match(90, -3, edits=[(88, PERIOD)]), [])
        self.assertEqual(match(90, 4, edits=[(40, answer)]), [])
        self.assertEqual(match(90, 1, 9, edits=[(4, PERIOD)]), [(9, 0)])
        self.assertEqual(match(90, 1, 9, edits=[(1, PERIOD)]), [])
        self.assertEqual(match(90, 1, 9, edits=[(6, PERIOD)]), [])
        self.assertEqual(match(90, 1, 9, edits=[(4, PERIOD), (7, PERIOD)]), [])

    def test_switch_and_swaps(self):
        swap = OPENING.replace("kite", "box").replace("ball", "kite").replace("box", "ball")
        for role, targets in [("Lily", ("kite", "ball")), ("Mia", ("ball", "kite"))]:
            results = []
            for prompt, target in zip((OPENING, swap), targets, strict=True):
                text = prompt.replace("Lily went", role + " went")

                def first(text=text, **options):
                    return model.predict(self.params, self.words, text, limit=1, **options)[0][1]

                self.assertEqual(self.words[first().argmax()], target)
                before = memory_stories.predict(self.base, self.words, text, limit=1)[0][1]
                np.testing.assert_array_equal(first(associations=False), before)
                results.append((before, first(memory=False)))
            # Permuting the old bag can change the last bit of a NumPy sum.
            np.testing.assert_allclose(*results, atol=1e-14, rtol=0)

    def test_sparse_training(self):
        # Compare to a dense loss, including duplicate matches for a word
        # and a target whose own score never changes.
        rng = np.random.default_rng(102)
        p = training.initialize(rng)
        x = np.array([model.tokenize(self.words, OPENING)] * 2)
        gold = np.array([self.words.index("kite"), PERIOD])
        hidden = rng.normal(0, 1, (len(x), WIDTH))
        y = rng.uniform(0.1, 1, (len(x), VOCAB))
        y /= y.sum(axis=1, keepdims=True)
        batch = training.extract(model.load(), [(np.column_stack((x, gold)), y, hidden)])
        self.assertGreater(len(batch[3]), len(set(zip(batch[3], batch[4], strict=True))))
        loss, grads = training.step(p, batch, self.kinds, np.ones(len(x)))

        def dense():
            scores = np.log(y)
            model.adjust(scores, p, hidden, x)
            q = np.exp(scores)
            q /= q.sum(axis=1, keepdims=True)
            return np.log(y[np.arange(len(x)), gold] / q[np.arange(len(x)), gold]).mean()

        self.assertAlmostEqual(loss, dense(), places=6)
        for key, grad in grads.items():
            index = np.unravel_index(np.abs(grad).argmax(), grad.shape)
            old = p[key][index]
            eps = 1e-5
            p[key][index] = old + eps
            plus = dense()
            p[key][index] = old - eps
            minus = dense()
            p[key][index] = old
            self.assertAlmostEqual((plus - minus) / (2 * eps), grad[index], places=5, msg=key)

    def test_batch_matches_single(self):
        source = OPENING + " . " + OPENING
        rows, valid = training.examples(source, self.words, 1, HISTORY)
        scores = np.concatenate([y for _, y in deep_stories.batches(self.params, rows, valid)])
        expected, _, _ = deep_stories.forward(self.params, rows[valid, :-1])
        np.testing.assert_allclose(scores, expected, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
