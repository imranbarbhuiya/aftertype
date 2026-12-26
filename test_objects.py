# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Test learned writes, expiry, inverse reads and agreement with the prior model."""

import unittest

import numpy as np

import association_stories
import checkpoint
import deep_stories
import object_stories as model
import train_objects
from story import VOCAB
from story.depth import CONTEXT, WIDTH
from story.handoffs import examples
from story.memory import HISTORY
from story.object_ui import OPENING
from story.objects import FRAME, ITEMS, PEOPLE


class ObjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = model.load()
        cls.words = data["words"]
        cls.p = checkpoint.decode(data["weights"])
        cls.prev = checkpoint.decode(association_stories.load()["weights"])

    def ids(self, prompt, size=HISTORY):
        return np.array([([0] * size + model.tokenize(self.words, prompt))[-size:]])

    def holdings(self, prompt, size=HISTORY):
        owners = model.state(self.p, self.ids(prompt, size))[0]
        return {self.words[i]: self.words[owners[i]] for i in np.flatnonzero(owners)}

    def test_handoff_is_not_a_mention(self):
        self.assertTrue(ITEMS.isdisjoint(PEOPLE))
        self.assertTrue((ITEMS | PEOPLE).issubset(self.words))
        for verb, owner in (("gave", "ben"), ("showed", "mia"), ("did not give", "mia")):
            text = OPENING.replace("Mia gave", "Mia " + verb)
            self.assertEqual(self.holdings(text), {"kite": owner})
            first = model.predict(self.p, self.words, text, limit=1)[0][1]
            self.assertEqual(self.words[first.argmax()], owner)
        self.assertEqual(
            self.holdings(OPENING.replace("Mia gave the kite", "Mia gave it")), {"kite": "ben"}
        )

    def test_replacement_and_multiple_objects(self):
        s = "Lily had a kite. Lily gave the kite to Mia. Tom had a ball. Tom gave the ball to Ben."
        self.assertEqual(self.holdings(s), {"kite": "mia", "ball": "ben"})
        self.assertEqual(
            self.holdings(s + " Mia gave the kite back to Lily."), {"kite": "lily", "ball": "ben"}
        )
        x = self.ids(s + " They went to the park together. Now Mia had the")
        _, row, word, side = model.read_targets(self.p, x)
        self.assertEqual([self.words[i] for i in word[side == 1]], ["kite"])
        self.assertTrue((row == 0).all())

    def test_exact_write_window(self):
        # The write is visible from the following token until its first input
        # leaves the window. Left padding is an input to the filter too.
        self.assertEqual(self.holdings("Lily had a kite"), {})
        self.assertEqual(self.holdings("Lily had a kite."), {"kite": "lily"})
        for size in (CONTEXT, HISTORY):
            last = "Lily had a kite." + " the" * (size - FRAME - 1)
            self.assertEqual(self.holdings(last, size), {"kite": "lily"})
            self.assertEqual(self.holdings(last + " the", size), {})
        self.assertEqual(self.holdings(OPENING, CONTEXT), {})

    def test_disabled_and_unrelated(self):
        for prompt in (OPENING, "Lily had a dog. The dog was with", "The sky was blue."):
            prev = association_stories.predict(self.prev, self.words, prompt)
            off = model.predict(self.p, self.words, prompt, updates=False)
            self.assertEqual([t[0] for t in prev], [t[0] for t in off])
            np.testing.assert_array_equal(
                np.stack([t[1] for t in prev]), np.stack([t[1] for t in off])
            )
        x = self.ids("It was a sunny day. The children went outside to play")
        np.testing.assert_array_equal(
            deep_stories.forward(self.p, x)[0], deep_stories.forward(self.prev, x)[0]
        )

    def test_sparse_loss_and_gradient(self):
        rng = np.random.default_rng(38)
        data, _, _ = examples(self.words, 96, 782)
        y = rng.uniform(0.1, 1, (len(data), VOCAB))
        y /= y.sum(1, keepdims=True)
        h = rng.normal(size=(len(data), WIDTH)).astype("f")
        batch = train_objects.extract(self.p, [(data, y, h)])
        self.assertGreater(len(batch[0]), 60)
        p = train_objects.initialize("ask", rng)
        weight = np.ones(len(batch[0]))

        def sparse():
            return train_objects.read_step(p, *batch, weight)

        loss, grads = sparse()
        both = {**self.p, **p}
        scores = np.log(y)
        model.adjust(scores, both, h, data[:, :-1])
        q = np.exp(scores)
        q /= q.sum(1, keepdims=True)
        pos = np.arange(len(data)), data[:, -1]
        self.assertAlmostEqual(loss, np.log(y[pos] / q[pos]).sum(), places=5)
        for key, grad in grads.items():
            ix = np.unravel_index(abs(grad).argmax(), grad.shape)
            old = p[key][ix]
            eps = 1e-5
            p[key][ix] = old + eps
            plus = sparse()[0]
            p[key][ix] = old - eps
            minus = sparse()[0]
            p[key][ix] = old
            self.assertAlmostEqual(
                grad[ix], (plus - minus) / (2 * eps * len(weight)), places=5, msg=key
            )


if __name__ == "__main__":
    unittest.main()
