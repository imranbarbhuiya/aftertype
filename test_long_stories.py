# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Test passage boundaries, learned lexical features and the rolling context."""

import unittest

import numpy as np

import checkpoint
from long_stories import examples, load, older_words, predict, tokenize
from sentence.data import lookup
from story import PAD, PERIOD, UNKNOWN, VOCAB
from story.long import CONTEXT, LIMIT, MAX_CHARS
from train import forward


class LongStoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = load()
        cls.words = data["words"]
        cls.tables = [np.array(t) for t in data["tables"]]
        cls.p = checkpoint.decode(data["weights"])

    def run_model(self, prompt, **options):
        return predict(self.p, self.tables, self.words, prompt, **options)

    def test_parameters(self):
        self.assertEqual(sum(t.size for t in self.p.values()), 2_122_232)
        self.assertEqual(self.p["pos"].shape, (CONTEXT, 4))
        for name in ("recall", "recent"):
            self.assertEqual(self.p[name].shape, (VOCAB - 3,))
            self.assertTrue(np.isfinite(self.p[name]).all())
            self.assertGreater(np.std(self.p[name]), 0.01)

    def test_passage_windows(self):
        text = "A cat! A xyzzy dog?<|endoftext|>The cat..."
        a, cat, dog, the = map(self.words.index, ("a", "cat", "dog", "the"))
        windows, indices = examples(text, self.words, 2)
        rows = windows[indices]
        self.assertEqual(rows[:, -1].tolist(), [cat, PERIOD, a, dog, PERIOD, cat, PERIOD])
        self.assertEqual(rows[3, -6:].tolist(), [a, cat, PERIOD, a, UNKNOWN, dog])
        self.assertEqual(rows[5].tolist(), [PAD] * 31 + [the, cat])

    def test_older_word_subset(self):
        rows = np.full((6, CONTEXT + 1), PAD, dtype=int)
        rows[:, -1] = 52
        for i, distance in enumerate((32, 9, 8, 1)):
            rows[i, -1 - distance] = 52
        rows[3, 0] = 52  # A recent match disqualifies an older occurrence.
        rows[4, [0, -1]] = PERIOD
        self.assertEqual(older_words(rows).tolist(), [True, True, False, False, False, False])

    def test_prompt(self):
        self.assertEqual(tokenize(self.words, "a " * 239 + "I "), [5] * 31 + [160])
        self.assertEqual(tokenize(self.words, "CAt, catcat..."), [52, UNKNOWN] + [PERIOD] * 3)
        self.assertEqual(tokenize(self.words, "z" * MAX_CHARS), [UNKNOWN])
        with self.assertRaises(ValueError):
            tokenize(self.words, "z" * (MAX_CHARS + 1))
        with self.assertRaises(ValueError):
            self.run_model("a cat", window=16)

    def test_oldest_token(self):
        tail = " had a little toy. One day there was a big dog in the house. It ran to the door and wanted to play. The little dog looked at"
        self.assertEqual(len(tokenize(self.words, tail)), 31)
        left, right = "Lily" + tail, "Tim" + tail
        a = self.run_model(left, limit=1)[0][1]
        b = self.run_model(right, limit=1)[0][1]
        self.assertGreater(np.max(np.abs(a - b)), 1e-6)
        np.testing.assert_array_equal(b, self.run_model("The cat. " + right, limit=1)[0][1])
        np.testing.assert_array_equal(
            self.run_model(left, window=8, limit=1)[0][1],
            self.run_model(right, window=8, limit=1)[0][1],
        )

    def test_short_window_moves_after_every_token(self):
        prompt = "The dog went to the park. He liked to play with a big red ball."
        context = tokenize(self.words, prompt)
        trace = self.run_model(prompt, sentences=8, window=8, temperature=0.9, reduce=True)
        self.assertGreater(len(trace), 8)
        for winner, probs, attention in trace:
            x = np.array([[PAD] * 24 + context[-8:]])
            y, a = forward(self.p, x, suffixes=lookup(x, self.tables, VOCAB))
            np.testing.assert_allclose(probs, y[0])
            np.testing.assert_allclose(attention, a[0])
            context.append(winner)

    def test_lexical_memory_boundaries(self):
        # Compare log odds against the period. Normalization cancels out.
        word = self.words.index("dog")
        base = {k: v for k, v in self.p.items() if k not in ("recall", "recent")}
        tokens = np.full((5, CONTEXT), PAD, dtype=int)
        for row, positions in enumerate(((), (-32,), (-5,), (-4,), (-1, -4, -5))):
            tokens[row, list(positions)] = word
        tables = lookup(tokens, self.tables, VOCAB)

        def odds(p):
            y, _ = forward(p, tokens, suffixes=tables)
            return np.log(y[:, word] / y[:, PERIOD])

        recall = self.p["recall"][word - 3]
        recent = self.p["recent"][word - 3]
        np.testing.assert_allclose(
            odds(self.p) - odds(base),
            [0, recall, recall, recall + recent, recall + recent],
            atol=1e-9,
        )

    def test_gradients_and_frozen_tables(self):
        word = self.words.index("dog")
        tokens = np.array([[PAD] * 27 + [word] + [5] * 4, [PAD] * 31 + [word]])
        # Disable the hidden readout so dropout cannot change the probabilities.
        p = dict(self.p, down=np.zeros_like(self.p["down"]))
        tables = lookup(tokens, self.tables, VOCAB)
        target = np.array([word, PERIOD])
        g = forward(
            p, tokens, target, np.random.default_rng(1), suffixes=tables, freeze_tables=True
        )
        self.assertEqual(set(g), set(p) - {"pair0", "pair1"})

        def loss(name, delta):
            v = p[name].copy()
            v[word - 3] += delta
            probs, _ = forward({**p, name: v}, tokens, suffixes=tables)
            return -np.log(probs[np.arange(2), target]).mean()

        for name in ("recall", "recent"):
            estimate = (loss(name, 1e-5) - loss(name, -1e-5)) / 2e-5
            self.assertAlmostEqual(estimate, g[name][word - 3], places=7)

    def test_sampled_story_and_cutoff(self):
        opening = "Lily had a blue ball. One day she went to the park and lost her"
        trace = self.run_model(opening, sentences=8, temperature=0.9, reduce=True)
        self.assertEqual(self.words[trace[0][0]], "ball")
        self.assertEqual(sum(w == PERIOD for w, _, _ in trace), 8)
        self.assertGreater(len(trace), 48)
        self.assertEqual(trace[-1][0], PERIOD)
        capped = self.run_model("what", sentences=8, temperature=0.9, reduce=True)
        self.assertEqual(len(capped), LIMIT)
        self.assertLess(sum(w == PERIOD for w, _, _ in capped), 8)

    def test_stop_limit(self):
        p = dict(self.p, out=np.zeros(VOCAB))
        p["out"][8] = 200
        trace = predict(p, self.tables, self.words, "Lily", sentences=8)
        self.assertEqual([i for i, _, _ in trace], [8] * LIMIT)


if __name__ == "__main__":
    unittest.main()
