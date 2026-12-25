# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Check the story corpus, input contract and quantized autoregressive model."""

import unittest

import numpy as np

import checkpoint
from sentence.data import lookup, table_keys
from stories import MODEL, predict, tokenize
from story import CONTEXT, LIMIT, PAD, PERIOD, UNKNOWN, VOCAB
from story.data import ROWS, pairs, windows


class StoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = checkpoint.read(MODEL)
        cls.words = data["words"]
        cls.tables = [np.array(t) for t in data["tables"]]
        cls.p = checkpoint.decode(data["weights"])

    def test_checkpoint(self):
        self.assertEqual(len(self.words), VOCAB)
        self.assertEqual(len(set(self.words)), VOCAB)
        self.assertEqual(self.words[:3], ["<pad>", ".", "<unk>"])
        self.assertTrue(all(w.isascii() and w.isalpha() for w in self.words[3:]))
        self.assertEqual(sum(w.size for w in self.p.values()), 2_120_090)
        for i, table in enumerate(self.tables):
            self.assertEqual(len(table), ROWS)
            self.assertTrue(np.all(np.diff(table) > 0))
            self.assertEqual(self.p[f"pair{i}"].shape, (ROWS + 1, 48))

    def test_adjacency(self):
        a, b, c = "It was very sunny.", "She found a cat.", "It was very happy."
        self.assertEqual(
            list(pairs(f"{a}\n  {b} {c}")),
            [
                ["it", "was", "very", "sunny", ".", "she", "found", "a", "cat", "."],
                ["she", "found", "a", "cat", ".", "it", "was", "very", "happy", "."],
            ],
        )
        for gap in ("<|endoftext|>\n", " And then? ", " Yes. ", " 'No,' said Tom. "):
            self.assertEqual(list(pairs(a + gap + b)), [])

    def test_context_survives_first_period(self):
        seq = (3, 4, 5, 6, PERIOD, 7, 8, 9, 10, PERIOD)
        x = windows([seq])
        self.assertEqual(x.shape, (len(seq) - 1, CONTEXT + 1))
        np.testing.assert_array_equal(x[0], [PAD] * 7 + [3, 4])
        np.testing.assert_array_equal(x[4], [PAD] * 3 + [3, 4, 5, 6, PERIOD, 7])
        np.testing.assert_array_equal(x[-1], seq[-9:])

    def test_wide_keys(self):
        x = np.array([[1025, 1025, 1025], [0, 1025, 1025], [0, 0, 1]], dtype=np.int32)
        keys = table_keys(x, 3, VOCAB)
        self.assertEqual(keys[0], VOCAB**3 - 1)
        tables = [[VOCAB**2 - 1], [keys[1], keys[0]]]
        bigrams, trigrams = lookup(x, tables, VOCAB)
        np.testing.assert_array_equal(bigrams, [1, 1, 0])
        np.testing.assert_array_equal(trigrams, [2, 1, 0])

    def test_input(self):
        self.assertEqual(tokenize(self.words, "catx, Xcat catcat"), [UNKNOWN] * 3)
        self.assertEqual(tokenize(self.words, "noisy noisy"), [1025, 1025])
        self.assertEqual(tokenize(self.words, "  tHe, CAT.   "), [3, 52, PERIOD])
        self.assertEqual(tokenize(self.words, "a " * 59 + "I"), [5] * 7 + [160])
        for prompt in ("", " , ", "abc!", "3.14", "a" * 121, "café"):
            with self.assertRaises(ValueError):
                tokenize(self.words, prompt)

    def test_two_new_periods(self):
        for rank, first in enumerate(("tree", "dog", "red"), 1):
            trace = predict(self.p, self.tables, self.words, "Tim saw a big", rank)
            self.assertEqual(self.words[trace[0][0]], first)
            self.assertEqual(sum(w == PERIOD for w, _, _ in trace), 2)
            self.assertEqual(trace[-1][0], PERIOD)
            for w, y, a in trace[1:]:
                self.assertEqual(w, y.argmax())
                np.testing.assert_allclose(y.sum(), 1)
                np.testing.assert_allclose(a.sum(0), 1)
        trace = predict(self.p, self.tables, self.words, "Tom went to the park. He")
        self.assertEqual(sum(w == PERIOD for w, _, _ in trace), 2)

    def test_limit_does_not_insert_periods(self):
        # A forced high word bias simulates a generation loop.
        p = self.p.copy()
        p["out"] = np.zeros(VOCAB)
        p["out"][[PAD, UNKNOWN, 8]] = [300, 200, 100]
        trace = predict(p, self.tables, self.words, "The sun")
        self.assertEqual([w for w, _, _ in trace], [8] * LIMIT)


if __name__ == "__main__":
    unittest.main()
