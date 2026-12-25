# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Offline checks for the word-level checkpoint and its context tables."""

import unittest

import numpy as np

import checkpoint
from sentence import CONTEXT, LIMIT, VOCAB
from sentence.data import ROWS, lookup, windows
from sentences import MODEL, predict


class SentenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = checkpoint.read(MODEL)
        cls.words = data["words"]
        cls.tables = [np.array(t) for t in data["tables"]]
        cls.params = checkpoint.decode(data["weights"])

    def test_checkpoint(self):
        self.assertEqual(len(self.words), VOCAB - 1)
        self.assertEqual(len(set(self.words)), len(self.words))
        self.assertEqual(sum(w.size for w in self.params.values()), 1_097_696)
        for i, table in enumerate(self.tables):
            self.assertEqual(len(table), ROWS)
            self.assertTrue(np.all(np.diff(table) > 0))
            vectors = self.params[f"pair{i}"]
            self.assertEqual(len(vectors), ROWS + 1)
            self.assertTrue(np.all(np.any(vectors != 0, axis=1)))

    def test_suffix_rows(self):
        # The same pair can have a different trigram. Misses below, between
        # and above stored keys must use the learned fallback at row zero.
        tables = [[0x0203, 0x0405], [0x010203, 0x020203]]
        x = np.array([[0, 0, 1], [1, 2, 3], [2, 2, 3], [1, 3, 4], [3, 4, 5], [255] * 3])
        pairs, triples = lookup(x, tables)
        np.testing.assert_array_equal(pairs, [0, 1, 1, 0, 2, 0])
        np.testing.assert_array_equal(triples, [0, 1, 2, 0, 0, 0])

    def test_windows(self):
        words = list(range(1, CONTEXT + 2))
        rows = windows([words])
        self.assertEqual(rows.shape, (len(words), CONTEXT + 1))
        np.testing.assert_array_equal(rows[0], [0] * (CONTEXT - 1) + [1, 2])
        np.testing.assert_array_equal(rows[-1], words[-CONTEXT:] + [0])

    def test_first_choice_then_greedy_until_period(self):
        for prompt, choices in [
            ("The sun", ["was", "came", "went"]),
            ("One day", ["a", "the", "tim"]),
            ("The cat", ["was", "and", "wanted"]),
        ]:
            for rank, word in enumerate(choices, 1):
                with self.subTest(prompt=prompt, rank=rank):
                    trace = predict(self.params, self.tables, self.words, prompt, rank)
                    self.assertEqual(trace[0][0], self.words.index(word) + 1)
                    self.assertEqual(trace[-1][0], 0)
                    for winner, probs, attention in trace[1:]:
                        self.assertEqual(winner, probs.argmax())
                        np.testing.assert_allclose(probs.sum(), 1)
                        np.testing.assert_allclose(attention.sum(axis=0), 1)

    def test_limit_does_not_fabricate_a_period(self):
        trace = predict(self.params, self.tables, self.words, "then", rank=3)
        self.assertEqual(len(trace), LIMIT)
        self.assertTrue(all(winner for winner, _, _ in trace))


if __name__ == "__main__":
    unittest.main()
