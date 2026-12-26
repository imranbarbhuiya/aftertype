# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Structural, numerical and decoding checks for the two-block model."""

import unittest

import numpy as np

import checkpoint
from deep_stories import batches, block, forward, load, predict, readout, tokenize
from long_stories import examples
from story import PAD, PERIOD, UNKNOWN, VOCAB
from story.depth import CONTEXT, DEPTH, HEADS, LIMIT, WIDTH, WINDOWS

OPENING = "Lily had a blue ball. One day she went to the park and lost her"


class DepthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = load()
        cls.words = data["words"]
        cls.p = checkpoint.decode(data["weights"])

    def test_checkpoint(self):
        self.assertEqual(CONTEXT, 32)
        self.assertEqual(len(self.words), VOCAB)
        self.assertEqual(self.p["embed"].shape, (VOCAB, WIDTH))
        for i, span in enumerate(WINDOWS):
            self.assertEqual(self.p[f"pos{i}"].shape, (HEADS, span))
            self.assertEqual(self.p[f"q{i}"].shape, (WIDTH, HEADS * DEPTH))
        self.assertTrue(all(np.isfinite(v).all() for v in self.p.values()))
        self.assertFalse(any(name.startswith("pair") for name in self.p))

    def test_short_prompt_mask_and_heads(self):
        x = np.array([[PAD] * 29 + [5, UNKNOWN, PERIOD]])
        y, upper, local = forward(self.p, x)
        for a in (upper, local):
            np.testing.assert_array_equal(a[:, :29], 0)
            np.testing.assert_allclose(a.sum(1), 1)
        np.testing.assert_allclose(y.sum(1), 1)
        off, upper_off, local_off = forward(self.p, x, [0] * HEADS)
        np.testing.assert_allclose(upper_off, upper)
        np.testing.assert_allclose(local_off, local)
        self.assertFalse(np.allclose(y, off))

    def test_two_stage_receptive_field(self):
        # Change the oldest token and bypass the lexical adjustments. It can
        # reach the last query only through position 9 in the first block.
        x = np.tile(np.arange(3, 35), (2, 1))
        x[1, 0] = self.words.index("lily")
        low, _ = block(self.p, self.p["embed"][x], x, 0)
        np.testing.assert_allclose(low[0, 9:], low[1, 9:])
        self.assertFalse(np.allclose(low[0, 8], low[1, 8]))
        high, _ = block(self.p, low, x, 1)
        self.assertGreater(np.linalg.norm(high[0, -1] - high[1, -1]), 1e-8)
        x = np.column_stack((x, np.array([6, 6])))
        low, _ = block(self.p, self.p["embed"][x], x, 0)
        high, _ = block(self.p, low, x, 1)
        np.testing.assert_allclose(high[0, -1], high[1, -1], atol=1e-12)

    def test_no_future_context(self):
        x = np.tile(np.arange(3, 35), (2, 1))
        x[1, 16:] = 200
        h = self.p["embed"][x]
        for i in range(2):
            h, _ = block(self.p, h, x, i)
            np.testing.assert_allclose(h[0, :16], h[1, :16], atol=1e-12)

    def test_exact_batched_evaluation(self):
        text = "<|endoftext|>".join([OPENING + ". The cat, xyzzy, and dog went home."] * 8)
        rows, valid = examples(text, self.words, 8)
        expected, _, _ = forward(self.p, rows[valid, :-1])
        for stride in (5, 48):
            chunks = list(batches(self.p, rows, valid, stride))
            np.testing.assert_array_equal(np.concatenate([x for x, _ in chunks]), rows[valid])
            np.testing.assert_allclose(np.concatenate([y for _, y in chunks]), expected, rtol=1e-10)

    def test_sample_and_limit(self):
        opts = {"seed": 27164, "temperature": 1.2, "sentences": 8, "reduce": True}
        trace = predict(self.p, self.words, OPENING, **opts)
        self.assertLessEqual(len(trace), LIMIT)
        self.assertTrue(all(w not in (PAD, UNKNOWN) for w, _, _ in trace))
        self.assertTrue(len(trace) == LIMIT or sum(w == PERIOD for w, _, _ in trace) == 8)
        short = predict(self.p, self.words, OPENING, limit=6, **opts)
        self.assertEqual([w for w, _, _ in short], [w for w, _, _ in trace[:6]])
        self.assertEqual(len(tokenize(self.words, "abc " * 100)), 32)

    def test_controls_leave_first_prediction_alone(self):
        prompt = "Lily and"
        raw = predict(self.p, self.words, prompt, limit=1, reduce=False, fewer_names=False)
        for reduce in (True, False):
            for names in (True, False):
                result = predict(
                    self.p, self.words, prompt, limit=1, reduce=reduce, fewer_names=names
                )
                self.assertEqual(result[0][0], raw[0][0])
                np.testing.assert_array_equal(result[0][1], raw[0][1])

    def test_eight_sentences_beyond_old_cutoff(self):
        trace = predict(
            self.p,
            self.words,
            "One night a little girl heard a strange sound under her bed.",
            seed=32761,
            temperature=1.2,
            sentences=8,
        )
        self.assertEqual(LIMIT, 128)
        self.assertEqual(len(trace), 109)
        self.assertEqual(sum(w == PERIOD for w, _, _ in trace), 8)
        self.assertEqual(trace[-1][0], PERIOD)

    def test_gated_recall(self):
        p = dict(
            self.p, gate=np.zeros(WIDTH), recall=np.ones(VOCAB - 3), recent=np.full(VOCAB - 3, -0.5)
        )
        x = np.full((4, 32), PAD, dtype=int)
        x[1, 0] = x[2, -4] = x[3, -1] = x[3, -4] = 3
        probs = readout(p, np.zeros((4, WIDTH)), x)
        odds = np.log(probs[:, 3] / probs[:, PERIOD])
        np.testing.assert_allclose(odds - odds[0], [0, 1, 0.5, 0.5])


if __name__ == "__main__":
    unittest.main()
