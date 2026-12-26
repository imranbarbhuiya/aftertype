# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Window boundaries, learned summary, and agreement between scoring paths."""

import unittest

import numpy as np

import checkpoint
import deep_stories as deep
import memory_stories as model
from long_stories import examples
from story import PAD, VOCAB
from story.depth import CONTEXT, WIDTH
from story.memory import CHANNELS, HISTORY
from story.memory_ui import OPENING


class MemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = model.load()
        cls.words = data["words"]
        cls.p = checkpoint.decode(data["weights"])

    def test_architecture(self):
        self.assertEqual(self.p["topic"].shape, (VOCAB, CHANNELS))
        self.assertEqual(self.p["project"].shape, (CHANNELS, WIDTH))
        self.assertEqual(self.p["distant"].shape, (VOCAB - 3,))
        self.assertTrue(all(np.isfinite(w).all() for w in self.p.values()))
        self.assertEqual(self.words, deep.load()["words"])

    def test_history_limit(self):
        prev = "the " * (HISTORY - 1)
        prompts = ["Lily " + prev, "Tim " + prev]
        self.assertEqual(len(model.tokenize(self.words, prompts[0])), HISTORY)

        def first(prompt, memory=True):
            return model.predict(self.p, self.words, prompt, memory=memory, limit=1)[0][1]

        left, right = prompts
        self.assertGreater(np.abs(first(left) - first(right)).max(), 1e-8)
        np.testing.assert_array_equal(first(left, False), first(right, False))
        np.testing.assert_array_equal(first(left + "a"), first(right + "a"))
        np.testing.assert_array_equal(first("Lily had a ball"), first("Lily had a ball", False))

    def test_opening_edit_and_memory_switch(self):
        def opening(noun, memory):
            trace = model.predict(
                self.p,
                self.words,
                OPENING.replace("ball", noun),
                memory=memory,
                temperature=0,
                limit=1,
            )
            return trace[0]

        for noun in ("ball", "kite"):
            winner, _, _ = opening(noun, True)
            self.assertEqual(self.words[winner], noun)
        np.testing.assert_array_equal(opening("ball", False)[1], opening("kite", False)[1])

    def test_extended_repeat_control_and_limit(self):
        prompt = "Tom and his dog Max went for a walk. When the rain started"
        settings = {"seed": 58315, "temperature": 1.2, "sentences": 8}
        trace = model.predict(self.p, self.words, prompt, **settings)
        raw = model.predict(self.p, self.words, prompt, reduce=False, **settings)
        self.assertEqual(len(trace), 128)
        self.assertEqual(sum(i == 1 for i, _, _ in trace), 7)
        self.assertNotEqual([i for i, _, _ in trace], [i for i, _, _ in raw])
        np.testing.assert_array_equal(trace[0][1], raw[0][1])
        self.assertEqual(trace[0][0], raw[0][0])

    def test_attention_sees_only_recent_tokens(self):
        ids = model.tokenize(self.words, OPENING)
        x = np.tile(ids, (2, 1))
        x[1, 0] = self.words.index("tim")
        p, upper, lower = deep.forward(self.p, x)
        self.assertEqual(upper.shape[1], CONTEXT)
        self.assertEqual(lower.shape[1], CONTEXT)
        np.testing.assert_allclose(upper[0], upper[1])
        np.testing.assert_allclose(lower[0], lower[1])
        self.assertFalse(np.allclose(p[0], p[1]))

    def test_summary_counts_only_active_tokens(self):
        ids = np.array([[0, 0, 4, 5], [5, 0, 4, 0], [4, 5, 4, 0]])
        h = np.zeros((3, WIDTH))
        actual = deep.summarize(self.p, h, ids)
        expected = deep.norm((self.p["topic"][4] + self.p["topic"][5])[None, :]) @ self.p["project"]
        np.testing.assert_allclose(actual[:2], deep.norm(expected).repeat(2, axis=0))
        self.assertFalse(np.allclose(actual[2], actual[0]))

    def test_recall_has_no_double_count(self):
        p = dict(
            self.p,
            gate=np.zeros(WIDTH),
            recall=np.ones(VOCAB - 3),
            recent=np.full(VOCAB - 3, -0.5),
            distant=np.full(VOCAB - 3, 2.0),
        )
        ids = np.full((6, HISTORY), PAD, dtype=int)
        ids[1:, 0] = 3
        ids[2, -33] = ids[3, -32] = ids[4, -4] = ids[5, -1] = 3
        probs = deep.readout(p, np.zeros((6, WIDTH)), ids)
        odds = np.log(probs[:, 3] / probs[:, 1])
        np.testing.assert_allclose(odds - odds[0], [0, 2, 2, 1, 0.5, 0.5])
        np.testing.assert_array_equal(
            model.distance(np.column_stack((ids, [3] * 6))), [0, 128, 33, 32, 4, 1]
        )

    def test_batched_scores_never_cross_boundaries(self):
        text = "<|endoftext|>".join([OPENING * 3, "Tim found a bird. Xyzzy, Tim said.", OPENING])
        rows, valid = examples(text, self.words, 3, HISTORY)
        short, old_valid = examples(text, self.words, 3)
        np.testing.assert_array_equal(rows[valid, -33:], short[old_valid])
        for size in (CONTEXT, HISTORY):
            scores = np.concatenate([y for _, y in deep.batches(self.p, rows, valid, window=size)])
            expected, _, _ = deep.forward(self.p, rows[valid, -size - 1 : -1])
            np.testing.assert_allclose(scores, expected, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
