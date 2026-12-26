# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Check routing, cache reuse and the exact effect of the new residual branch."""

import unittest

import numpy as np

import checkpoint
import deep_stories as base
import expert_stories as model
from long_stories import examples
from story import PAD, objects
from story.depth import CONTEXT, HEADS, WIDTH, WINDOWS
from story.experts import COUNT, UNITS
from story.memory import HISTORY
from story.object_ui import OPENING


class ExpertTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = model.load()
        cls.words = data["words"]
        cls.p = checkpoint.decode(data["weights"])
        cls.x = np.array([([PAD] * HISTORY + model.tokenize(cls.words, OPENING))[-HISTORY:]])

    def test_checkpoint(self):
        weights = self.p
        self.assertEqual(sum(w.size for w in weights.values()), 1315643)
        self.assertEqual(
            sum(w.size for k, w in weights.items() if k.startswith(("expand", "contract"))),
            1048576,
        )
        self.assertTrue(all(np.isfinite(w).all() for w in weights.values()))
        for i in range(COUNT):
            self.assertEqual(weights[f"expand{i}"].shape, (WIDTH, UNITS))
            self.assertEqual(weights[f"contract{i}"].shape, (UNITS, WIDTH))
            self.assertGreater(np.linalg.norm(weights[f"contract{i}"]), 0.1)

    def test_all_paths_and_ties(self):
        # Visit every leaf with the same context. At an exact tie go left.
        p = dict(self.p, planes=np.eye(WIDTH, COUNT - 1), thresholds=np.zeros(COUNT - 1))
        x = np.zeros((COUNT, WIDTH))
        for leaf in range(COUNT):
            node = leaf + COUNT - 1
            while node:
                parent = (node - 1) // 2
                x[leaf, parent] = int(node % 2 == 0)
                node = parent
        np.testing.assert_array_equal(model.route(p, x), np.arange(COUNT))

    def test_only_selected_expert_contributes(self):
        y, _, _, _, selected = model.analyze(self.p, self.x)
        key = int(selected[0])
        active = {k: w for k, w in self.p.items() if not k.startswith(("expand", "contract"))}
        active.update({f"{k}{key}": self.p[f"{k}{key}"] for k in ("expand", "contract")})
        np.testing.assert_array_equal(base.forward(active, self.x)[0], y)
        active[f"contract{key}"] = np.zeros((UNITS, WIDTH))
        attention_only = base.forward(active, self.x)[0]
        self.assertGreater(abs(y - attention_only).max(), 1e-6)
        active["o2"] = np.zeros_like(active["o2"])
        old = checkpoint.decode(objects.load()["weights"])
        original = base.forward(old, self.x)[0]
        np.testing.assert_array_equal(base.forward(active, self.x)[0], original)
        self.assertGreater(abs(original - attention_only).max(), 1e-6)

    def test_attention_mask_and_memory(self):
        short = np.array([[PAD] * (CONTEXT - 3) + [4, 5, 6]])
        y, upper, local, cross, _ = model.analyze(self.p, short)
        self.assertEqual(cross.shape, (1, WINDOWS[1], HEADS))
        for a in (upper, local, cross):
            np.testing.assert_array_equal(a[:, :-3], 0)
            np.testing.assert_allclose(a.sum(1), 1)
        np.testing.assert_allclose(y.sum(1), 1)
        self.assertFalse(np.allclose(cross, upper[:, -WINDOWS[1] :]))
        no_heads = model.analyze(self.p, short, [False] * HEADS)
        self.assertFalse(np.allclose(no_heads[3], cross))

    def test_overlapping_batch_matches_individual_prefixes(self):
        text = "<|endoftext|>".join([OPENING + ". A bird flew home."] * 4)
        rows, valid = examples(text, self.words, 4, HISTORY)
        for width in (CONTEXT, HISTORY):
            out = base.forward(self.p, rows[valid, -width - 1 : -1])[0]
            for stride in (7, 48):
                chunks = list(base.batches(self.p, rows, valid, stride, window=width))
                np.testing.assert_array_equal(np.concatenate([x for x, _ in chunks]), rows[valid])
                np.testing.assert_allclose(np.concatenate([y for _, y in chunks]), out, atol=1e-12)

    def test_ownership_survives_the_new_pass(self):
        for text, answer in [
            (OPENING, "ben"),
            (OPENING.replace("Mia gave", "Mia showed"), "mia"),
        ]:
            trace = model.predict(self.p, self.words, text, temperature=0, limit=1)
            self.assertEqual(self.words[trace[0][0]], answer)


if __name__ == "__main__":
    unittest.main()
