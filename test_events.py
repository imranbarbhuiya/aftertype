# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Check event classification, replay, expiry, and exact fallback to Roles."""

import unittest

import numpy as np

import checkpoint
import event_stories as model
import role_stories
import train_events
from story import PAD, alternate
from story.depth import CONTEXT
from story.event_ui import OPENING, OTHER, PRESETS
from story.events import CAPACITY, CURRENT, HIDDEN, PASS, RETURN, SHOW, SPAN, TAGS
from story.memory import HISTORY


class EventTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model_data = model.load()
        cls.words = model_data["words"]
        cls.p = checkpoint.decode(model_data["weights"])
        cls.base = checkpoint.decode(role_stories.load()["weights"])

    def ids(self, text, width=HISTORY):
        return np.array(([PAD] * width + model.tokenize(self.words, text))[-width:])

    def answer(self, text, width=HISTORY):
        ids = self.ids(text, width)[None, :]
        answer, _, _ = model.retrieve(self.p, ids)
        return self.words[answer[0]] if answer[0] else None

    def test_checkpoint(self):
        self.assertEqual(sum(v.size for v in self.p.values()), 1326972)
        self.assertEqual(
            sum(v.size for k, v in self.p.items() if k.startswith("event")), 4971
        )
        for k, v in self.base.items():
            np.testing.assert_array_equal(self.p[k], v)
        np.testing.assert_array_equal(self.p["eventIn"][0], 0)
        self.assertTrue(all(np.isfinite(v).all() for v in self.p.values()))

    def test_phrase_writes(self):
        clauses = [
            "Amy gave it to Tom",
            "Amy showed it to Tom",
            "Amy gave it back",
            "Amy did not give it back",
            "Amy wanted to give it to Tom",
        ]
        classes = model.vocabulary()[np.stack([self.ids(c, SPAN) for c in clauses])]
        np.testing.assert_array_equal(
            model.classify(self.p, classes, True), [PASS, SHOW, RETURN, 0, 0]
        )

    def test_demo_and_independent_actions(self):
        facts = OPENING.rsplit(".", 1)[0] + ". "
        for prompt, word in [
            (OPENING, "timmy"),
            (OTHER, "ben"),
            (facts + "The boy who kicked the ball was", "jerry"),
            (facts + "The boy who caught the ball was", "timmy"),
            (facts + "Lily got the ball from", "timmy"),
            (OPENING.replace("Lily gave it back.", "Lily kept it."), "lily"),
        ]:
            with self.subTest(prompt=prompt):
                self.assertEqual(self.answer(prompt), word)
                token = model.predict(
                    self.p, self.words, prompt, limit=1, temperature=0
                )[0][0]
                self.assertEqual(self.words[token], word)

    def test_nested_returns_and_independent_inventory(self):
        text = (
            "Ben had a ball. Max had a kite. Ben gave it to Amy. Amy gave it to Tim. "
        )
        for name in ("tim", "amy", "ben"):
            self.assertEqual(self.answer(text + "The ball was now with"), name)
            self.assertEqual(self.answer(text + "The kite was now with"), "max")
            text += "He gave it back. " if name == "tim" else "She gave it back. "

    def test_distinct_holder_history(self):
        text = OPENING.replace("He gave", "Timmy kept it. He gave")
        _, mode, trace = model.retrieve(self.p, self.ids(text)[None, :])
        self.assertEqual(mode[0], CURRENT)
        self.assertEqual(
            [self.words[j] for j in trace[0]], ["jerry", "timmy", "lily", "timmy"]
        )
        _, mode, trace = model.retrieve(self.p, self.ids(OPENING + " Timmy")[None, :])
        self.assertEqual(mode[0], 0)
        np.testing.assert_array_equal(trace, 0)

    def test_unnamed_first_giver(self):
        question = "Amy gave it to Lily. The one who first gave the ball was"
        self.assertEqual(self.answer("Tim gave a ball to Amy. " + question), "tim")
        self.assertIsNone(self.answer("A boy gave a ball to Amy. " + question))

    def test_window_and_expiry(self):
        for width in (CONTEXT, HISTORY):
            base = "Ben had a ball. The ball was now with"
            extra = width - len(model.tokenize(self.words, base)) - 1
            prefix = "Ben had a ball. " + "a " * (extra - 1) + ". "
            self.assertEqual(
                self.answer(prefix + "The ball was now with", width), "ben"
            )
            # Both clause boundaries must survive. A cropped fact cannot leak.
            self.assertIsNone(self.answer(prefix + ". The ball was now with", width))
        self.assertIsNone(self.answer("Lily gave it back. The ball was now with"))
        self.assertIsNone(
            self.answer("Mia had a ball. " + "a " * SPAN + "The ball was with")
        )

    def test_capacity(self):
        full = "Tom had a key. " + "Ann had a hat. " * (CAPACITY - 1)
        self.assertEqual(self.answer(full + "The key was with"), "tom")
        self.assertIsNone(self.answer(full + "Ann had a hat. The key was with"))

    def test_disabled_is_roles(self):
        old = role_stories.predict(self.base, self.words, OPENING, limit=6)
        off = model.predict(self.p, self.words, OPENING, events=False, limit=6)
        for (a, p, _), (b, q, _) in zip(old, off, strict=True):
            self.assertEqual(a, b)
            np.testing.assert_array_equal(p, q)

    def test_separate_word_presets(self):
        first, second = map(self.ids, (OPENING, OTHER))
        css = alternate.presets(self.words, PRESETS)
        (i,) = np.flatnonzero(first != second)
        self.assertIn(f"--slot{i}:{first[i]};", css)
        self.assertTrue(css.endswith(f"{{--slot{i}:{second[i]}}}"))

    def test_gradient(self):
        rng = np.random.default_rng(17)
        x = rng.normal(size=(6, TAGS * 2 + 1))
        labels = np.array([PASS, SHOW, RETURN, 0, CURRENT, 0])
        p = {
            "eventIn": rng.normal(0, 0.02, (2 * TAGS + 1, HIDDEN)),
            "eventBias": np.full(HIDDEN, 0.8),
            "eventOut": rng.normal(0, 0.2, (HIDDEN, 11)),
            "eventBase": np.zeros(11),
        }
        _, grad = train_events.objective(p, x, labels)
        for k, w in p.items():
            d = rng.normal(size=w.shape)
            hi, lo = (
                train_events.objective({**p, k: w + eps * d}, x, labels)[0]
                for eps in (1e-6, -1e-6)
            )
            self.assertAlmostEqual((hi - lo) / 2e-6, (grad[k] * d).sum(), places=6)


if __name__ == "__main__":
    unittest.main()
