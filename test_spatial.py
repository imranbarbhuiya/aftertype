# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Exercise object paths, expiry, negative cues, and fallback to Events."""

import unittest

import numpy as np

import checkpoint
import event_stories
import spatial_stories as model
from story import PAD, alternate, event_ui
from story import spatial as s
from story.depth import CONTEXT
from story.events import SPAN
from story.memory import HISTORY
from story.spatial_ui import OPENING, OTHER, PRESETS


class SpatialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = model.load()
        cls.words = data["words"]
        cls.p = checkpoint.decode(data["weights"])
        cls.base = checkpoint.decode(event_stories.load()["weights"])

    def ids(self, text, width=HISTORY):
        return np.array(([PAD] * width + model.tokenize(self.words, text))[-width:])

    def check(self, text, expected, width=HISTORY):
        ans, _, path = model.retrieve(self.p, self.ids(text, width)[None, :])
        self.assertEqual([self.words[i] for i in path[0] if i], expected.split())
        self.assertEqual(
            self.words[ans[0]] if ans[0] else "",
            expected.split()[-1] if expected else "",
        )

    def test_checkpoint(self):
        self.assertEqual(sum(v.size for v in self.p.values()), 1_330_502)
        self.assertEqual(
            sum(v.size for k, v in self.p.items() if k.startswith("space")), 3530
        )
        for k, v in self.base.items():
            np.testing.assert_array_equal(self.p[k], v)
        np.testing.assert_array_equal(self.p["spaceIn"][0], 0)
        self.assertLess(len(self.words), s.PERSON_OFFSET)
        self.assertTrue(all(np.isfinite(v).all() for v in self.p.values()))

    def test_opening_and_preset(self):
        self.check(OPENING, "key box bag mia beach")
        self.check(OTHER, "key box bag ben park")
        self.check(OPENING.replace("now at", "still inside"), "key box")
        self.check(OPENING, "", CONTEXT)
        for prompt, word in ((OPENING, "beach"), (OTHER, "park")):
            winner = model.predict(self.p, self.words, prompt, temperature=0, limit=1)[
                0
            ][0]
            self.assertEqual(self.words[winner], word)
        first, second = self.ids(OPENING), self.ids(OTHER)
        (i,) = np.flatnonzero(first != second)
        css = alternate.presets(self.words, PRESETS)
        self.assertIn(f"--slot{i}:{first[i]};", css)
        self.assertTrue(css.endswith(f"{{--slot{i}:{second[i]}}}"))

    def test_moving_and_dropping(self):
        prefix = "Tom had a bag. The key was in the bag. Tom went to the store. "
        suffix = "Tom went to the park. The key was now at the"
        self.check(prefix + suffix, "key bag tom park")
        self.check(prefix + "He dropped the bag. " + suffix, "key bag store")
        self.check(prefix + "He put the key in a jar. " + suffix, "key jar")
        self.check(
            prefix + "He did not put the key in a jar. " + suffix, "key bag tom park"
        )

    def test_handoff_and_return(self):
        prefix = "Tom was at the park. Tom had a ball. Tom gave the ball to Ann. "
        self.check(
            prefix + "She went to the beach. The ball was now at the", "ball ann beach"
        )
        self.check(
            prefix + "Ann gave it back. Ann left. The ball was now at the",
            "ball tom park",
        )

    def test_pair_of_paths(self):
        scene = (
            "The book was in the box. The ring was in the cup. "
            "Ben took the box to the store. Mia took the cup to the park. "
        )
        self.check(scene + "The book was now at the", "book box ben store")
        self.check(scene + "The ring was now at the", "ring cup mia park")

    def test_six_hops_and_overflow(self):
        chain = (
            "The coin was in a cup. The cup was in a bag. The bag was in a box. "
            "The box was in a basket. Ben took the basket. He went to the park. "
        )
        self.check(
            chain + "The coin was now at the", "coin cup bag box basket ben park"
        )
        deeper = chain.replace("a cup.", "a jar. The jar was in a cup.")
        self.check(deeper + "The coin was now at the", "")
        self.check(deeper + "The jar was now at the", "jar cup bag box basket ben park")
        self.check(
            "A bag was in a box. The box was in the bag. The bag was now at the", ""
        )

    def test_capacity_and_cropped_clause(self):
        full = "The key was in the bag. " + "Tom went to the garden. " * (
            s.CAPACITY - 1
        )
        self.check(full + "The key was in the", "key bag")
        self.check(full + "Tom went to the garden. The key was in the", "")
        for width in (CONTEXT, HISTORY):
            start = "Ben went to the park. "
            end = "Ben was at the"
            extra = width - len(model.tokenize(self.words, start + end)) - 1
            prefix = start + "a " * (extra - 1) + ". "
            self.check(prefix + end, "ben park", width)
            self.check(prefix + ". " + end, "", width)
        self.check("Ben went to the park. " + "a " * SPAN + "Ben was at the", "")

    def test_unknown_holder_and_cleared_location(self):
        self.check("Ben took it to Ann. Ben was now at the", "")
        self.check("Ben was at the park. Ben took it to Ann. Ben was now at the", "")
        self.check("Mia had a key. The key was now at the", "")
        self.check(
            "The key was in a box. Tom dropped the key. The key was now at the", ""
        )

    def test_independent_switches(self):
        for prompt in (OPENING, event_ui.OPENING):
            old = event_stories.predict(self.base, self.words, prompt, limit=5)
            off = model.predict(self.p, self.words, prompt, spatial=False, limit=5)
            for (i, a, _), (j, b, _) in zip(old, off, strict=True):
                self.assertEqual(i, j)
                np.testing.assert_array_equal(a, b)
        no_events = model.predict(self.p, self.words, OPENING, events=False, limit=1)
        self.assertEqual(self.words[no_events[0][1].argmax()], "beach")

    def test_abstention_preserves_distribution(self):
        for prompt in (
            event_ui.OPENING,
            "Once upon a time there was",
            "Mia took the bag to the",
        ):
            self.check(prompt, "")
            old = event_stories.predict(self.base, self.words, prompt, limit=1)
            new = model.predict(self.p, self.words, prompt, limit=1)
            np.testing.assert_array_equal(old[0][1], new[0][1])


if __name__ == "__main__":
    unittest.main()
