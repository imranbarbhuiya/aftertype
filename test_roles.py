# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Exercise the learned reader, its training gradients and its effect on Experts."""

import unittest

import numpy as np

import checkpoint
import expert_stories
import role_stories as model
import train_roles
from story import PAD, alternate
from story.depth import CONTEXT
from story.memory import HISTORY
from story.role_ui import OPENING, OTHER, PRESETS
from story.roles import HIDDEN, MAX_GAIN, MAX_LEAD, QUERY, TAGS


class RoleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = model.load()
        cls.words = data["words"]
        cls.p = checkpoint.decode(data["weights"])
        cls.base = checkpoint.decode(expert_stories.load()["weights"])

    def window(self, text, width=HISTORY):
        return np.array([([PAD] * width + model.tokenize(self.words, text))[-width:]])

    def test_checkpoint(self):
        self.assertEqual(sum(w.size for w in self.p.values()), 1322001)
        self.assertEqual(
            sum(w.size for k, w in self.p.items() if k.startswith("role")), 6358
        )
        for k, v in self.base.items():
            np.testing.assert_array_equal(self.p[k], v)
        self.assertTrue(all(np.isfinite(v).all() for v in self.p.values()))

    def test_answers(self):
        place = (
            "The apple was in the box. The key was in the cup. They found the {} in the"
        )
        for text, answer in [
            (OPENING, "mia"),
            (OTHER, "lily"),
            (OPENING.replace("Mia", "Ben"), "ben"),
            (place.format("apple"), "box"),
            (place.format("key"), "cup"),
            ("Lily smiled. Tim did not smile. The child who smiled was", "lily"),
            ("Max had a drum. He gave it to Joe. Now the boy with the drum was", "joe"),
        ]:
            with self.subTest(text=text):
                step = model.predict(self.p, self.words, text, temperature=0, limit=1)[
                    0
                ]
                self.assertEqual(self.words[step[0]], answer)

    def test_ties_and_abstention(self):
        for text in (
            "The sun was up.",
            "Mia painted a star",
            "The boy who ran was",
            "Lily did not smile. The girl who smiled was",
        ):
            word, age, gain = model.retrieve(self.p, self.window(text))
            self.assertEqual((word.item(), age.item(), gain.item()), (0, 0, 0))
        x = self.window("Lily smiled. Mia smiled. The girl who smiled was")
        word, age, _ = model.retrieve(self.p, x)
        self.assertEqual(self.words[word[0]], "mia")
        self.assertEqual(x[0, -age[0]], word[0])

    def test_oldest_visible_token(self):
        # Leave no other person in the window after eviction.
        prefix = "Mia painted a star. The girl who painted the star was"
        for width in (CONTEXT, HISTORY):
            gap = width - len(model.tokenize(self.words, prefix))
            text = prefix.replace("The girl", "a " * gap + "The girl")
            x = self.window(text, width)
            word, age, _ = model.retrieve(self.p, x)
            self.assertEqual((self.words[word[0]], age.item()), ("mia", width))
            evicted = self.window(text.replace("The girl", "a The girl"), width)
            self.assertFalse(model.retrieve(self.p, evicted)[1].any())

    def test_score_caps(self):
        x = np.repeat(self.window(OPENING), 3, axis=0)
        scores = np.zeros((len(x), len(self.words)))
        mia = self.words.index("mia")
        scores[1:, mia] = -20
        model.adjust(scores, self.p, x, mia, np.array([0, 0, MAX_GAIN]))
        np.testing.assert_array_equal(scores[:, mia], [MAX_LEAD, -20 + MAX_GAIN, -20])
        self.assertEqual(np.count_nonzero(scores), 3)

    def test_off_is_experts(self):
        for text in (OPENING, OTHER):
            old = expert_stories.predict(self.base, self.words, text, limit=4)
            off = model.predict(self.p, self.words, text, roles=False, limit=4)
            for (a, p, _), (b, q, _) in zip(old, off, strict=True):
                self.assertEqual(a, b)
                np.testing.assert_array_equal(p, q)

    def test_presets_supply_only_prompt_ids(self):
        css = alternate.presets(self.words, PRESETS)
        first, second = [self.window(t)[0] for t in (OPENING, OTHER)]
        for i in np.flatnonzero(first):
            self.assertIn(f"--slot{i}:{first[i]};", css)
        (i,) = np.flatnonzero(first != second)
        self.assertTrue(css.endswith(f"{{--slot{i}:{second[i]}}}"))

    def test_marginal_loss_gradient(self):
        # Two correct edges for one prompt. A second prompt should use the null edge.
        rng = np.random.default_rng(21)
        p = {
            "roleInput": rng.normal(0, 0.05, (QUERY * TAGS, HIDDEN)),
            "roleBias": np.full(HIDDEN, 0.5),
            "roleOut": rng.normal(0, 0.1, (HIDDEN, 2 * train_roles.WIDTH)),
            "roleBase": np.zeros(2 * train_roles.WIDTH),
        }
        inputs = (
            rng.integers(0, TAGS, (2, QUERY)),
            np.array([0, 3, 5]),
            np.array([[0, 9, 1], [1, 11, 0], [0, 12, 1], [1, 9, 0], [2, 12, 0]]),
            np.array([1, 0]),
        )
        _, grads = train_roles.objective(p, *inputs)
        for k, w in p.items():
            direction = rng.normal(size=w.shape)
            delta = 1e-6 * direction

            def loss(adjustment, k=k, w=w):
                return train_roles.objective({**p, k: w + adjustment}, *inputs)[0]

            estimate = (loss(delta) - loss(-delta)) / 2e-6
            self.assertAlmostEqual(estimate, (grads[k] * direction).sum(), places=6)


if __name__ == "__main__":
    unittest.main()
