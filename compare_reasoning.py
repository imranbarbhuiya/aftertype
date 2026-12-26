# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Small, fixed next-word contrasts. Keep these examples out of model selection.

The intended word is one plausible continuation. The predictor sees only the
story prefix. On a contrast it must rank the intended word above its foil under
both edits, reversing its preference. Controls instead require a stable answer.
Ignoring the edit can earn half the forced choices but no contrast pairs.
Actor and place stories repeat at two distances. Report those separately.
"""

import re
from collections import Counter

import numpy as np

import checkpoint
from story.depth import CONTEXT
from story.memory import HISTORY, MAX_CHARS

# The two completions never occur in either input in these first two sets.
# fmt: off
PHYSICAL = (
    ("bird", "fish", "The little {} wanted to go far away. It could", "fly", "swim"),
    ("pillow", "rock", "Sue put her head on the {}. It felt very", "soft", "hard"),
    ("fire", "snow", "Tim held his hands near the {}. His hands got very", "hot", "cold"),
    ("rocks", "leaves", "The bag was full of {}. When Dad picked it up it felt very", "heavy", "light"),
    ("girl", "bird", "The little {} wanted to sleep. She went back to her", "bed", "nest"),
    ("night", "day", "It was {}. Jack looked up into the sky and saw the", "moon", "sun"),
    ("rabbit", "turtle", "The children watched a {} move. It was very", "fast", "slow"),
    ("elephant", "ant", "The dog saw an {} next to him. To the dog it looked very", "big", "small"),
    ("duck", "dog", "The {} picked up some food with its", "beak", "mouth"),
    ("snow", "grass", "There was {} all over the yard. From the window the yard looked", "white", "green"),
    ("boat", "plane", "A {} can move through the", "water", "air"),
    ("cat", "dog", "On the farm a {} had a baby. Her baby was a little", "kitten", "puppy"),
)

EFFECT = (
    ("hungry", "thirsty", "Ben was {}. He wanted something to", "eat", "drink"),
    ("fixed", "broke", "Max {} the only toy Amy had. This made Amy very", "happy", "sad"),
    ("won", "lost", "Ann {} the race. After the race she started to", "smile", "cry"),
    ("dark", "bright", "The room was too {}. To help, Dad turned the light", "on", "off"),
    ("started", "stopped", "The rain {}. The children wanted to play so they ran", "inside", "outside"),
    ("draw", "dance", "Lisa wanted to {}. She asked her mom for some", "crayons", "music"),
    ("sleep", "sit", "Bob needed a place to {}. He looked for a", "bed", "chair"),
    ("wet", "dirty", "His clothes were very {}. His mom wanted to", "dry", "clean"),
    ("hurt", "got a gift from", "Tom had just {} his friend. He wanted to say", "sorry", "thank"),
    ("swim", "buy toys", "The children wanted to {}. Their dad took them to the", "pool", "store"),
    ("open a lock", "eat her soup", "Sara wanted to {}. To do that she needed a", "key", "spoon"),
    ("loud", "quiet", "The music was too {}. To make it better Mom turned it", "down", "up"),
)

# Ask about both roles before and after exchanging the two words. The word
# counts stay identical. Always picking the first or last mention will fail.
ACTOR = (
    ("Emma", "Sally", "{0} laughed but {1} cried.", "The girl who laughed was", "The girl who cried was"),
    ("Fred", "Joe", "{1} sang a song and {0} told a story.", "The boy who told the story was", "The boy who sang the song was"),
    ("Tom", "Max", "{0} saw {1} fall. {1} got up with help from {0}.", "The boy who helped was", "The boy who fell was"),
    ("Amy", "Jen", "{0} pushed {1} on the swing.", "The girl who pushed was", "The girl on the swing was"),
    ("Ben", "Jack", "{0} lost the game. {1} won it.", "The name of the boy who lost was", "The name of the boy who won was"),
    ("Anna", "Lucy", "{1} opened the door and {0} closed it.", "The girl who closed the door was", "The girl who opened the door was"),
    ("John", "Sam", "{1} fixed the chair. {0} painted the wall.", "The boy who painted something was", "The boy who fixed something was"),
    ("Mia", "Lily", "{0} ran away and {1} tried to catch her.", "The girl running away was", "The girl trying to catch her was"),
)

PLACE = (
    ("rock", "tree", "A frog hid behind a {0}. A mouse hid behind a {1}.", "The frog was behind the", "The mouse was behind the"),
    ("bench", "chair", "The bag was under the {1} and the ball was under the {0}.", "They found the ball under the", "They found the bag under the"),
    ("forest", "garden", "Some bugs lived in the {0}. Some ants lived in the {1}.", "The bugs lived in the", "The ants lived in the"),
    ("jar", "cup", "She put the milk in the {1} and the juice in the {0}.", "She left the juice in the", "She left the milk in the"),
    ("door", "window", "A puppy waited by the {0}. A kitten waited by the {1}.", "The puppy sat by the", "The kitten sat by the"),
    ("hill", "beach", "The friends saw a plane near the {1} and a boat near the {0}.", "They saw the boat near the", "They saw the plane near the"),
    ("box", "basket", "Inside the {0} was a key. Inside the {1} was a ring.", "The key was inside the", "The ring was inside the"),
    ("school", "park", "Tim went to the {1}. Bob went to the {0}.", "Bob was at the", "Tim was at the"),
)

# Change incidental information while preserving the cue and the answer.
CONTROLS = (
    ("red", "blue", "The {} bag was full of rocks. It felt very", "heavy", "light"),
    ("little", "big", "The {} dog had a baby. Her baby was a little", "puppy", "kitten"),
    ("Tom", "Sam", "{} was very hungry. He wanted something to", "eat", "drink"),
    ("morning", "night", "That {} the music was too loud. Mom turned it", "down", "up"),
    ("smiled", "laughed", "Lily sang and Mia {}. The girl who sang was", "Lily", "Mia"),
    ("green", "pink", "Lucy wore a {} hat. Sue was the one who fell. The girl who fell was", "Sue", "Lucy"),
    ("box", "bag", "The book was in a {}. The ball was on the floor. They found the ball on the", "floor", "bed"),
    ("bed", "chair", "By the {} was a cat. The mouse hid in a hole. The mouse was in the", "hole", "garden"),
)
# fmt: on

GAP = (
    "Before long, everyone wanted a rest. It was a warm day and the sun was high in the sky. "
    "For a while they did nothing but look up at the clouds and talk about what they could see."
)


def contrasts():
    for label, rows in (
        ("physical", PHYSICAL),
        ("effect", EFFECT),
        ("control", CONTROLS),
    ):
        for a, b, prompt, first, second in rows:
            yield label, [prompt.format(a), prompt.format(b)], (first, second)
    for label, rows in (("actor", ACTOR), ("place", PLACE)):
        for distance, bridge in (("near", ""), ("far", GAP + " ")):
            for a, b, opening, left, right in rows:
                versions = [opening.format(a, b), opening.format(b, a)]
                for cue, answers in ((left, (a, b)), (right, (b, a))):
                    yield (
                        f"{label}_{distance}",
                        [f"{v} {bridge}{cue}" for v in versions],
                        answers,
                    )


def validate(label, pair, answers, vocab):
    left, right = [re.findall(r"[a-z]+|\.", text.lower()) for text in pair]
    if (
        max(len(left), len(right)) > HISTORY
        or max(map(len, pair)) > MAX_CHARS
        or not set(left + right + answers) <= vocab.keys()
        or left == right
        or left[-2:] != right[-2:]
    ):
        raise ValueError(f"Invalid {label} pair")
    if label in ("physical", "effect") and set(answers).intersection(left + right):
        raise ValueError("A candidate occurs in an inference prompt")
    if label.endswith(("_near", "_far")):
        if Counter(left) != Counter(right):
            raise ValueError("Role swap changed word counts")
        if label.endswith("_near") and len(left) > CONTEXT:
            raise ValueError("A near prompt extends beyond local attention")
        if label.endswith("_far") and (
            left[-CONTEXT:] != right[-CONTEXT:] or set(answers).intersection(left[-CONTEXT:])
        ):
            raise ValueError("A distant answer is visible locally")


def score(probs, targets, control=False):
    """Use strict forced choices and compare top-1 against the entire vocabulary."""
    expected = [targets[0], targets[0]] if control else targets
    foil = [targets[1], targets[1]] if control else targets[::-1]
    true = probs[[0, 1], expected]
    other = probs[[0, 1], foil]
    preferred = true > other
    best = probs.argmax(axis=1)
    hits = best == expected
    return Counter(
        pairs=1,
        forced=int(preferred.sum()),
        both_forced=int(preferred.all()),
        top1=int(hits.sum()),
        both_top1=int(hits.all()),
        target_probability=float(true.sum()),
        changed=int(best[0] != best[1]),
        tv=float(np.abs(probs[0] - probs[1]).sum() / 2),
    )


def evaluate(words, predict):
    """predict(prompt) returns a 1-D array of raw probabilities in words order."""
    vocab = {word: i for i, word in enumerate(words)}
    results = {}
    seen = set()
    for label, pair, names in contrasts():
        answers = [word.lower() for word in names]
        validate(label, pair, answers, vocab)
        if seen.intersection(pair):
            raise ValueError("Repeated input")
        seen.update(pair)
        probs = np.asarray([predict(text) for text in pair])
        if (
            probs.shape != (2, len(words))
            or not np.isfinite(probs).all()
            or (probs < 0).any()
            or not np.allclose(probs.sum(1), 1)
        ):
            raise ValueError("Expected normalized first-step probabilities")
        counts = score(probs, [vocab[word] for word in answers], label == "control")
        results.setdefault(label, Counter()).update(counts)
    return results


def report(results):
    for label, row in results.items():
        n = row["pairs"]
        extra = ""
        if label == "control":
            extra = f", top-1 changed {row['changed']}/{n}, mean TV {row['tv'] / n:.4f}"
        print(
            f"{label:12} forced {row['forced']}/{2 * n}, both {row['both_forced']}/{n}. "
            f"Top-1 {row['top1']}/{2 * n}, both {row['both_top1']}/{n}. "
            f"Mean P(target) {row['target_probability'] / (2 * n):.2%}{extra}"
        )


if __name__ == "__main__":
    import event_stories
    import expert_stories
    import object_stories
    import role_stories

    def compare(model):
        data = model.load()
        params = checkpoint.decode(data["weights"])
        vocabulary = data["words"]

        def predict(prompt):
            return model.predict(params, vocabulary, prompt, limit=1)[0][1]

        report(evaluate(vocabulary, predict))

    print("Object memory")
    compare(object_stories)
    print("Experts")
    compare(expert_stories)
    print("Roles")
    compare(role_stories)
    print("Events")
    compare(event_stories)
