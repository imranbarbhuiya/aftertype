# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Test which word belongs to which role after exchanges outside local attention.

Each group asks about two roles under two assignments. Both candidate words
occur exactly once in both versions. A third role, when present, stays fixed.
These handwritten probes measure sensitivity to a controlled edit. They are
not a sample of natural stories or a measure of general comprehension.
"""

import argparse
import re
from collections import Counter

import numpy as np

import checkpoint
from story.depth import CONTEXT
from story.memory import HISTORY, MAX_CHARS

# The roles and answers are in corresponding order. Only the first two answers
# are exchanged. Vary the position of the unchanged third fact among the others.
OWNERSHIP = (
    (
        "Jack Sam",
        "key coin",
        "Jack had a {0} in his pocket. Sam had a {1} in his pocket.",
        "{} put his hand in his pocket and found his",
    ),
    (
        "Anna Lucy Mia",
        "doll kite drum",
        "At the store Anna picked a {0}, Mia picked a {2} and Lucy picked a {1}.",
        "The toy that {} picked was a",
    ),
    (
        "Dad Mom",
        "hat coat",
        "Dad lost his {0} and Mom lost her {1}.",
        "The thing that {} lost was a",
    ),
    (
        "Tim Joe Ben",
        "plane boat truck",
        "Ben made a toy {2}. Tim made a toy {0}. Joe made a toy {1}.",
        "Everyone wanted to see the toy that {} made. It was a",
    ),
    (
        "Sue Sara",
        "ring bell",
        "As a surprise Sue got a {0}. Sara got a {1} as a surprise.",
        "{} was happy with her gift. It was a",
    ),
    (
        "Tom Bob Max",
        "book map picture",
        "Tom took a {0} to school. Bob took a {1}. Max took a {2}.",
        "At school {} showed his friends the",
    ),
    (
        "Lily Emma",
        "shell stone",
        "On the beach a {0} was found by Lily and a {1} by Emma.",
        "The thing {} found on the beach was a",
    ),
    (
        "Amy Bella Jane",
        "cookie sandwich cake",
        "Amy had a {0} for lunch. Bella had a {1} and Jane had a {2}.",
        "For lunch {} ate a",
    ),
    (
        "John Fred",
        "ball balloon",
        "A {0} was the only toy John had. A {1} was the only toy Fred had.",
        "{} went to play with his only toy. He had a",
    ),
    (
        "Sam Ben Tim",
        "puzzle robot train",
        "Mom gave Sam a {0}. She gave Tim a {2}. For Ben she had a {1}.",
        "The gift from Mom to {} was a",
    ),
)

LOCATIONS = (
    (
        "owl fox rabbit",
        "barn cave house",
        "The owl lived in the {0}. The fox lived in the {1}. The rabbit lived in the {2}.",
        "The home of the {} was the",
    ),
    (
        "cup bowl",
        "table shelf",
        "They put the cup on the {0} and the bowl on the {1}.",
        "They left the {} on the",
    ),
    (
        "ring bell coin",
        "jar box bag",
        "The coin was in the {2}. They kept the ring in the {0} and the bell in the {1}.",
        "They kept the {} in the",
    ),
    (
        "bike truck",
        "yard garden",
        "In the {0} there was a bike. In the {1} there was a truck.",
        "The place where they saw the {} was the",
    ),
    (
        "Lily Lucy Amy",
        "store park school",
        "Lily went to the {0}. Amy went to the {2}. Lucy went to the {1}.",
        "{} was still at the",
    ),
    (
        "kitten puppy",
        "bed chair",
        "The kitten was hiding under the {0} while the puppy was hiding under the {1}.",
        "To find the {} they looked under the",
    ),
    (
        "bear lion elephant",
        "forest farm hill",
        "They saw a bear near the {0}, a lion near the {1} and an elephant near the {2}.",
        "They saw the {} near the",
    ),
    (
        "letter map",
        "door window",
        "He hid the letter behind the {0}. Behind the {1} he hid the map.",
        "He had hidden the {} behind the",
    ),
    (
        "frog turtle duck",
        "lake pond river",
        "The duck swam in the {2}. The frog swam in the {0} and the turtle in the {1}.",
        "The {} was swimming in the",
    ),
    (
        "apple egg",
        "basket bucket",
        "Out of the {0} came an apple. Out of the {1} came an egg.",
        "The {} came out of the",
    ),
)

NAMES = (
    (
        "horse cow",
        "Mia Sally",
        "On the farm there was a horse named {0} and a cow named {1}.",
        "The name of the {} on the farm was",
    ),
    (
        "doctor teacher farmer",
        "Joe Fred Sam",
        "The doctor was called {0}. The farmer was called {2}. The teacher was called {1}.",
        "Everyone called the {} by his name. It was",
    ),
    (
        "old young",
        "John Tom",
        "An old man named {0} met a young man named {1}.",
        "The young man and the old man became friends. The {} man was named",
    ),
    (
        "green pink yellow",
        "Jane Sue Amy",
        "{2} wore a yellow dress. {0} wore a green dress. {1} wore a pink dress.",
        "The girl who wore the {} dress was",
    ),
    (
        "sing dance",
        "Lucy Anna",
        "One girl loved to sing. Her name was {0}. Another loved to dance. Her name was {1}.",
        "The girl who loved to {} was called",
    ),
    (
        "mouse squirrel bunny",
        "Max Bob Ben",
        "A mouse called {0}, a squirrel called {1} and a bunny called {2} were friends.",
        "The {} had a name. It was",
    ),
    (
        "sister mom",
        "Sara Lisa",
        "Her sister was {0} and her mom was {1}.",
        "She remembered the name of her {}. It was",
    ),
    (
        "snowman robot dragon",
        "Billy Jack Jerry",
        "He named the snowman {0}. He named the dragon {2} and the robot {1}.",
        "He gave the {} the name",
    ),
    (
        "boat ship",
        "Luna Bella",
        "The name of the boat was {0}. The name of the ship was {1}.",
        "The {} was called",
    ),
    (
        "ball kite doll",
        "Emma Ann Lily",
        "The girl with a ball was {0}. {2} had a doll. The girl with a kite was {1}.",
        "The girl who had the {} was named",
    ),
)

COLORS = (
    (
        "apple flower leaf",
        "red yellow green",
        "He painted the apple {0}, the flower {1} and the leaf {2}.",
        "The color he used for the {} was",
    ),
    (
        "bus car",
        "blue white",
        "A {0} bus stopped next to a {1} car.",
        "They could see the color of the {}. It was",
    ),
    (
        "Anna Mia Sara",
        "purple pink yellow",
        "Sara had a {2} bag. Anna had a {0} bag. Mia had a {1} bag.",
        "The bag that {} had was",
    ),
    (
        "kitten puppy",
        "black brown",
        "The kitten was {0} but the puppy was {1}.",
        "The color of the {} was",
    ),
    (
        "chair table door",
        "green blue white",
        "She made the chair {0}. She made the door {2}. She made the table {1}.",
        "She wanted the {} to be the same color as before. It was",
    ),
    (
        "hat scarf",
        "red purple",
        "A {0} hat and a {1} scarf were on the bed.",
        "The {} on the bed was",
    ),
    (
        "Bob Sam Tim",
        "gray black brown",
        "Bob wore a {0} shirt. Sam wore a {1} shirt. Tim wore a {2} shirt.",
        "The color of the shirt {} wore was",
    ),
    (
        "star moon",
        "yellow white",
        "For the star she used {0}. For the moon she used {1}.",
        "She painted the {} with the color",
    ),
    (
        "big small tiny",
        "blue red green",
        "The tiny box was {2}. The big box was {0} and the small box was {1}.",
        "They remembered that the {} box was",
    ),
    (
        "bike truck",
        "pink orange",
        "The bike and the truck were different colors. The bike was {0}. The truck was {1}.",
        "The color they saw on the {} was",
    ),
)

CATEGORIES = {"ownership": OWNERSHIP, "location": LOCATIONS, "name": NAMES, "color": COLORS}

# Every scenario runs once. The filler varies across scenarios and remains
# identical across the four scored prompts and any controls in one group.
PASSAGES = (
    (
        "The sun was up and it was warm outside. It was a good day to play. Everyone wanted "
        "to have fun together until it was time to go home. They laughed a lot."
    ),
    (
        "It started to rain. The children did not want to get wet. They ran inside as fast as "
        "they could. They had to wait a long time before they could go outside again."
    ),
    (
        "A little bird flew high in the sky. The children looked up to watch it fly. It went "
        "far away and soon they could not see it anymore. They wanted to see it again."
    ),
    (
        "It was time to eat. Everyone was hungry. There was enough food for everyone to "
        "share. They sat down together and talked about all the fun things they wanted to do "
        "the next day."
    ),
    (
        "The wind blew and the trees made a funny sound. Everyone stopped to listen. It was "
        "very quiet for a while. Then the wind blew again and the funny noise came back."
    ),
)
LATER = (
    "A long time went by. The sun came out. Some children were playing outside. "
    "They ran around and around and then stopped to rest. They sat down in the grass. "
    "They told each other a story. It was a funny story and soon they were all laughing."
)


def cases(words):
    """Validate the answer positions and the exact changed words before scoring."""
    ids = {word: i for i, word in enumerate(words)}
    seen = set()
    for index, (category, groups) in enumerate(CATEGORIES.items()):
        for number, (roles, answers, opening, question) in enumerate(groups):
            keys = roles.split()
            values = answers.split()
            targets = [ids[word.lower()] for word in values]
            assert len(keys) == len(values) == len(set(targets)) in (2, 3)
            assert opening not in seen
            seen.add(opening)
            swapped = [values[1], values[0], *values[2:]]
            middle = PASSAGES[(index + number) % len(PASSAGES)]
            if number >= len(PASSAGES):
                middle += " " + LATER
            prompts = []
            for key in keys:
                pair = [
                    f"{opening.format(*assignment)} {middle} {question.format(key)}"
                    for assignment in (values, swapped)
                ]
                if any(len(text) > MAX_CHARS for text in pair):
                    raise ValueError("Prompt exceeds the reader limit")
                left, right = (re.findall(r"[a-z]+|\.", text.lower()) for text in pair)
                edits = [i for i, (a, b) in enumerate(zip(left, right, strict=True)) if a != b]
                if (
                    len(left) > HISTORY
                    or not set(left + right) <= ids.keys()
                    or Counter(left) != Counter(right)
                    or len(edits) != 2
                    or {left[i] for i in edits} != set(answers.lower().split()[:2])
                    or any(
                        left.count(v) != 1 or v in left[-CONTEXT:] for v in answers.lower().split()
                    )
                ):
                    raise ValueError(f"Invalid test group {category} {number + 1}")
                prompts.append(pair)
            yield category, targets, prompts


def score(probs, targets):
    """Index distributions by queried role, assignment and vocabulary ID."""
    a, b = targets[:2]
    expected = np.array([[a, b], [b, a]])
    role, version = np.indices(expected.shape)
    correct = probs[role, version, expected]
    other = probs[role, version, expected[:, ::-1]]
    # A tie never earns a preference. Winning one role requires the ranking
    # to flip under the exchange, even if neither candidate is the top token.
    preferred = (correct > other).all(axis=1)
    hits = probs[:2].argmax(axis=-1) == expected
    counts = Counter(
        groups=1,
        pairs=preferred.sum(),
        both=int(preferred.all()),
        hits=hits.sum(),
        top_pairs=hits.all(axis=1).sum(),
        top_groups=int(hits.all()),
        assigned=correct.sum(),
        other=other.sum(),
    )
    if len(targets) == 3:
        best = probs[2].argmax(axis=-1)
        counts.update(
            controls=1,
            changed=int(best[0] != best[1]),
            retained=int((best == targets[2]).all()),
            tv=np.abs(probs[2, 0] - probs[2, 1]).sum() / 2,
        )
    return counts


def report(label, counts):
    n = counts["groups"]
    print(
        f"{label:12} preferred pairs {counts['pairs']}/{2 * n}, both roles {counts['both']}/{n}. "
        f"Top-1 {counts['hits']}/{4 * n}, pairs {counts['top_pairs']}/{2 * n}, "
        f"both roles {counts['top_groups']}/{n}. "
        f"Mean P(target) {counts['assigned'] / (4 * n):.2%}, P(other) {counts['other'] / (4 * n):.2%}."
    )


def evaluate(words, distribution):
    totals = Counter()
    groups = {category: Counter() for category in CATEGORIES}
    extra = Counter()
    for category, targets, prompts in cases(words):
        probs = np.asarray([[distribution(text) for text in pair] for pair in prompts])
        if (
            probs.shape != (len(targets), 2, len(words))
            or not np.isfinite(probs).all()
            or (probs < 0).any()
            or not np.allclose(probs.sum(axis=-1), 1)
        ):
            raise ValueError("Invalid next-token probabilities")
        result = score(probs, targets)
        groups[category].update(result)
        totals.update(result)
        if len(targets) == 3:
            extra.update(result)
    for label, counts in groups.items():
        report(label, counts)
    report("With third", extra)
    report("All", totals)
    n = totals["controls"]
    print(
        f"Unchanged third role: top-1 changed {totals['changed']}/{n}, "
        f"both choices correct {totals['retained']}/{n}, mean total variation {totals['tv'] / n:.4f}."
    )
    return totals


def run(kind):
    if kind == "experts":
        import expert_stories as model

        options = {}
    elif kind == "objects":
        import object_stories as model

        options = {}
    elif kind == "memory":
        import memory_stories as model

        options = {}
    else:
        import association_stories as model

        options = {"associations": kind == "on"}
    data = model.load()
    p = checkpoint.decode(data["weights"])
    words = data["words"]

    def distribution(text):
        return model.predict(p, words, text, limit=1, **options)[0][1]

    print(kind, flush=True)
    evaluate(words, distribution)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=("memory", "off", "on", "objects", "experts", "all"),
        default="all",
    )
    args = parser.parse_args()
    for kind in ("memory", "off", "on", "objects", "experts"):
        if args.model in (kind, "all"):
            run(kind)
