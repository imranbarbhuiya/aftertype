# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Frozen-model tests of location, containment and detachment.

Each scene has two parallel chains. Cross one pair of links, leaving the
carriers, destinations, question and last 32 tokens unchanged. The location
answers must trade places. Immediate containers trade places at depth three
but stay fixed at depth six.

Depth counts the links from object to place before any drop. People take
their loads along until explicitly dropping them. The move and drop tests
start with the same four-link routes. They use different second destinations
from the first stops. Counts across tasks reuse the same eight scenes.
"""

import argparse
from collections import Counter
from typing import NamedTuple

import numpy as np

import checkpoint
from stories import tokenize
from story import UNKNOWN
from story.depth import CONTEXT
from story.memory import HISTORY, MAX_CHARS


class Scene(NamedTuple):
    items: tuple[str, str]
    people: tuple[str, str]
    first: tuple[str, str]
    second: tuple[str, str]


SCENES = (
    Scene(("coin", "ring"), ("Amy", "Tom"), ("park", "beach"), ("school", "farm")),
    Scene(("key", "shell"), ("Joe", "Ann"), ("lake", "store"), ("forest", "park")),
    Scene(("seed", "stone"), ("Sue", "Ben"), ("farm", "school"), ("beach", "lake")),
    Scene(("leaf", "button"), ("Sam", "Mia"), ("forest", "park"), ("garden", "store")),
    Scene(("ring", "key"), ("Lucy", "Tim"), ("store", "garden"), ("farm", "beach")),
    Scene(("stone", "coin"), ("Max", "Jill"), ("beach", "lake"), ("park", "school")),
    Scene(("button", "seed"), ("Lily", "Leo"), ("garden", "farm"), ("lake", "forest")),
    Scene(
        ("shell", "leaf"), ("John", "Emma"), ("school", "forest"), ("store", "garden")
    ),
)
LAYERS = (("cup", "jar"), ("bowl", "box"), ("bag", "bucket"), ("basket", "sack"))
TASKS = (
    ("walk", 3),
    ("walk", 4),
    ("walk", 5),
    ("walk", 6),
    ("move", 4),
    ("drop", 4),
    ("inside", 3),
    ("inside", 6),
)
GAP = (
    "The sun was shining. Everyone was very happy. They could hear a bird "
    "sing a song. It was a very nice day."
)


def route(scene, task, depth, side, cross):
    layers = LAYERS[: depth - 2]
    pivot = len(layers) // 2
    facts = []
    children = scene.items
    for i, parents in enumerate(layers):
        binding = parents[::-1] if cross and i == pivot else parents
        for child, parent in zip(children, binding, strict=True):
            facts.append(f"The {child} was in the {parent}.")
        # Further sentences always name the same two parents in the same order.
        children = parents
    for person, load in zip(scene.people, children, strict=True):
        facts.append(f"{person} took the {load}.")
    for person, place in zip(scene.people, scene.first, strict=True):
        facts.append(f"{person} went to the {place}.")
    if task == "drop":
        for person, load in zip(scene.people, children, strict=True):
            facts.append(f"{person} dropped the {load}.")
    if task in ("move", "drop"):
        for person, place in zip(scene.people, scene.second, strict=True):
            facts.append(f"{person} went to the {place}.")
    item = scene.items[side]
    if task == "inside":
        question = f"The {item} was still inside the"
        candidates = layers[0]
        answer = candidates[1 - side if cross and pivot == 0 else side]
    else:
        question = f"The {item} was now at the"
        candidates = scene.second if task == "move" else scene.first
        answer = candidates[1 - side if cross else side]
    return " ".join([*facts, GAP, question]), answer


def cases(words):
    ids = {word: i for i, word in enumerate(words)}
    seen = set()
    for index, scene in enumerate(SCENES):
        entities = [word for names in (*scene, *LAYERS) for word in names]
        if len(set(entities)) != len(entities):
            raise ValueError(f"Duplicate entity in {scene}")
        for task, depth in TASKS:
            pair, labels = zip(
                *(
                    route(scene, task, depth, index % 2, cross)
                    for cross in (False, True)
                ),
                strict=True,
            )
            targets = [ids[w] for w in labels]
            left, right = [
                tokenize(words, text, context=MAX_CHARS, max_chars=MAX_CHARS)
                for text in pair
            ]
            candidates = LAYERS[0] if task == "inside" else scene.first + scene.second
            if (
                UNKNOWN in left + right
                or len(left) >= HISTORY
                or Counter(left) != Counter(right)
                or sum(a != b for a, b in zip(left, right, strict=True)) != 2
                or left[-CONTEXT:] != right[-CONTEXT:]
                or any(ids[w] in left[-CONTEXT:] for w in candidates)
                or (targets[0] == targets[1]) != (task == "inside" and depth == 6)
                or seen.intersection(pair)
            ):
                raise ValueError(f"Invalid route pair {pair}")
            seen.update(pair)
            yield index, task, depth, pair, targets


def evaluate(words, predict):
    rows = {key: Counter() for key in TASKS}
    complete = np.ones(len(SCENES), dtype=bool)
    for index, task, depth, pair, targets in cases(words):
        probs = np.asarray([predict(text) for text in pair])
        if (
            probs.shape != (2, len(words))
            or not np.isfinite(probs).all()
            or (probs < 0).any()
            or not np.allclose(probs.sum(1), 1)
        ):
            raise ValueError("Expected normalized next-token probabilities")
        hits = probs.argmax(1) == targets
        rows[task, depth].update(top1=int(hits.sum()), both=int(hits.all()))
        complete[index] &= hits.all()
    return rows, complete


def compare(model):
    data = model.load()
    p, words = checkpoint.decode(data["weights"]), data["words"]
    rows, complete = evaluate(
        words, lambda t: model.predict(p, words, t, limit=1)[0][1]
    )
    n = len(SCENES)
    for (task, depth), row in rows.items():
        print(
            f"{task:6} {depth} links  top-1 {row['top1']}/{2 * n}, both {row['both']}/{n}"
        )
    total = sum(rows.values(), Counter())
    pairs = n * len(rows)
    print(f"Overall top-1 {total['top1']}/{2 * pairs}, both {total['both']}/{pairs}")
    print(f"All {2 * len(rows)} answers right for {complete.sum()}/{n} scenes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=("events", "spatial", "both"), default="both"
    )
    args = parser.parse_args()
    if args.model in ("events", "both"):
        import event_stories

        print("Events")
        compare(event_stories)
    if args.model in ("spatial", "both"):
        import spatial_stories

        print("Spatial")
        compare(spatial_stories)
