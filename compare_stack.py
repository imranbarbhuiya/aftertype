# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""A controlled reversal task for the frozen checkpoints.

The game asks for the object to retrace its path. Each anonymous return
undoes one forward handoff, with the new holder taking the next turn.
This is a convention for the exercise, not the only possible interpretation
of repeated pronouns in prose. Test every depth, including no returns.

Each pair exchanges two intermediate donors and keeps both endpoints
fixed. Only two of the five answers should change. All thirty pairs have
the same 32-token suffix within the pair, with no candidate visible there.
"""

import argparse
from collections import Counter
from itertools import pairwise

import numpy as np

import checkpoint
from stories import tokenize
from story import UNKNOWN
from story.depth import CONTEXT
from story.memory import HISTORY, MAX_CHARS

# Rotate which two intermediate positions trade places. Each position moves
# in four pairs and stays put in two. The tuple runs from origin to endpoint.
GAMES = (
    ("kite", "She", ("Lucy", "Jen", "Lila", "Jill", "Mia"), (1, 2)),
    ("bell", "He", ("Tom", "Fred", "Leo", "Bob", "Jack"), (2, 3)),
    ("map", "She", ("Emma", "Sara", "Lily", "Amy", "Sue"), (1, 3)),
    ("drum", "He", ("John", "Sam", "Joe", "Ben", "Max"), (1, 2)),
    ("key", "She", ("Sarah", "Anna", "Jane", "Lisa", "Ann"), (2, 3)),
    ("ball", "He", ("Billy", "Tim", "Jerry", "Tommy", "Timmy"), (1, 3)),
)
DEPTHS = range(5)


def prompt(item, pronoun, path, depth):
    facts = [f"{path[0]} had a {item}."]
    facts.extend(f"{a} gave it to {b}." for a, b in pairwise(path))
    facts.append(
        "A bird was singing in a tree. The sun was high in the sky. "
        "It was a nice day for a game. "
        f"Now it was time for the {item} to go back the way it came."
    )
    facts.extend([f"{pronoun} gave it back."] * depth)
    return " ".join([*facts, f"The {item} was now with"])


def cases(words):
    ids = {w: i for i, w in enumerate(words)}
    seen = set()
    for game, (item, pronoun, path, (i, j)) in enumerate(GAMES):
        if not (0 < i < j < 4 and len(set(path)) == len(path) == 5):
            raise ValueError("Expected five distinct names and two interior positions")
        swapped = list(path)
        swapped[i], swapped[j] = swapped[j], swapped[i]
        candidates = {ids[name.lower()] for name in path}
        for depth in DEPTHS:
            routes = (path, swapped)
            pair = [prompt(item, pronoun, route, depth) for route in routes]
            target = [ids[route[-1 - depth].lower()] for route in routes]
            left, right = [
                tokenize(words, text, context=MAX_CHARS, max_chars=MAX_CHARS)
                for text in pair
            ]
            if (
                UNKNOWN in left + right
                or len(left) > HISTORY
                or left == right
                or Counter(left) != Counter(right)
                or left[-CONTEXT:] != right[-CONTEXT:]
                or candidates.intersection(left[-CONTEXT:])
                or not candidates.issubset(left)
                or seen.intersection(pair)
            ):
                raise ValueError(f"Invalid route or visible candidate in {pair}")
            seen.update(pair)
            yield game, depth, pair, target


def evaluate(words, predict):
    rows = [Counter() for _ in DEPTHS]
    paths = np.ones((len(GAMES), 2), dtype=bool)
    for game, depth, pair, target in cases(words):
        probs = np.asarray([predict(text) for text in pair])
        if (
            probs.shape != (2, len(words))
            or not np.isfinite(probs).all()
            or (probs < 0).any()
            or not np.allclose(probs.sum(1), 1)
        ):
            raise ValueError("Expected normalized next-token probabilities")
        hits = probs.argmax(1) == target
        paths[game] &= hits
        changed = target[0] != target[1]
        rows[depth].update(
            top1=int(hits.sum()),
            both=int(hits.all()),
            swaps=int(changed),
            followed=int(changed and hits.all()),
        )
    return rows, paths


def compare(model):
    data = model.load()
    p, words = checkpoint.decode(data["weights"]), data["words"]
    rows, paths = evaluate(words, lambda t: model.predict(p, words, t, limit=1)[0][1])
    n = len(GAMES)
    for depth, row in enumerate(rows):
        detail = (
            f", both on changed targets {row['followed']}/{row['swaps']}"
            if row["swaps"]
            else ""
        )
        print(
            f"Returns {depth}  top-1 {row['top1']}/{2 * n}, both {row['both']}/{n}{detail}"
        )
    print(
        f"All five depths correct on {paths.sum()}/{2 * n} routes, both routes {paths.all(1).sum()}/{n}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("roles", "events", "spatial", "both"), default="both")
    args = parser.parse_args()
    if args.model in ("roles", "both"):
        import role_stories

        print("Roles")
        compare(role_stories)
    if args.model in ("events", "both"):
        import event_stories

        print("Events")
        compare(event_stories)
    if args.model == "spatial":
        import spatial_stories

        print("Spatial")
        compare(spatial_stories)
