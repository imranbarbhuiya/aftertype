# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Paired tests of implicit returns and pronoun-only givers.

Leave these prefixes out of training and model selection. Only the first two
objects trade places. Every name, the last acquisition and all later words
stay fixed. The holder after a return is the earlier owner of the named item.
The same person next gives it away and is identified only by a pronoun.
A control withholds the return. A longer variant returns the same object twice.
Each distance and condition reuses the same twelve initial situations.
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


class Case(NamedTuple):
    first: str
    second: str
    item: str
    other: str
    opener: str
    taker: str
    action: str
    pronoun: str
    recipient: str


# The taker has a different pronoun from the first two holders. In the sender
# continuation, "He" or "She" can refer to the recipient of the return.
# fmt: off
CASES = (
    Case("Amy", "Lucy", "key", "bell", "Amy had a {0}. Lucy had a {1}.",
         "Leo", "picked up", "She", "Ben"),
    Case("Joe", "Max", "scarf", "hat", "Joe wore a {0}. Max wore a {1}.",
         "Ann", "took", "He", "Jen"),
    Case("Tim", "Fred", "drum", "stick", "Tim held a {0}. Fred held a {1}.",
         "Sue", "took", "He", "Lily"),
    Case("Jane", "Jill", "boat", "kite", "Jane made a {0}. Jill made a {1}.",
         "Bob", "picked up", "She", "Tom"),
    Case("Mia", "Emma", "coin", "shell", "Mia found a {0}. Emma found a {1}.",
         "Sam", "took", "She", "Jack"),
    Case("Tommy", "Billy", "car", "truck", "Tommy got a {0}. Billy got a {1}.",
         "Lisa", "took", "He", "Bella"),
    Case("Jack", "Sam", "bag", "box", "Jack had a {0} and Sam had a {1}.",
         "Sarah", "took", "He", "Sara"),
    Case("Sara", "Lila", "ring", "cup", "Sara bought a {0}. Lila bought a {1}.",
         "John", "picked up", "She", "Max"),
    Case("Anna", "Sarah", "doll", "puzzle", "Dad gave Anna a {0}. Dad gave Sarah a {1}.",
         "Jerry", "took", "She", "Timmy"),
    Case("Ben", "John", "ball", "bike", "Mom gave Ben a {0}. Mom gave John a {1}.",
         "Amy", "took", "He", "Lucy"),
    Case("Lily", "Sue", "map", "book", "Lily had the {0}. Sue had the {1}.",
         "Tim", "picked up", "She", "Joe"),
    Case("Bob", "Leo", "coat", "shirt", "Bob had a {0}. Leo had a {1}.",
         "Mia", "took", "He", "Emma"),
)
# fmt: on
GAPS = (
    (
        "It was a sunny day. A little bird was singing in a tree. The children stopped "
        "to listen to the song. They all smiled and sat down together in the grass."
    ),
    (
        "Just then the sun came out. The sky was blue again. Everyone ran outside "
        "to look at the rainbow. They were happy to see all the pretty colors in the sky."
    ),
    (
        "The children were happy. It was a warm day and the little dog was running "
        "around in the garden. Everyone laughed and watched the dog play for a long time."
    ),
)


def contrasts():
    for i, c in enumerate(CASES):
        # Alternate the order of the correct and competing name in the first
        # member. In each pair both names must win once, except in controls.
        objects = (c.item, c.other) if i % 2 == 0 else (c.other, c.item)
        answers = (c.first, c.second) if i % 2 == 0 else (c.second, c.first)
        starts = [c.opener.format(*order) for order in (objects, objects[::-1])]
        pickup = f"{c.taker} {c.action} the {c.item}."
        back = f"{pickup} {c.taker} gave it back."
        give = f"{back} {c.pronoun} gave it to {c.recipient}."
        query = f"The {c.item} was now with"
        keep = ("kept it", "did not give it back", "still held it")[i % 3]
        # The two longer handoff openings need a shorter query to fit 32 tokens.
        pronoun_or_item = (
            "it" if c.opener.startswith(("Dad ", "Mom ")) else f"the {c.item}"
        )
        conditions = (
            ("return", back, query),
            ("sender", give, f"{c.recipient} got {pronoun_or_item} from"),
            ("keep", f"{pickup} {c.taker} {keep}.", query),
            ("twice", f"{give} {c.recipient} gave it back.", query),
        )
        for distance in ("near", "far"):
            gap = "" if distance == "near" else GAPS[i % len(GAPS)] + " "
            for label, facts, question in conditions:
                if distance == "near" and label == "twice":
                    continue
                pair = [f"{start} {facts} {gap}{question}" for start in starts]
                targets = (c.taker, c.taker) if label == "keep" else answers
                foils = answers if label == "keep" else answers[::-1]
                yield i, distance, label, pair, targets, foils


def cases(words):
    ids = {w: i for i, w in enumerate(words)}
    seen = set()
    for i, distance, label, pair, targets, foils in contrasts():
        ids_pair = [
            tokenize(words, p, context=MAX_CHARS, max_chars=MAX_CHARS) for p in pair
        ]
        left, right = ids_pair
        changed = [
            j for j, (a, b) in enumerate(zip(left, right, strict=True)) if a != b
        ]
        c = CASES[i]
        if (
            len(changed) != 2
            or {left[j] for j in changed} != {ids[c.item], ids[c.other]}
            or Counter(left) != Counter(right)
            or changed[-1] >= left.index(ids[c.taker.lower()])
            or UNKNOWN in left + right
            or len(left) > HISTORY
            or seen.intersection(pair)
        ):
            raise ValueError(f"Invalid object swap in {label} pair {pair}")
        seen.update(pair)
        target = [ids[w.lower()] for w in targets]
        foil = [ids[w.lower()] for w in foils]
        for seq, answer, other in zip(ids_pair, target, foil, strict=True):
            if answer == other or answer not in seq or other not in seq:
                raise ValueError(f"Invalid answer or foil {pair}")
            if distance == "near" and len(seq) > CONTEXT:
                raise ValueError(f"Too long for a near example {len(seq)} {pair}")
            if distance == "far" and (
                left[-CONTEXT:] != right[-CONTEXT:]
                or answer in seq[-CONTEXT:]
                or other in seq[-CONTEXT:]
            ):
                raise ValueError(f"Leaked answer or cue {pair}")
        yield i, distance, label, pair, target, foil


def evaluate(words, predict):
    results = {}
    complete = {}
    for i, distance, label, pair, target, foil in cases(words):
        probs = np.asarray([predict(p) for p in pair])
        if (
            probs.shape != (2, len(words))
            or not np.isfinite(probs).all()
            or (probs < 0).any()
            or not np.allclose(probs.sum(1), 1)
        ):
            raise ValueError("Expected normalized next-token probabilities")
        best = probs.argmax(1)
        hits = best == target
        stronger = probs[[0, 1], target] > probs[[0, 1], foil]
        results.setdefault((distance, label), Counter()).update(
            pairs=1,
            top1=int(hits.sum()),
            both=int(hits.all()),
            prefer=int(stronger.all()),
            changed=int(best[0] != best[1]),
        )
        complete.setdefault((distance, i), []).append(bool(hits.all()))
    return results, complete


def report(results, complete):
    for distance in ("near", "far"):
        for (span, label), row in results.items():
            if span != distance:
                continue
            n = row["pairs"]
            print(
                f"{label + '_' + span:12} top-1 {row['top1']}/{n * 2}, both {row['both']}/{n}. "
                f"Preferred over foil in both {row['prefer']}/{n}, top-1 changed {row['changed']}/{n}"
            )
        groups = [v for (span, _), v in complete.items() if span == distance]
        print(
            f"{distance:12} all {len(groups[0]) * 2} answers correct "
            f"for {sum(map(all, groups))}/{len(groups)} stories"
        )


def compare(model):
    data = model.load()
    params = checkpoint.decode(data["weights"])
    words = data["words"]
    report(*evaluate(words, lambda t: model.predict(params, words, t, limit=1)[0][1]))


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
