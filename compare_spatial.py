# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Controlled story edits for location tracking.

Use these tests after model selection. Every near pair is repeated with a
longer delay, so the two distances are measurements of the same situations.
Swaps change either the destinations themselves or an earlier binding while
keeping both destinations fixed. Controls change an irrelevant detail.
"""

import argparse
from collections import Counter
from typing import NamedTuple

import numpy as np

import checkpoint
from compare_reasoning import score
from stories import tokenize
from story import UNKNOWN
from story.depth import CONTEXT
from story.memory import HISTORY, MAX_CHARS


class Trial(NamedTuple):
    answer: str
    alternative: str
    story: str
    question: str
    swap: tuple[str, str] | None = None


# The first answer applies to the original story. Reversing the two words
# in the slots gives the alternative answer, except in the control group.
# Mix cases where the correct destination occurs first and last.
# fmt: off
GROUPS = {
    "person": (
        Trial("garden", "park", "Emma was in the {1}. She walked to the {0}.",
              "Emma was now in the"),
        Trial("store", "school", "Tom went to the {0}. Tom did not go to the {1}.",
              "Tom was in the"),
        Trial("forest", "field", "Mia ran from the {1} to the {0}. Ben stayed behind.",
              "Mia was now in the"),
        Trial("yard", "kitchen", "Dad walked into the {0}. He wanted to go to the {1}.",
              "Dad was still in the"),
        Trial("barn", "house", "Sue left the park. {0} went to the barn. {1} went to the house.",
              "Sue was now in the", ("Sue", "Bob")),
        Trial("cave", "castle", "Jack was outside. {1} ran into the castle. {0} ran into the cave.",
              "Now Jack was in the", ("Jack", "Amy")),
        Trial("kitchen", "garden", "{0} walked to the kitchen. {1} ran to the garden. Anna sat down.",
              "Anna was in the", ("Anna", "Lisa")),
        Trial("park", "woods", "{1} went to the woods. {0} went to the park. Sam smiled.",
              "Sam was now in the", ("Sam", "Tim")),
    ),
    "carry": (
        Trial("forest", "garden", "Lucy was in the {1}. She picked up the bell. She walked into the {0}.",
              "The bell was now in the"),
        Trial("house", "barn", "Tim held the kite. Tim went to the {0}. Dad went to the {1}.",
              "The kite was in the"),
        Trial("park", "yard", "Jill had a doll. Jill took the doll from the {1} to the {0}.",
              "Now the doll was in the"),
        Trial("kitchen", "store", "Sue grabbed the spoon and ran to the {0}. Mom stayed at the {1}.",
              "The spoon was now in the"),
        Trial("cave", "tent", "Max held the {0}. Leo held the {1}. Max went into the cave. Leo went into the tent.",
              "The map was now in the", ("map", "book")),
        Trial("field", "yard", "Sam held the {1}. Ben held the {0}. Sam ran to the yard. Ben ran to the field.",
              "The ball was in the", ("ball", "kite")),
        Trial("barn", "house", "{0} picked up a key. {1} got a bell. Amy went to the barn. Jill went to the house.",
              "The key was in the", ("Amy", "Jill")),
        Trial("park", "garden", "{0} held the drum. {1} held the bell. Joe went to the garden. Bob went to the park.",
              "The drum was in the", ("Bob", "Joe")),
    ),
    "handoff": (
        Trial("school", "store", "Jill had a book. She gave it to Jane. Jill went to the {1}. Jane went to the {0}.",
              "The book was in the"),
        Trial("garden", "park", "Tim gave Ben the ball. Ben ran to the {0}. Tim went to the {1}.",
              "The ball was now in the"),
        Trial("yard", "house", "Lily had a doll. She showed it to Sam. Sam went to the {1}. Lily went to the {0}.",
              "The doll was in the"),
        Trial("forest", "field", "Joe held a kite. He did not give it to Amy. Joe went to the {0}. Amy went to the {1}.",
              "The kite was in the"),
        Trial("barn", "kitchen", "Mom gave {0} a coin. Mom gave {1} a ring. Max went to the barn. Ann went to the kitchen.",
              "The coin was in the", ("Max", "Ann")),
        Trial("tent", "cave", "Sam gave a {0} to Lily. Sam gave a {1} to Joe. Joe went into the cave. Lily went into the tent.",
              "The map was in the", ("map", "key")),
        Trial("park", "garden", "Dad gave Sue a {0}. Dad gave Tom a {1}. Sue ran to the park. Tom ran to the garden.",
              "The toy was in the", ("toy", "scarf")),
        Trial("store", "house", "Amy gave {0} a shell and gave {1} a bell. Bob went to the house. Leo went to the store.",
              "The shell was in the", ("Leo", "Bob")),
    ),
    "deposit": (
        Trial("kitchen", "garden", "Mia was in the {0}. She put the key down. She ran to the {1}.",
              "The key was still in the"),
        Trial("barn", "yard", "Tim left the {1}. He went to the {0} and dropped his hat.",
              "The hat was now in the"),
        Trial("park", "field", "Joe had a ball. He left it in the {0}. He went to the {1}.",
              "The ball was now in the"),
        Trial("house", "tent", "Ann was in the {1}. She took the book to the {0}. She left it there.",
              "The book was in the"),
        Trial("kitchen", "garden", "Ben dropped the {0} in the kitchen. Ben dropped the {1} in the garden.",
              "The cup was in the", ("cup", "spoon")),
        Trial("barn", "store", "Sam left a {1} in the store. Sam left a {0} in the barn. He went home.",
              "The coat was in the", ("coat", "shirt")),
        Trial("forest", "yard", "Lisa was in the forest. Joe was in the yard. {0} dropped a toy. {1} dropped a bell.",
              "The toy was in the", ("Lisa", "Joe")),
        Trial("school", "park", "Sue was in the park. Jane was in the school. {1} dropped a book. {0} dropped a key.",
              "The key was in the", ("Jane", "Sue")),
    ),
    "nested": (
        Trial("barn", "house", "A coin was in a cup. The cup was in a bag. Mia moved the bag from the {1} to the {0}.",
              "The building with the coin was the"),
        Trial("store", "school", "The doll was in the box. Lucy took the box to the {0}. Tim went to the {1}.",
              "The building with the doll was the"),
        Trial("castle", "tower", "The ring was inside the jar. The jar was in the {1}. Ben moved the jar to the {0}.",
              "The building with the ring was the"),
        Trial("house", "barn", "The jar held a shell. The bag held the jar. Tom took the bag to the {0}. Sue left the {1}.",
              "The building with the shell was the"),
        Trial("barn", "house", "The key was in the bag. Amy took the {0} to the barn. Tim took the {1} to the house.",
              "The building with the key was the", ("bag", "box")),
        Trial("store", "school", "Max put a coin in the bag. Ben took the {1} to school. Max took the {0} to the store.",
              "The building with the coin was the", ("bag", "box")),
        Trial("house", "barn", "A bell was inside a cup. Dad moved the {0} to the house. Mom took the {1} to the barn.",
              "The building with the bell was the", ("cup", "jar")),
        Trial("school", "store", "A hat was in a box. Lisa took the {1} to the store. Tim took the {0} to school.",
              "The building with the hat was the", ("box", "bag")),
    ),
    "inside": (
        Trial("jar", "box", "The coin was in the {1}. Ben took it out and put it in the {0}.",
              "The coin was now inside the"),
        Trial("bag", "basket", "Emma put the doll in the {0}. She did not move it to the {1}.",
              "The doll was still in the"),
        Trial("cup", "bowl", "Sue moved the ring from the {1} to the {0}. She picked up the spoon.",
              "The ring was now in the"),
        Trial("box", "bucket", "The key was inside the {0}. Jill wanted to put it in the {1}.",
              "The key was still inside the"),
        Trial("bag", "box", "Ben put a {0} inside the bag. He put a {1} in the box. Ben smiled.",
              "The book was inside the", ("book", "toy")),
        Trial("basket", "bucket", "Lucy put the {1} in the bucket. The {0} went into the basket. Lucy was happy.",
              "The ball was in the", ("ball", "doll")),
        Trial("cup", "pot", "The {0} was in the cup. The {1} was in the pot. Tim sat down.",
              "The shell was still in the", ("shell", "coin")),
        Trial("bowl", "box", "The {1} was inside the box. The {0} was inside the bowl. Mom looked at both.",
              "The spoon was inside the", ("spoon", "ring")),
    ),
    "control": (
        Trial("yard", "park", "Ann took the {0} ball to the yard. Bob took a {1} kite to the park.",
              "The ball was in the", ("red", "blue")),
        Trial("box", "bag", "{0} put a doll in the bag. {1} put a key in the box.",
              "The key was inside the", ("Sue", "Tom")),
        Trial("house", "barn", "Mom was in the house. {0} and {1} went to the barn.",
              "Mom was still in the", ("Max", "Jane")),
        Trial("store", "school", "Tom went to the school. Mia gave the {0} to Ben. Ben took the {1} to the store.",
              "Ben was in the", ("ball", "bell")),
        Trial("jar", "bowl", "Amy put a key in the jar. She put a {0} and a {1} in the bowl.",
              "The key was in the", ("shell", "coin")),
        Trial("forest", "field", "{0} went to the field. {1} gave the map to Sam. Sam ran to the forest.",
              "The map was in the", ("Jill", "John")),
        Trial("cup", "pot", "The ring was in the {0} pot. Ben put it in the {1} cup.",
              "The ring was now in the", ("blue", "red")),
        Trial("garden", "tent", "Max went to the garden. He left the key there. {0} and {1} went to the tent.",
              "The key was in the", ("Lily", "Jane")),
    ),
}
# fmt: on

GAPS = (
    (
        "The sun was shining. A little bird sang a long song. The song was so pretty "
        "that all the children were quiet for a long time. They wanted to hear every sound."
    ),
    (
        "It was a cold day. The wind made a loud noise in the trees. It was getting "
        "dark and the moon was high in the sky. The stars were shining too."
    ),
    (
        "It was time for a story. Once upon a time there was a little dog who loved "
        "to sing. The dog had a friend who liked to sing too. They sang together."
    ),
)


def cases(words):
    """Yield (group_distance, prompts, targets), as in compare_events.

    Controls supply the unchanged answer and a foil in place of two answers.
    """
    ids = {word: i for i, word in enumerate(words)}
    seen = set()
    for distance in ("near", "far"):
        for group, trials in GROUPS.items():
            positions = []
            for index, trial in enumerate(trials):
                answers = (trial.answer, trial.alternative)
                targets = [ids[w] for w in answers]
                swap = trial.swap or answers
                delay = "" if distance == "near" else GAPS[index % len(GAPS)] + " "
                pair = [
                    f"{trial.story.format(*order)} {delay}{trial.question}"
                    for order in (swap, swap[::-1])
                ]
                left, right = [
                    tokenize(words, text, context=MAX_CHARS, max_chars=MAX_CHARS)
                    for text in pair
                ]
                changes = [a for a, b in zip(left, right, strict=True) if a != b]
                if (
                    len(set(targets)) != 2
                    or len(changes) != 2
                    or set(changes) != {ids[w.lower()] for w in swap}
                    or Counter(left) != Counter(right)
                    or any(left.count(i) != 1 for i in targets)
                    or UNKNOWN in left
                    or seen.intersection(pair)
                    or len(left) > HISTORY
                ):
                    raise ValueError(f"Invalid swap, vocabulary or length in {pair}")
                seen.update(pair)
                positions.append(left.index(targets[0]) < left.index(targets[1]))
                if distance == "near" and len(left) > CONTEXT:
                    raise ValueError(f"Near prompt has {len(left)} tokens in {pair}")
                if distance == "far" and (
                    left[-CONTEXT:] != right[-CONTEXT:]
                    or set(targets).intersection(left[-CONTEXT:])
                ):
                    raise ValueError(f"Local cue or answer in {pair}")
                yield f"{group}_{distance}", pair, targets
            # Even when only an interior binding changes, guessing the first
            # or last destination should be equally reliable in each group.
            if group != "control" and 2 * sum(positions) != len(positions):
                raise ValueError(f"Unbalanced answer positions in {group}")


def evaluate(words, predict):
    results = {}
    for family, pair, target in cases(words):
        probs = np.asarray([predict(prompt) for prompt in pair])
        if (
            probs.shape != (2, len(words))
            or not np.isfinite(probs).all()
            or (probs < 0).any()
            or not np.allclose(probs.sum(axis=1), 1)
        ):
            raise ValueError("Expected a normalized next-token distribution")
        counts = score(probs, target, control=family.startswith("control_"))
        results.setdefault(family, Counter()).update(counts)
    return results


def report(label, counts):
    n = counts["pairs"]
    print(
        f"{label:15} top-1 {counts['top1']}/{2 * n}, both {counts['both_top1']}/{n}. "
        f"Preferred over foil in both {counts['both_forced']}/{n}, "
        f"top-1 changed {counts['changed']}/{n}"
    )


def compare(model):
    data = model.load()
    p, words = checkpoint.decode(data["weights"]), data["words"]
    results = evaluate(words, lambda text: model.predict(p, words, text, limit=1)[0][1])
    total = Counter()
    controls = Counter()
    for distance in ("near", "far"):
        subtotal = Counter()
        for group in GROUPS:
            label = f"{group}_{distance}"
            counts = results[label]
            report(label, counts)
            if group == "control":
                controls.update(counts)
            else:
                subtotal.update(counts)
        report(f"swaps_{distance}", subtotal)
        total.update(subtotal)
    report("all swaps", total)
    report("all controls", controls)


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
