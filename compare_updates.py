# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Paired tests of ownership changes using raw first-step probabilities.

A completed gift gives the recipient possession until the next gift. Showing,
seeing, talking about or wanting an object does not change who has it. Each
object is unique within a story. The intended noun or name need not be the
only grammatical continuation. These are hand-written diagnostics, not an
estimate of general story accuracy.
"""

import argparse
from collections import Counter

import numpy as np

import checkpoint
from stories import tokenize
from story import UNKNOWN
from story.depth import CONTEXT
from story.memory import HISTORY, MAX_CHARS

# Each row supplies two answers, a history and a final clause. Exchange the
# two answer words except in verb tests, where only gave/showed switch.
# Controls exchange incidental mentions but keep the fifth field as the answer.
# fmt: off
OWNER = {
    "direct": (
        ("Ben", "Fred", "{1} gave the toy boat to {0}.", "The new owner of the toy boat was"),
        ("Sara", "Amy", "{0} got a blue dress from {1}.", "The girl who got the blue dress was"),
        ("Joe", "Max", "{1} had a drum. He gave it to {0}.", "Now the boy with the drum was"),
        ("Emma", "Lucy", "The ring was a gift from {1} to {0}.", "The ring was now with"),
    ),
    "chain": (
        ("Tom", "Sam", "Mom gave a book to {1}. {1} gave the book to {0}. {0} smiled.",
         "The boy who had the book in the end was"),
        ("Lily", "Mia", "{0} gave the kite to {1}. Later {1} gave the kite back to {0}.",
         "The kite was back with"),
        ("John", "Jack", "Dad gave {1} a ball. {1} gave it to {0} and {0} said thank you.",
         "The name of the boy who now had the ball was"),
        ("Jane", "Ann", "Jen got a scarf from {1}. {1} waved as Jen gave it to {0}. {0} was happy.",
         "At the end the scarf was with"),
    ),
    "two": (
        ("Sue", "Anna", "Dad gave the doll to {1} and the puzzle to {0}.",
         "The girl with the puzzle was"),
        ("Bob", "Tim", "Grandma gave {0} a yellow truck. She gave {1} a red train.",
         "The new owner of the yellow truck was"),
        ("Lisa", "Bella", "{1} gave {0} a key. Then {0} gave {1} a bell.",
         "The girl who got the key was"),
        ("Ben", "Sam", "A toy plane went to {0}. A toy car went to {1}. {1} liked the plane too. {0} smiled.",
         "The boy who got the toy plane was"),
    ),
    "verb": (
        ("Lily", "Amy", "Amy had a coin and a shell. Amy {0} Lily the coin. Amy {1} Lily the shell.",
         "The owner of the coin was now"),
        ("Tim", "Tom", "Tim had a hat and a coat. Tim {0} the hat to Tom and {1} the coat to Tom.",
         "The boy who still had the coat was"),
        ("Sally", "Jane", "Dad gave Jane a book and a picture. Jane {1} Sally the book. Jane {0} Sally the picture.",
         "In the end the picture was with"),
        ("Joe", "Jack", "Joe had a lamp and a mirror. He {1} Jack the lamp and {0} Jack the mirror.",
         "The one who had the lamp at the end was"),
    ),
    "control": (
        ("Sara", "Amy", "Mom gave Lucy a bag. {0} saw the bag and {1} liked it.",
         "The girl who got the bag from Mom was", "Lucy"),
        ("Ben", "Tim", "Dad gave Sam a bike. Sam showed the bike to {1}. {0} wanted it too.",
         "The owner of the bike was", "Sam"),
        ("Lily", "Sue", "Anna got the doll from Jane. {0} asked about the doll. Anna told {1} about it too.",
         "The name of the girl who got the doll was", "Anna"),
        ("Joe", "Max", "Tom gave Fred the map. {1} looked at the map with {0}.",
         "The map was now with", "Fred"),
    ),
}

OBJECT = {
    "direct": (
        ("boat", "train", "Tim had a toy {1}. Dad gave him a toy {0}.",
         "The toy that Tim got from Dad was a"),
        ("drum", "bell", "Mom had a {0} and a {1}. She gave the {0} to Lily and kept the {1}.",
         "Lily went home with her new"),
        ("bear", "rabbit", "Sue saw a toy {1} and a toy {0}. She got the {0} as a gift. The {1} stayed in the shop.",
         "The gift Sue got was a toy"),
        ("ring", "key", "A man had a {1} and a {0}. He kept the {1} but gave Lucy the {0}.",
         "Lucy held her new"),
    ),
    "chain": (
        ("truck", "car", "Tom had a toy {1}. Mom gave Tom a toy {0} and Tom gave the {0} to Sam. Tom kept the {1}.",
         "Sam got a toy"),
        ("book", "map", "Dad gave a {0} to Mia and a {1} to Jane. Mia gave the {0} to Anna. Jane kept the {1}.",
         "Anna was happy with her new"),
        ("doll", "kite", "Lucy gave Amy a {0}. Sue gave Amy a {1}. Amy gave the {0} to Lisa and the {1} to Jen.",
         "The toy Lisa got from Amy was a"),
        ("hat", "scarf", "Max had a {0} and a {1}. He gave both to Ben. Ben gave the {0} back to Max and kept the {1}.",
         "The thing Max got back was his"),
    ),
    "two": (
        ("cake", "pie", "Grandma made a {1} and a {0}. She gave Sara the {0} and Ann the {1}.",
         "The treat Grandma gave Sara was a"),
        ("bike", "ball", "Dad gave Bob a {0}. Fred got a {1} from Dad.",
         "Bob wanted to play with his new"),
        ("cup", "bowl", "Amy had a {1}. Sally had a {0}. Amy gave her {1} to Sally and Sally gave her {0} to Amy.",
         "Amy took home the gift from Sally. It was a"),
        ("ship", "plane", "A toy {1} was for Tim, a toy {0} for Jack and a toy robot for John. Each boy got his gift.",
         "The toy Jack got was a toy"),
    ),
    "verb": (
        ("ball", "kite", "Sam had a ball and a kite. Sam {0} the ball to Ben. Sam {1} the kite to Ben.",
         "The gift Ben got from Sam was a"),
        ("stone", "shell", "Amy found a shell and a stone. She {1} Emma the shell and {0} Emma the stone.",
         "Emma took her gift home. It was a"),
        ("coat", "hat", "Mom had a coat and a hat. She {0} Lily the coat. She {1} Lily the hat.",
         "The thing Lily got to keep was the"),
        ("box", "basket", "Dad gave Lucy a box and a basket. Lucy {1} the basket to Mia and {0} the box to Mia.",
         "Mia looked inside her new"),
    ),
    "control": (
        ("train", "car", "Joe gave Max a toy truck. Max showed Joe a toy {0}. Joe had a toy {1}.",
         "The toy that Max got from Joe was a toy", "truck"),
        ("hat", "shirt", "Mom gave Anna a coat. Anna saw a {0} and a {1} in the store.",
         "The gift from Mom to Anna was a", "coat"),
        ("ring", "bell", "Tom gave Sam a key. Tom wanted a {1} but he only found a {0}.",
         "The thing that Sam got from Tom was a", "key"),
        ("robot", "bear", "Dad gave Sue a toy boat. Dad showed Sue a toy {0} and a toy {1}.",
         "The toy Sue got to keep was the toy", "boat"),
    ),
}

# fmt: on

BRIDGES = (
    (
        "It was a good day to be outside. All the children ran out to play in the sun. "
        "They had a race to the big tree and back. Everyone was tired but happy when they sat down."
    ),
    (
        "It started to rain. The children went inside to play a game. They took turns hiding and "
        "looking for each other. It was so much fun that they played until it was time for dinner."
    ),
    (
        "The wind blew and the leaves fell from the trees. The children ran around the "
        "garden trying to catch them. They laughed and jumped up and down. Then they sat in the grass."
    ),
    (
        "The next morning the sun was shining. All the children went to the pond to see the ducks. "
        "They stood by the water and watched the little ducks swim around and around. Then they walked home."
    ),
)

LATER = (
    "Some time later a friend came to see them with a little dog. The dog was very excited to see them. "
    "It jumped up and down and wagged its tail. The children stopped to play with it for a while."
)


def cases(words):
    ids = {word: i for i, word in enumerate(words)}
    seen = set()
    for goal, groups in (("owner", OWNER), ("object", OBJECT)):
        for i, (kind, caseset) in enumerate(groups.items()):
            for j, (a, b, opening, query, *fixed) in enumerate(caseset):
                bridge = BRIDGES[(i + j) % len(BRIDGES)]
                if (i + j) % 2:
                    bridge += " " + LATER
                tail = f"{bridge} {query}"
                swap = ("gave", "showed") if kind == "verb" else (a, b)
                prompts = [f"{opening.format(*pair)} {tail}" for pair in (swap, swap[::-1])]
                targets = [ids[word.lower()] for word in fixed or (a, b)]
                left, right = [
                    tokenize(words, text, context=MAX_CHARS, max_chars=MAX_CHARS)
                    for text in prompts
                ]
                if (
                    len(left) > HISTORY
                    or UNKNOWN in left
                    or Counter(left) != Counter(right)
                    or left == right
                    or left[-CONTEXT:] != right[-CONTEXT:]
                    or len(tokenize(words, bridge, context=HISTORY, max_chars=MAX_CHARS)) < CONTEXT
                    or any(t not in left or t in left[-CONTEXT:] for t in targets)
                    or any(text in seen for text in prompts)
                ):
                    raise ValueError(f"Invalid group {goal} {kind} {j + 1}")
                seen.update(prompts)
                yield goal, kind, prompts, targets


def score(probs, targets):
    top = probs.argmax(axis=1)
    if len(targets) == 1:
        return Counter(
            pairs=1,
            changed=int(top[0] != top[1]),
            stable=int((top == targets[0]).all()),
            tv=np.abs(probs[0] - probs[1]).sum() / 2,
        )
    correct = probs[[0, 1], targets]
    other = probs[[0, 1], targets[::-1]]
    return Counter(
        pairs=1,
        preferred=int((correct > other).all()),
        top1=int((top == targets).sum()),
        both=int((top == targets).all()),
        assigned=correct.sum(),
        other=other.sum(),
    )


def run(kind):
    if kind == "spatial":
        import spatial_stories as model

        options = {}
    elif kind == "events":
        import event_stories as model

        options = {}
    elif kind == "roles":
        import role_stories as model

        options = {}
    elif kind == "experts":
        import expert_stories as model

        options = {}
    elif kind == "baseline":
        import association_stories as model

        options = {}
    else:
        import object_stories as model

        options = {"updates": kind == "on"}
    data = model.load()
    p, words = checkpoint.decode(data["weights"]), data["words"]
    rows = {
        label: Counter() for label in ("owner", "object", "direct", "chain", "two", "verb", "all")
    }
    controls = Counter()
    for goal, event, prompts, targets in cases(words):
        probs = np.stack(
            [model.predict(p, words, text, limit=1, **options)[0][1] for text in prompts]
        )
        if not np.isfinite(probs).all() or (probs < 0).any() or not np.allclose(probs.sum(1), 1):
            raise ValueError("Invalid next-token distribution")
        result = score(probs, targets)
        if event == "control":
            controls.update(result)
        else:
            for key in (goal, event, "all"):
                rows[key].update(result)

    print(kind)
    for label, counts in rows.items():
        n = counts["pairs"]
        print(
            f"  {label:7} preferred in both {counts['preferred']}/{n}, "
            f"top-1 {counts['top1']}/{2 * n}, top-1 in both {counts['both']}/{n}, "
            f"mean P(target) {counts['assigned'] / (2 * n):.2%}, P(other) {counts['other'] / (2 * n):.2%}"
        )
    n = controls["pairs"]
    print(
        f"  Controls: top-1 changed {controls['changed']}/{n}, "
        f"both correct {controls['stable']}/{n}, mean total variation {controls['tv'] / n:.4f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=("baseline", "off", "on", "experts", "roles", "events", "spatial", "all"), default="all"
    )
    args = parser.parse_args()
    for kind in ("baseline", "off", "on", "experts", "roles", "events", "spatial"):
        if args.model in ("all", kind):
            run(kind)
