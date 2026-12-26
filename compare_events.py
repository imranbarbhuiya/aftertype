# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Independent held-out stories for tracking a sequence of handoffs.

Keep these examples out of training and model selection. Each story has two
queries with different answers. Swap the two names and ask both queries again.
The far version inserts a gap into the same story, so report distances separately.
"""

import argparse
from collections import Counter

import numpy as np

import checkpoint
from compare_reasoning import score
from stories import tokenize
from story import UNKNOWN
from story.depth import CONTEXT
from story.memory import HISTORY, MAX_CHARS

# {0} is the current holder. {1} played an earlier role in the same chain.
# Both names appear equally often, and neither is in either query.
# fmt: off
STORIES = (
    ("Amy", "Lila", "Sue had a bell. Sue gave it to {1}. {1} gave it to {0}. {0} smiled.",
     "The bell was now with", "The girl who got the bell from Sue was"),
    ("Joe", "Jack", "Bob threw the ball. {1} caught it and threw it to {0} who caught it too.",
     "The boy who had the ball last was", "The boy who caught the ball first was"),
    ("Emma", "Jen", "Lisa had a toy. {1} took it from Lisa. {0} took it from {1}. {0} ran.",
     "The toy was now in the hands of", "The girl who took the toy from Lisa was"),
    ("Tim", "John", "Sam gave {1} a map. {1} gave {0} the map. {0} showed it to Sam.",
     "The one who had the map now was", "Sam gave the map to"),
    ("Jane", "Mimi", "Max had a book. {1} got the book from Max. She gave it to {0}. Max cheered.",
     "The book was now with", "The one who got the book from Max was"),
    ("Ann", "Luna", "A bird dropped a key. {1} picked it up. Then {0} took the key from her.",
     "The girl with the key now was", "The one who picked up the key was"),
    ("Leo", "Sam", "Mom gave the hat to {1}. He gave it to {0}. {0} waved to {1}.",
     "The hat was now with", "Mom first gave the hat to"),
    ("Lily", "Jill", "{0} saw Dad give {1} a coat. {1} gave the coat to {0}. Dad went home.",
     "The girl who had the coat last was", "The girl who got the coat from Dad was"),

    # Longer chains, including objects that return to a previous holder.
    ("Bob", "Ollie", "Tim threw a stick. {1} caught it and gave it to Joe. Joe gave it to {0}.",
     "The stick was now with", "Joe got the stick from"),
    ("Lila", "Sarah", "Sue gave a drum to {1}. {1} gave it to Ann. Ann gave it to {0}. {0} clapped.",
     "Now the drum was with", "The girl who gave Ann the drum was"),
    ("Fred", "Tommy", "Joe gave {1} a box. {1} gave it back to Joe. Joe gave {0} the box. {0} laughed.",
     "The box was now with", "Joe got the box back from"),
    ("Mia", "Sara", "Mom gave {1} a ring. {1} gave {0} the ring. {0} gave it to Jane. Jane gave it back.",
     "The ring was now with", "Mom gave the ring to"),
    ("Ben", "Billy", "{0} gave the plane to {1}. {1} gave it to Leo. Leo gave it back to {0}.",
     "The boy with the plane now was", "Leo got the plane from"),
    ("Jen", "Sue", "Bob gave {1} a gift. She gave it to Dad. Dad gave it to Tom. Tom gave it to {0}.",
     "The gift was now with", "Dad got the gift from"),
    ("Tom", "Timmy", "Mom gave {1} a truck. He gave it to Sara. She gave it to {0}. Sara thanked {1}. {0} smiled.",
     "Now the truck was with", "Sara got the truck from"),
    ("Bella", "Lisa", "{0} gave the doll to Amy. Amy gave it to {1}. {1} gave it to Jill. Jill gave it to {0}.",
     "The doll was now with", "Jill got the doll from"),

    # A mention, a request, a plan or a different object can follow the last transfer.
    ("Lucy", "Anna", "Dad gave a red kite to {1}. She gave it to {0}. {0} showed it to {1}.",
     "The girl who still had the kite was", "Dad gave the kite to"),
    ("Jerry", "Tim", "Mom gave {1} a bag. {1} gave {0} the bag. {0} did not give it to Bob.",
     "The bag was still with", "The boy who got the bag from Mom was"),
    ("Sarah", "Lucy", "Mom gave a scarf to {1}. {1} gave it to {0}. {0} wanted to give it to Sara.",
     "The scarf was still with", "The girl who got the scarf from Mom was"),
    ("Max", "Fred", "Jane gave {1} a robot. {1} gave it to {0}. Joe asked {0} for it but did not get it.",
     "The robot was now with", "Jane gave the robot to"),
    ("Jill", "Sally", "Ben gave {1} an apple. {1} gave it to {0}. {0} gave a cookie to Ben.",
     "The apple was now with", "Ben gave the apple to"),
    ("Billy", "Leo", "{1} got a coin from Mom. {0} got a stone. {1} gave the coin to {0}. Mom took the stone.",
     "The coin was now with", "Mom gave the coin to"),
    ("Luna", "Emma", "Tom gave {1} a picture. She gave it to {0}. {0} gave a flower to {1}.",
     "The one with the picture now was", "The girl who got the picture from Tom was"),
    ("Sam", "John", "Ann gave {1} a ball. He gave it to {0}. {0} gave a bike to {1}. Ann took the bike.",
     "The ball was still with", "Ann gave the ball to"),
)

# Change one irrelevant detail. The first answer should win both times.
CONTROLS = (
    ("blue", "green", "Fred gave Jill a {} dress. Jill gave it to Sue. The dress was now with", "Sue", "Jill"),
    ("park", "yard", "In the {} Amy gave Sam a cup. Sam gave the cup to Ben. Amy gave the cup to", "Sam", "Ben"),
    ("Tom", "Leo", "{} watched as Mia gave Tim a spoon. Tim gave it to Ann. The spoon was now with", "Ann", "Tim"),
    ("sang", "danced", "Sam gave Jane a shell. Jane gave it to Bob. They {} together. Bob got the shell from", "Jane", "Sam"),
    ("ball", "kite", "Joe gave Ben a {}. Ben gave it to Bob. Joe was tired and went to", "bed", "Bob"),
    ("Dad", "Mom", "{} gave Mia a cookie. Mia gave it to Sam. The sun was high in the", "sky", "Sam"),
    ("Amy", "Jill", "{} gave Max a drum. Max gave it to Tom. They played hide and", "seek", "Tom"),
    ("big", "little", "Lily gave Sue a {} bear. Sue gave it to Tim. They all said thank", "you", "Tim"),
)
# fmt: on

GAPS = (
    (
        "There was a little noise outside. It was a bird singing in a tree. "
        "All the children went to the window to see the bird. They were very quiet "
        "and listened to the song until the bird flew away."
    ),
    (
        "Then it began to rain. Everyone ran inside to stay dry. They could see "
        "the rain on the grass and the trees. Soon the sun came out again and "
        "there was a big rainbow in the sky."
    ),
    (
        "The day was warm and the sky was blue. Two little dogs ran around the yard. "
        "One dog was black and the other was white. They wanted to play together "
        "so they ran after each other for a long time."
    ),
)


def contrasts():
    for distance in ("near", "far"):
        for i, (a, b, facts, final, earlier) in enumerate(STORIES):
            gap = "" if distance == "near" else GAPS[i % len(GAPS)] + " "
            openings = (facts.format(a, b), facts.format(b, a))
            for kind, query, answers in (
                ("final", final, (a, b)),
                ("earlier", earlier, (b, a)),
            ):
                pair = [f"{opening} {gap}{query}" for opening in openings]
                yield f"{kind}_{distance}", pair, answers
    for a, b, prompt, answer, foil in CONTROLS:
        yield "control", [prompt.format(a), prompt.format(b)], (answer, foil)


def cases(words):
    vocab = {word: i for i, word in enumerate(words)}
    seen = set()
    for family, pair, answers in contrasts():
        targets = [vocab[w.lower()] for w in answers]
        # Tokenize the entire input before checking the window length.
        left, right = [
            tokenize(words, text, context=MAX_CHARS, max_chars=MAX_CHARS)
            for text in pair
        ]
        if (
            targets[0] == targets[1]
            or UNKNOWN in left + right
            or max(len(left), len(right)) > HISTORY
            or left == right
            or left[-2:] != right[-2:]
            or seen.intersection(pair)
        ):
            raise ValueError(f"Invalid {family} pair {pair}")
        seen.update(pair)
        if family != "control":
            swap = dict(zip(targets, targets[::-1], strict=True))
            if (
                not set(targets).issubset(left)
                or Counter(left) != Counter(right)
                or [swap.get(i, i) for i in left] != right
            ):
                raise ValueError(f"Unbalanced swap {pair}")
            if family.endswith("_near"):
                if len(left) > CONTEXT:
                    raise ValueError(f"Near story exceeds the local window {pair}")
            elif left[-CONTEXT:] != right[-CONTEXT:] or set(targets).intersection(
                left[-CONTEXT:]
            ):
                raise ValueError(f"Distant cue visible locally {pair}")
        yield family, pair, targets


def evaluate(words, predict):
    """Measure both queries on both versions of each story, before sampling."""
    results = {}
    for family, pair, targets in cases(words):
        probs = np.asarray([predict(prompt) for prompt in pair])
        if (
            probs.shape != (2, len(words))
            or not np.isfinite(probs).all()
            or (probs < 0).any()
            or not np.allclose(probs.sum(axis=1), 1)
        ):
            raise ValueError("Expected a normalized distribution for each prompt")
        counts = score(probs, targets, control=family == "control")
        results.setdefault(family, Counter()).update(counts)
        if family.startswith("final_"):
            final = counts["both_top1"]
        elif family.startswith("earlier_"):
            results[family]["all_four"] += final * counts["both_top1"]
    return results


def report(results):
    for family, row in results.items():
        n = row["pairs"]
        extra = ""
        if family == "control":
            extra = f", top-1 changed {row['changed']}/{n}"
        elif family.startswith("earlier_"):
            extra = f", all four across both questions {row['all_four']}/{n}"
        print(
            f"{family:12} top-1 {row['top1']}/{2 * n}, both {row['both_top1']}/{n}. "
            f"Preferred over foil {row['forced']}/{2 * n}, both {row['both_forced']}/{n}{extra}"
        )


def compare(model):
    data = model.load()
    params = checkpoint.decode(data["weights"])
    words = data["words"]
    report(
        evaluate(
            words, lambda prompt: model.predict(params, words, prompt, limit=1)[0][1]
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["roles", "events", "spatial", "both"], default="both")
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
