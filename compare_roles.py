# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Held-out role swaps for whole-vocabulary, first-token prediction.

Keep these stories out of training and model selection. Each story supplies
two questions. Swap the two names or places in the facts and ask both again.
The near and far sets reuse the same stories, so report them separately.
A control changes an incidental detail and retains the intended answer.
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

# Each question points to the correspondingly numbered slot in the opening.
# fmt: off
ACTORS = (
    ("Jane", "Luna", "{0} danced. {1} clapped.",
     "The girl who danced was", "The girl who clapped was"),
    ("Billy", "Leo", "{1} jumped and {0} waved.",
     "The boy who waved was", "The boy who jumped was"),
    ("Lila", "Sarah", "{0} drew a star. {1} drew a flower.",
     "The girl who drew the star was", "The girl who drew the flower was"),
    ("Timmy", "Jerry", "First {1} kicked the ball. Then {0} caught it.",
     "The boy who caught the ball was", "The boy who kicked the ball was"),
    ("Jill", "Bella", "{1} made a pie. {0} made soup.",
     "The one who made soup was", "The one who made a pie was"),
    ("John", "Tommy", "{0} climbed the ladder and {1} dug a hole.",
     "The name of the boy who climbed the ladder was", "The name of the boy who dug the hole was"),
    ("Amy", "Ann", "{0} swam in the pool. {1} sat in the sun. Sue watched them.",
     "The girl who swam was", "The girl who sat in the sun was"),
    ("Jack", "Joe", "{1} pulled {0} out of the mud.",
     "The boy who was stuck in the mud was", "The boy who pulled his friend out was"),
    ("Emma", "Sara", "{1} scared {0}. Then {0} hugged {1}.",
     "The girl who gave the hug was", "The girl who scared her friend was"),
    ("Ben", "Fred", "{0} did not hide. {1} hid in the closet. {0} looked for {1}.",
     "The boy who looked for his friend was", "The boy who hid was"),
    ("Sally", "Lucy", "{0} wanted to eat the cake but left it for her friend. {1} ate the cake.",
     "The girl who left the cake was", "The girl who ate the cake was"),
    ("Sam", "Max", "{1} started the race first. {0} finished first.",
     "The boy who finished first was", "The boy who started first was"),
)

PLACES = (
    ("table", "shelf", "The lamp was on the {0}. The vase was on the {1}.",
     "The lamp was on the", "The vase was on the"),
    ("pond", "river", "The duck swam in the {1} and the fish swam in the {0}.",
     "The fish swam in the", "The duck swam in the"),
    ("barn", "tent", "A sheep stayed in the {0}. A dog stayed in the {1}.",
     "The sheep stayed in the", "The dog stayed in the"),
    ("yard", "field", "A cow stood in the {1}. A horse stood in the {0}.",
     "The horse was in the", "The cow was in the"),
    ("bag", "pocket", "Mom kept a coin in her {1} and a shell in her {0}.",
     "Mom kept the shell in her", "Mom kept the coin in her"),
    ("slide", "swing", "Leo played on the {0}. Amy played on the {1}.",
     "Leo played on the", "Amy played on the"),
    ("bed", "chair", "A scarf was under the {0}. A coat was under the {1}. A hat was on the floor.",
     "She found the scarf under the", "She found the coat under the"),
    ("fence", "gate", "By the {1} stood a fox. By the {0} stood a deer.",
     "The deer stood by the", "The fox stood by the"),
    ("bucket", "bowl", "Dad put sand in the {0} and water in the {1}.",
     "The sand was in the", "The water was in the"),
    ("kitchen", "backyard", "The bunny ran from the {1} to the {0}. The cat stayed in the {1} and did not go into the {0}.",
     "The bunny was now in the", "The cat was still in the"),
    ("cave", "castle", "The dragon left the {0} and went into the {1}. The bear stayed in the {0}. The dragon liked the {1}.",
     "The bear was still in the", "The dragon was now in the"),
    ("bench", "tree", "The bike was near the {1}, not the {0}. The truck was near the {0}, not the {1}.",
     "The truck was near the", "The bike was near the"),
)

# The last two columns are the fixed continuation and an alternative.
CONTROLS = (
    ("red", "yellow", "Mia wore a {} shirt. Lily danced. The girl who danced was", "Lily", "Mia"),
    ("bird", "bee", "Tom saw a {}. Bob waved to him. The boy who waved was", "Bob", "Tom"),
    ("round", "small", "A {} plate was on the shelf. The spoon was on the table. The spoon was on the", "table", "shelf"),
    ("white", "black", "The {} cat was in the barn. The pig was in the yard. The pig was in the", "yard", "barn"),
    ("Jane", "Lila", "{} saw a rainbow after the rain. It had many bright", "colors", "stars"),
    ("Joe", "Fred", "{} got a cut on his hand. His mom took him to the", "doctor", "farm"),
    ("garden", "park", "In the {} the children played hide and", "seek", "run"),
    ("table", "chair", "A girl sat on the {}. She loved to sing. She sang a", "song", "game"),
)
# fmt: on

GAPS = (
    (
        "It was getting late. The sun was going down and the sky was pink. "
        "A long way away some little birds were flying home. Everyone stopped for a while "
        "to look up at them and listen to their sweet song."
    ),
    (
        "Just then there was a loud noise. No one knew what it was. "
        "It came again, this time a little closer. Everyone was quiet for a long time. "
        "Then the noise stopped and everything was just as it had been before. "
        "There was nothing to be scared of after all."
    ),
    (
        "It had been a long day. The children were tired and wanted a little rest. "
        "They took off their shoes and sat down together in the soft grass. "
        "They talked about the fun they had that morning and what they wanted to do next. "
        "Soon it was time to go home for dinner."
    ),
)


def contrasts():
    for family, stories in (("actor", ACTORS), ("place", PLACES)):
        for distance in ("near", "far"):
            for i, (a, b, facts, first, second) in enumerate(stories):
                gap = "" if distance == "near" else GAPS[i % len(GAPS)] + " "
                openings = (facts.format(a, b), facts.format(b, a))
                for query, answers in ((first, (a, b)), (second, (b, a))):
                    pair = [f"{opening} {gap}{query}" for opening in openings]
                    yield f"{family}_{distance}", pair, answers
    for a, b, prompt, answer, foil in CONTROLS:
        yield "control", [prompt.format(a), prompt.format(b)], (answer, foil)


def cases(words):
    vocab = {word: i for i, word in enumerate(words)}
    seen = set()
    for family, pair, answers in contrasts():
        targets = [vocab[w.lower()] for w in answers]
        # Read the whole prefix so truncation cannot hide a malformed case.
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
                Counter(left) != Counter(right)
                or [swap.get(i, i) for i in left] != right
            ):
                raise ValueError(f"Unbalanced swap {pair}")
            if family.endswith("_near"):
                if len(left) > CONTEXT:
                    raise ValueError(f"Near story exceeds the local window {pair}")
            else:
                ages = [
                    len(left) - i for i, token in enumerate(left) if token in targets
                ]
                if left[-CONTEXT:] != right[-CONTEXT:] or not (
                    40 <= min(ages) <= max(ages) <= 90
                ):
                    raise ValueError(f"Invalid distant cue {pair}")
        yield family, pair, targets


def evaluate(words, predict):
    """Score raw first-step probabilities before sampling or repeat penalties."""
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
    return results


def report(results):
    for family, row in results.items():
        n = row["pairs"]
        extra = f", top-1 changed {row['changed']}/{n}" if family == "control" else ""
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
    parser.add_argument("--model", choices=["experts", "roles", "events", "spatial", "both"], default="both")
    args = parser.parse_args()
    if args.model in ("experts", "both"):
        import expert_stories

        print("Experts")
        compare(expert_stories)
    if args.model in ("roles", "both"):
        import role_stories

        print("Roles")
        compare(role_stories)
    if args.model == "events":
        import event_stories

        print("Events")
        compare(event_stories)
    if args.model == "spatial":
        import spatial_stories

        print("Spatial")
        compare(spatial_stories)
