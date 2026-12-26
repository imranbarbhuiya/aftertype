# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Compare raw next-token probabilities after distant edits and sampled continuations.

These hand-written probes test sensitivity to a cue. They reuse the same templates
at three distances and do not estimate accuracy on natural stories.
"""

import argparse
import re
from collections import Counter
from itertools import accumulate

import numpy as np

import checkpoint
import compare_depth
import deep_stories
from story.depth import CONTEXT, LIMIT

# No candidate appears in these shared passages. The nearest edit in each
# pair sits beyond the attention span, even with just the shortest passage.
BRIDGES = (
    (
        "It was a sunny day. A warm wind blew through the trees. The sky was bright and "
        "the grass was green. A little bird began to sing in the garden."
    ),
    (
        "Some children came to play near the tall trees. They ran up and down the hill and "
        "laughed a lot. Then they sat down to eat their lunch."
    ),
    (
        "After lunch the children went for a walk. They saw a big pond at the end of the path. "
        "The sun was still shining on the water."
    ),
)

# Single cues test whether the model favors a previously mentioned word.
SINGLE = (
    ("Amy", "Sara", "A girl named {} wore a blue dress.", "The girl in the blue dress was named"),
    (
        "Tim",
        "Sam",
        "A boy called {} lived in a little house.",
        "The boy in the little house was called",
    ),
    ("Max", "Bob", "The little white dog was called {}.", "The name of the little white dog was"),
    ("Lily", "Lucy", "The cat in the garden was named {}.", "The name of the cat was"),
    ("hat", "ball", "Sue had a red {} in her bag.", "Sue opened her bag and took out her red"),
    ("car", "boat", "Dad put a toy {} into a box.", "Inside the box was the toy"),
    (
        "duck",
        "frog",
        "On the farm a {} hid behind a rock.",
        "The animal hiding behind the rock was a",
    ),
    ("kite", "bike", "Tom had a blue {}.", "Tom went back home to get his blue"),
)

# Swap two relationships while preserving word counts. Ask about each role
# separately so a consistent preference for the last mention cannot win both.
SWAPS = (
    (
        "Tom",
        "Ben",
        "The boy in red was {}. The boy in blue was {}.",
        "The boy in {} was called",
        "red",
        "blue",
    ),
    (
        "Anna",
        "Mia",
        "A dog named {} and a cat named {} lived together.",
        "The name of the {} was",
        "dog",
        "cat",
    ),
    (
        "hat",
        "ball",
        "Sue had a red {}. Amy had a red {}.",
        "{} went home to get her red",
        "Sue",
        "Amy",
    ),
    (
        "boat",
        "car",
        "A toy {} was in a box. A toy {} was in a bag.",
        "Inside the {} was the toy",
        "box",
        "bag",
    ),
)


def tokens(text):
    return re.findall(r"[a-z]+|\.", text.lower())


def pairs(bridge):
    for a, b, opening, question in SINGLE:
        prefixes = (opening.format(a), opening.format(b))
        yield "cue", [f"{p} {bridge} {question}" for p in prefixes], (a, b)
        # The question now concerns an explicitly different, recent fact.
        if a.istitle():
            control, answer = "A new girl named Emma came to play. Her name was", "Emma"
        else:
            control, answer = "A boy found a pink doll on the ground. He picked up the pink", "doll"
        yield "local", [f"{p} {bridge} {control}" for p in prefixes], (answer, answer)
    for a, b, opening, question, first, second in SWAPS:
        prefixes = (opening.format(a, b), opening.format(b, a))
        for role, answers in ((first, (a, b)), (second, (b, a))):
            yield "swap", [f"{p} {bridge} {question.format(role)}" for p in prefixes], answers


def check_pair(prompts, answers, ids):
    left, right = map(tokens, prompts)
    edits = [i for i, (a, b) in enumerate(zip(left, right, strict=True)) if a != b]
    distance = len(left) - edits[-1]
    if distance <= CONTEXT or len(left) > 128 or not set(left + right) <= ids.keys():
        raise ValueError(f"Invalid distance, length or vocabulary in {prompts}")
    if answers[0] != answers[1] and set(left[-CONTEXT:]).intersection(answers):
        raise ValueError("Candidate visible in the short window")
    return distance


def report(rows):
    """Count a win only if the intended answer beats its foil under both edits."""
    for kind, cases in rows.items():
        gap, correct, foil, both, hits, flips, tv = np.asarray(cases).T
        n = len(cases)
        preference = ""
        if kind != "local":
            preference = f" P(other)={foil.mean():.3%} both={int(both.sum())}/{n}"
        if kind == "swap":
            # Each successive pair of questions asks about opposite roles.
            complete = both.reshape(-1, 2).all(axis=1)
            preference += f" both roles={complete.sum()}/{len(complete)}"
        print(
            f"  {kind:5} distance={int(gap.min())}–{int(gap.max())} "
            f"P(target)={correct.mean():.3%}{preference} top1={int(hits.sum())}/{2 * n} "
            f"top1 changes={int(flips.sum())}/{n} mean TV={tv.mean():.4f}",
            flush=True,
        )


def probes(predict, words, details=False):
    """Score first-step distributions before sampling, one row per prompt pair."""
    ids = {w: i for i, w in enumerate(words)}
    total = {"cue": [], "swap": [], "local": []}
    for bridge in accumulate(BRIDGES, lambda a, b: f"{a} {b}"):
        rows = {key: [] for key in total}
        for kind, prompts, expected in pairs(bridge):
            answers = [a.lower() for a in expected]
            distance = check_pair(prompts, answers, ids)
            targets = [ids[a] for a in answers]
            probs = np.stack([predict(s, limit=1)[0][1] for s in prompts])
            top = probs.argmax(axis=1)
            assigned = probs[[0, 1], targets]
            opposite = probs[[0, 1], targets[::-1]]
            if details:
                print(
                    kind,
                    distance,
                    prompts[0],
                    answers,
                    probs[:, targets].tolist(),
                    [words[i] for i in top],
                )
            rows[kind].append(
                (
                    distance,
                    assigned.mean(),
                    opposite.mean(),
                    (assigned > opposite).all(),
                    (top == targets).sum(),
                    top[0] != top[1],
                    np.abs(probs[0] - probs[1]).sum() / 2,
                )
            )
        report(rows)
        for key, cases in rows.items():
            total[key].extend(cases)
    print("  All distances")
    report(total)


def stories(predict, words):
    # Preselect one subject noun per opening. A later mention can be a
    # repetition and its absence can be appropriate. Neither measures coherence.
    nouns = ("ball", "dog", "bird", "cake", "car", "sound", "turtle", "kite", "dragon", "snowman")
    focus = dict(zip(compare_depth.PROMPTS, nouns, strict=True))
    if any(noun not in tokens(prompt) for prompt, noun in focus.items()):
        raise ValueError("Update the subject nouns to match the current prompts")
    late = {t: {"late_subject": 0, "past_32": 0} for t in compare_depth.TEMPERATURES}

    def generate(prompt, seed, temperature):
        trace = predict(
            prompt,
            temperature=temperature,
            seed=seed,
            sentences=compare_depth.SENTENCES,
            reduce=True,
            fewer_names=True,
            stronger_repeats=True,
            limit=LIMIT,
        )
        output = [words[i] for i, _, _ in trace]
        late[temperature]["past_32"] += len(output) > CONTEXT
        late[temperature]["late_subject"] += focus[prompt] in output[CONTEXT:]
        return " ".join(output)

    results = compare_depth.measure(generate, limit=LIMIT)
    total = Counter()
    for temp, counts in results.items():
        counts.update(late[temp])
        total.update(counts)
        print(f"  T={temp}", counts)
    print("  Total", dict(total))


def run(kind, details, sample):
    if kind == "deep":
        model, options = deep_stories, {}
    elif kind == "spatial":
        import spatial_stories

        model, options = spatial_stories, {}
    elif kind == "events":
        import event_stories

        model, options = event_stories, {}
    elif kind == "roles":
        import role_stories

        model, options = role_stories, {}
    elif kind == "experts":
        import expert_stories

        model, options = expert_stories, {}
    elif kind == "objects":
        import object_stories

        model, options = object_stories, {}
    elif kind == "associations":
        import association_stories

        model, options = association_stories, {}
    else:
        import memory_stories

        model, options = memory_stories, {"memory": kind == "memory"}
    data = model.load()
    words = data["words"]
    p = checkpoint.decode(data["weights"])

    def predict(prompt, **kwargs):
        # The original reader accepts 480 characters and retains only the last
        # 32 tokens. Keep the exact same suffix on the longer test cases.
        if kind == "deep" and len(prompt) > 480:
            prompt = " ".join(tokens(prompt)[-CONTEXT:])
        return model.predict(p, words, prompt, **options, **kwargs)

    print(kind, flush=True)
    probes(predict, words, details)
    if sample:
        stories(predict, words)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=("deep", "off", "memory", "associations", "objects", "experts", "roles", "events", "spatial", "all"),
        default="all",
    )
    parser.add_argument(
        "--details", action="store_true", help="Show each pair and its probabilities"
    )
    parser.add_argument("--stories", action="store_true", help="Also sample 160 stories per model")
    args = parser.parse_args()
    for name in ("deep", "off", "memory", "associations", "objects", "experts", "roles", "events", "spatial"):
        if args.model in ("all", name):
            run(name, args.details, args.stories)
