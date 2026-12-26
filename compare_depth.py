# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Compare free-running stories on matched prompts, seeds and temperatures.

Repeated triples and names absent from an opening are rough diagnostics. A new
character can be appropriate, and a story can lose the thread without either.
"""

import re
from itertools import product

from story.depth import LIMIT as DEEP_LIMIT
from story.depth import NAMES
from story.long import LIMIT

PROMPTS = (
    "Lily had a blue ball. One day she went to the park and lost her",
    "Tom and his dog Max went for a walk. When the rain started",
    "A little bird fell out of its nest. It could not",
    "Lucy wanted to make a cake for her mom. In the kitchen she found",
    "Tim and Ben had one toy car. They both wanted to",
    "One night a little girl heard a strange sound under her bed.",
    "A turtle and a rabbit decided to have a race. The turtle",
    "The wind took the red kite high into the sky. Sam looked",
    "Once upon a time there was a dragon who loved to",
    "The sun was shining on the snow. In the yard stood a snowman.",
)
SEEDS = (12, 42, 2026, 9090, 27164, 32761, 43478, 58315)
TEMPERATURES = (0.9, 1.2)
SENTENCES = 8


def measure(generate, limit=LIMIT):
    """Return per-temperature counts for one model, with repeat reduction on.

    generate(prompt, seed, temperature) supplies only the lowercase continuation
    with periods as separate tokens. Count each flag at most once per run.
    """
    results = {}
    for temperature in TEMPERATURES:
        counts = {"runs": 0, "repeat": 0, "new_name": 0, "truncated": 0, "tokens": 0}
        for prompt, seed in product(PROMPTS, SEEDS):
            opening = re.findall(r"[a-z]+|\.", prompt.lower())
            output = generate(prompt, seed, temperature).split()
            periods = output.count(".")
            complete = periods == SENTENCES and output[-1] == "."
            truncated = len(output) == limit and periods < SENTENCES
            if len(output) > limit or not (complete or truncated):
                raise ValueError(f"Unexpected stop for {prompt!r}, seed {seed}, T={temperature}")
            # Include the prompt and periods as in compare_sampling.py.
            tokens = opening + output
            triples = set(zip(tokens, tokens[1:], tokens[2:], strict=False))
            counts["runs"] += 1
            counts["repeat"] += len(triples) < len(tokens) - 2
            counts["new_name"] += bool(NAMES.intersection(output).difference(opening))
            counts["truncated"] += truncated
            counts["tokens"] += len(output)
        results[temperature] = counts
    return results


def benchmark(deep, original_sampler=False, full_length=False):
    import numpy as np

    import checkpoint

    if deep:
        import deep_stories as model
    else:
        import long_stories as model
    data = model.load()
    p = checkpoint.decode(data["weights"])
    words = data["words"]
    args = (words,) if deep else ([np.array(t) for t in data["tables"]], words)

    limit = DEEP_LIMIT if deep and full_length else LIMIT
    options = {"limit": limit}
    if deep and original_sampler:
        options.update(fewer_names=False, stronger_repeats=False)

    def generate(prompt, seed, temperature):
        trace = model.predict(
            p,
            *args,
            prompt,
            temperature=temperature,
            seed=seed,
            sentences=SENTENCES,
            reduce=True,
            **options,
        )
        return " ".join(words[i] for i, _, _ in trace)

    return measure(generate, limit)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("long", "deep", "both"), default="both")
    parser.add_argument(
        "--full-length",
        action="store_true",
        help="Allow the homepage model up to 128 tokens instead of matching the older 96-token cap",
    )
    parser.add_argument(
        "--original-sampler",
        action="store_true",
        help="Use the older sampling rules on both checkpoints",
    )
    args = parser.parse_args()
    for kind in ("long", "deep"):
        if args.model in (kind, "both"):
            print(
                kind, benchmark(kind == "deep", args.original_sampler, args.full_length), flush=True
            )
