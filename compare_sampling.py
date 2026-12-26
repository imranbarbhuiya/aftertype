# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Compare repeat settings on matched prompts and seeds using the Python reference."""

from itertools import product

import numpy as np

import checkpoint
from stories import MODEL, predict, tokenize

PROMPTS = (
    "Tim saw a big",
    "Lily found a",
    "One sunny day",
    "The sun",
    "Once upon a time there was a little",
    "A cat and a dog",
    "The little bird",
    "One day Lily",
    "Tom and his dog",
    "One day a little girl named Lily",
)
SEEDS = (
    1,
    12,
    42,
    77,
    257,
    1234,
    2026,
    4366,
    9090,
    12345,
    21694,
    32761,
    43478,
    51660,
    58315,
    65520,
)


def main():
    data = checkpoint.read(MODEL)
    words = data["words"]
    tables = [np.array(t) for t in data["tables"]]
    params = checkpoint.decode(data["weights"])
    for reduce in (False, True):
        repeated = 0
        for prompt, seed in product(PROMPTS, SEEDS):
            trace = predict(
                params,
                tables,
                words,
                prompt,
                temperature=0.9,
                seed=seed,
                reduce=reduce,
                sentences=4,
            )
            tokens = tokenize(words, prompt) + [token for token, _, _ in trace]
            triples = list(zip(tokens, tokens[1:], tokens[2:], strict=False))
            repeated += len(set(triples)) < len(triples)
        print(
            f"Reduce repeats {reduce}: {repeated}/{len(PROMPTS) * len(SEEDS)} runs repeated a trigram"
        )


if __name__ == "__main__":
    main()
