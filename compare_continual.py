# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Measure recall after three lessons in the NumPy character GPT.

Each triple starts at seed 11. Toggle rehearsal and weight inheritance
separately. Give the model the first word and compare the visible completion
through the first period or exclamation mark with the entire training line.
"""

from dataclasses import replace
from itertools import product
from random import Random

from learn.char_model import generate
from learn.continual_model import initial, teach

COUNT = 64


def triples():
    """Sample without replacement, then mix the lesson order within each triple."""
    rng = Random(27164)
    groups = (
        (
            "ada cal dia eve fin gus ivy jen kit leo",
            (
                "won a race.",
                "had tea.",
                "sang.",
                "ran fast!",
                "can ski.",
                "made jam.",
                "got a map.",
                "wore red.",
            ),
        ),
        (
            "owls bats foxes tigers seals bears ants rats ducks frogs",
            (
                "can eat.",
                "rest.",
                "are shy.",
                "hide.",
                "wake up!",
                "eat food.",
                "can move.",
                "saw me.",
            ),
        ),
        (
            "bring find get grab hold lift move pack pass take",
            (
                "my bag.",
                "the mug.",
                "a coat.",
                "two pens.",
                "it back!",
                "the key.",
                "a sock.",
                "my cup.",
            ),
        ),
    )
    samples = []
    for starts, endings in groups:
        lines = [f"{a} {b}" for a, b in product(starts.split(), endings)]
        assert all(len(line) <= 16 for line in lines)
        samples.append(rng.sample(lines, COUNT))
    for lines in zip(*samples, strict=True):
        assert len({line.split()[0] for line in lines}) == 3
        yield rng.sample(lines, 3)


def recall(lines, practice, restart=False):
    state = initial()
    for line in lines:
        if restart:
            # Preserve batch contents, step budget and learning-rate schedule.
            state = replace(state, weights=initial().weights)
        state = teach(state, line, practice=practice)
    matches = []
    for line in lines:
        prompt = line.split()[0]
        assert 1 <= len(prompt) <= 8 and line.endswith((".", "!"))
        output = generate(state.weights, prompt, length=16)
        stop = next((i + 1 for i, ch in enumerate(output) if ch in ".!"), len(output))
        matches.append(prompt + output[:stop] == line)
    return matches


def main():
    cases = list(triples())
    print("Exact greedy continuations from the first word after lesson three")
    for label, practice, restart in (
        ("Carry, new line only", False, False),
        ("Restart with practice", True, True),
        ("Carry with practice", True, False),
    ):
        results = [recall(lines, practice, restart) for lines in cases]
        earlier = sum(a + b for a, b, _ in results)
        newest = sum(c for _, _, c in results)
        complete = sum(all(row) for row in results)
        print(
            f"{label}   earlier {earlier}/{2 * COUNT}   "
            f"newest {newest}/{COUNT}   all three {complete}/{COUNT}"
        )


if __name__ == "__main__":
    main()
