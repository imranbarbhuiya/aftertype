# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Check every carried weight and all generated tokens, including hidden tails."""

import json
import sys

import numpy as np

from learn.char_model import generate
from learn.continual_model import State, initial, teach


def check(run):
    reference = initial()
    results = run["states"]
    peak = 0
    tokens = 0
    for i, frame in enumerate(results):
        weights = np.asarray(frame["weights"])
        if i == 0:
            np.testing.assert_allclose(weights, reference.weights, rtol=0, atol=6e-6)
        elif i <= len(run["lines"]):
            line = run["lines"][i - 1]
            expected = teach(reference, line, run["practice"], steps=run["steps"])
            diff = np.abs(weights - expected.weights)
            peak = max(peak, float(diff.max()))
            print(f"Lesson {i} max {diff.max():.6g}, mean {diff.mean():.6g}")
            np.testing.assert_allclose(weights, expected.weights, rtol=0, atol=0.005)
            assert list(expected.recent) == frame["recent"]
        for item in [*frame["probes"], frame["free"]]:
            output = generate(weights, item["prompt"], 16)
            assert output == item["output"], (item, output)
            tokens += len(output)
        reference = State(weights, tuple(frame["recent"]), frame["lessons"])
    print(f"{tokens} generated IDs matched NumPy, max weight difference {peak:.6g}")


if __name__ == "__main__":
    for run in json.load(sys.stdin):
        check(run)
