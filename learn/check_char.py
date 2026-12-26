# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Check the offline Chrome traces from verify_char_gpt.cjs against NumPy."""

import json
import sys

import numpy as np
from char_model import (
    CONTEXT,
    MAX_TEXT,
    encode,
    examples,
    forward,
    generate,
    gradients,
    train,
)


def reference_trace(trace):
    corpus, prompt = trace["corpus"], trace["prompt"]
    weights = train(trace["seed"], corpus, trace["steps"])
    losses = [gradients(w, corpus)[0] for w in weights]
    rows, targets = examples(corpus)
    training_probs, _ = forward(weights[-1], rows)
    hits = (training_probs.argmax(axis=1) == targets).astype(int).tolist()

    # Build each context from the reference continuation. Using the browser's
    # choices here could conceal a bug in how it feeds characters back.
    output = generate(weights[-1], prompt, length=24, temperature=trace["temperature"])
    winners = encode(output)
    history = ([0] * CONTEXT + encode(prompt))[-CONTEXT:] + winners
    rows = [history[i : i + CONTEXT] for i in range(len(winners))]
    probabilities, attention = forward(weights[-1], rows)
    # Check each operation in isolation too. Small errors in earlier Adam
    # updates compound if a later gradient is evaluated on different weights.
    browser = np.array(trace["weights"])
    local = [gradients(w, corpus) for w in browser]
    m = v = 0
    updates = [weights[0]]
    for step, g in enumerate(np.array(trace["gradients"]), 1):
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g**2
        delta = 0.055 * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
        updates.append(updates[-1] - delta)
    local_p, local_a = forward(browser[-1], rows)
    return {
        "corpusIds": encode(corpus) + [0] * (MAX_TEXT - len(corpus)),
        "promptIds": encode(prompt) + [0] * (CONTEXT - len(prompt)),
        "weights": weights,
        "gradients": [grad for _, grad in local[:-1]],
        "adam": updates,
        "stepLoss": [loss for loss, _ in local],
        "stepProbs": local_p,
        "stepAttention": local_a,
        "correct": sum(hits),
        "hits": hits + [0] * (MAX_TEXT - len(hits)),
        "chart": trace["losses"],
        "losses": losses,
        "winners": winners,
        "probabilities": probabilities,
        "attention": attention,
    }


def verify(traces):
    peaks = {}
    counts = {}
    for trace in traces:
        trace = dict(
            trace,
            adam=trace["weights"],
            stepLoss=trace["losses"],
            stepProbs=trace["probabilities"],
            stepAttention=trace["attention"],
        )
        for field, values in reference_trace(trace).items():
            expected = np.asarray(values)
            actual = np.asarray(trace[field])
            # CSSOM rounds serialized numbers. Any character ID must match exactly.
            tolerance = {
                "weights": 1e-3,
                "gradients": 1e-4,
                "adam": 1e-4,
                "stepLoss": 2e-5,
                "stepProbs": 1e-4,
                "stepAttention": 1e-4,
                "losses": 1e-3,
                "probabilities": 1e-3,
                "attention": 1e-3,
            }.get(field, 0)
            np.testing.assert_allclose(
                actual,
                expected,
                atol=tolerance,
                rtol=0,
                equal_nan=False,
                err_msg=f"{trace['name']}, {field}",
            )
            counts[field] = counts.get(field, 0) + actual.size
            error = abs(actual - expected).max(initial=0)
            peaks[field] = max(peaks.get(field, 0), error)

    print(f"{len(traces)} browser states matched NumPy. Maximum absolute errors")
    for field, peak in peaks.items():
        print(f"  {field:16s} {peak:.3g} over {counts[field]:,} values")


if __name__ == "__main__":
    verify(json.load(sys.stdin))
