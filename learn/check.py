# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Compare the offline Chrome traces from verify_learning.cjs with NumPy."""

import json
import sys

import numpy as np

from reference import TEST, forward, gradients, labels, train


def reference_trace(trace):
    targets = labels(trace["flip"])
    for i, value in trace["edits"].items():
        targets[int(i)] = value
    weights = train(trace["seed"], targets, trace["steps"])
    losses, grads = zip(*(gradients(w, targets) for w in weights), strict=True)
    probs, attention = forward(weights[-1], np.array([trace["query"]]))
    predictions = forward(weights[-1], TEST)[0].argmax(axis=1)
    rule = TEST[np.arange(len(TEST)), (TEST[:, 2] - 8) ^ int(trace["flip"])]
    if trace["name"] == "friends":
        buddy = np.array([5, 4, 6, 7, 1, 0, 2, 3])[rule]
        np.testing.assert_array_equal(predictions, buddy)
    return {
        "predictions": predictions,
        "correct": int((predictions == rule).sum()),
        "weights": weights,
        "losses": losses,
        "gradients": grads[:-1],
        "probabilities": probs[0],
        "attention": attention[0],
        "winner": probs[0].argmax(),
    }


def verify(traces):
    peaks = {}
    counts = {}
    for trace in traces:
        for field, values in reference_trace(trace).items():
            expected = np.asarray(values)
            actual = np.asarray(trace[field])
            # CSSOM rounds numeric properties when serializing them as strings.
            tolerance = {"winner": 0, "weights": 2e-4}.get(field, 2e-5)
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


def verify_sweep(sweep):
    totals = {}
    times = []
    for row in sweep:
        flip, steps = row["flip"], row["steps"]
        rule = TEST[np.arange(len(TEST)), (TEST[:, 2] - 8) ^ int(flip)]
        w = train(row["seed"], labels(flip), steps)[-1]
        predictions = forward(w, TEST)[0].argmax(axis=1)
        np.testing.assert_array_equal(row["predictions"], predictions)
        assert row["correct"] == int((predictions == rule).sum())
        totals.setdefault(steps, []).append(row["correct"])
        if steps == 32:
            times.append(row["ms"])
    for step, scores in sorted(totals.items()):
        print(f"Step {step:2d}   {sum(scores)}/{len(TEST) * len(scores)} correct")
    print(f"32 updates in {np.median(times):g} ms median ({min(times)}–{max(times)})")


if __name__ == "__main__":
    data = json.load(sys.stdin)
    verify(data["traces"])
    verify_sweep(data["sweep"])
