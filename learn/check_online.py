# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Compare CSS updates with both an uninterrupted run and one-step NumPy writes."""

import json
import sys

import numpy as np

from learn.online_model import initial, predict, train


def check(states):
    expected = browser = initial()
    peak_s = peak_w = 0
    for frame in states:
        pair = frame["cue"], frame["target"]
        expected = train(expected, *pair)
        one_step = train(browser, *pair)
        browser = np.array(frame["s"]), np.array(frame["w"]), frame["n"]
        s, weights, count = browser
        assert count == expected[2] == one_step[2]
        # The CSSOM serializes rounded floats. Corrections divide by a
        # much smaller gain denominator than writes for previously unseen names.
        np.testing.assert_allclose(s, one_step[0], atol=5e-6, rtol=0)
        np.testing.assert_allclose(weights, one_step[1], atol=2e-4, rtol=0)
        np.testing.assert_allclose(s, expected[0], atol=1e-5, rtol=0)
        np.testing.assert_allclose(weights, expected[1], atol=2e-3, rtol=0)
        assert predict(expected, frame["ask"]) == frame["output"]
        assert predict(browser, frame["ask"]) == frame["output"]
        peak_s = max(peak_s, abs(s - expected[0]).max())
        peak_w = max(peak_w, abs(weights - expected[1]).max())
    print(
        f"{len(states)} updates matched NumPy. Max absolute differences {peak_s:.3g} in the inverse covariance and {peak_w:.3g} in the weights."
    )


if __name__ == "__main__":
    check(json.load(sys.stdin))
