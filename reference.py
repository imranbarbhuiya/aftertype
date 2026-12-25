# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Measure the exported network on unseen words, or print reference predictions."""

import json
import sys

import numpy as np

from checkpoint import load
from train import ALPHABET, T, data, forward, tokenize


def predict(params, text, heads=None):
    ids = ([0] * T + tokenize(text))[-T:]
    probs = []
    for _ in range(12):
        y, attention = forward(params, np.array([ids[-T:]]), heads=heads)
        if not probs:
            first = attention[0].tolist()
        probs.append(y[0].tolist())
        ids.append(int(y.argmax()))
        if ids[-1] == 0:
            break
    return {"answer": "".join(ALPHABET[i] for i in ids[T:]), "p": probs, "a": first}


if __name__ == "__main__":
    model = load()
    if len(sys.argv) == 1:
        (train, _), (test, _) = data()
        actual = test[:, T]
        y, _ = forward(model, test[:, :T])
        print("Mean negative log likelihood", -np.log(y[np.arange(len(test)), actual]).mean())
        pairs = np.zeros((27, 27))
        np.add.at(pairs, (train[:, T - 1], train[:, T]), 1)
        for name, guess in [
            ("Most frequent", pairs.sum(0).argmax()),
            ("Previous letter", pairs.argmax(1)[test[:, T - 1]]),
            ("Model", y.argmax(1)),
        ]:
            hit = actual == guess
            print(f"{name}: {hit.sum()}/{len(hit)} ({hit.mean():.2%})")
    elif sys.argv[1] == "--json":
        print(json.dumps({word: predict(model, word) for word in sys.argv[2:]}))
    else:
        for word in sys.argv[1:]:
            result = predict(model, word)
            probs = np.array(result["p"][0])
            print(
                f"{word:>4} → {result['answer']:<9}",
                " ".join(f"{ALPHABET[i]} {probs[i]:.2%}" for i in (-probs).argsort()[:4]),
            )
