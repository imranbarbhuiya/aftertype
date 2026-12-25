# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Measure the exported network on unseen words, or print reference predictions."""
import sys
from train import ALPHABET, T, tokenize, data, forward
import numpy as np
from pathlib import Path
import json


def load():
    return {key:np.asarray(v) for key,v in json.loads(Path("weights.json").read_text()).items()}


def predict(params, text):
    ids = ([0]*T + tokenize(text))[-T:]
    probs = []
    for _ in range(8):
        y, attention = forward(params, np.array([ids[-T:]]))
        if not probs:
            first = attention[0].tolist()
        probs.append(y[0].tolist())
        ids.append(int(y.argmax()))
        if ids[-1] == 0:
            break
    return {"answer": "".join(ALPHABET[i] for i in ids[T:]), "p":probs, "a":first}


if __name__ == "__main__":
    model = load()
    if len(sys.argv) == 1:
        (train, _), (test, _) = data()
        actual = test[:,T]
        y, _ = forward(model, test[:,:T])
        pairs = np.zeros((27,27))
        np.add.at(pairs, (train[:,T-1], train[:,T]),1)
        for name, guess in [("Most frequent", pairs.sum(0).argmax()),
                            ("Previous letter", pairs.argmax(1)[test[:,T-1]]),
                            ("Model", y.argmax(1))]:
            hit = (actual == guess)
            print(f"{name}: {hit.sum()}/{len(hit)} ({hit.mean():.2%})")
    elif sys.argv[1]=="--json":
        print(json.dumps({word:predict(model,word) for word in sys.argv[2:]}))
    else:
        for word in sys.argv[1:]:
            result = predict(model,word)
            probs = np.array(result["p"][0])
            print(f'{word:>4} → {result["answer"]:<9}', ' '.join(f'{ALPHABET[i]} {probs[i]:.2%}' for i in (-probs).argsort()[:4]))
