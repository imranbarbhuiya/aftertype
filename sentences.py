# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Train, evaluate or run the word-level Aftertype network."""

import argparse
import json
from pathlib import Path

import numpy as np

import checkpoint
from sentence import CHOICES, CONTEXT, LIMIT, ORDERS, VOCAB
from sentence.data import ROWS, SEED, dataset, lookup
from train import adam, forward, initialize

MODEL = Path("sentence/model.json")


def fit(x, tables, epochs=5):
    rng = np.random.default_rng(SEED)
    p = initialize(rng, vocab=VOCAB, hidden=64, depth=6, rows=(ROWS + 1,) * len(ORDERS))
    print(
        f"{sum(v.size for v in p.values()):,} parameters, {len(x):,} training tokens",
        flush=True,
    )
    suffixes = lookup(x[:, :-1], tables)
    update = adam(p)
    batch_size = 512
    steps = (len(x) + batch_size - 1) // batch_size
    for epoch in range(epochs):
        order = rng.permutation(len(x))
        for i in range(steps):
            ids = order[i * batch_size : (i + 1) * batch_size]
            grads = forward(p, x[ids, :-1], x[ids, -1], rng, suffixes=[s[ids] for s in suffixes])
            step = epoch * steps + i + 1
            lr = 0.008 * min(1, (steps * epochs - step) / (steps * 2) + 0.08)
            update(grads, lr, step)
        print(f"Finished epoch {epoch + 1} of {epochs}", flush=True)
    return p


def evaluate(p, tables, train, test):
    counts = np.zeros((VOCAB, VOCAB))
    np.add.at(counts, (train[:, -2], train[:, -1]), 1)
    gold = test[:, -1]
    baseline = counts.argmax(1)[test[:, -2]]
    probs = []
    for batch in np.array_split(test, 20):
        x = batch[:, :-1]
        y, _ = forward(p, x, suffixes=lookup(x, tables))
        probs.append(y)
    y = np.concatenate(probs)
    print(f"Bigram baseline: {sum(baseline == gold)}/{len(test)} ({(baseline == gold).mean():.2%})")
    correct = y.argmax(1) == gold
    print(f"Model: {correct.sum()}/{len(test)} ({correct.mean():.2%})")
    print(f"Perplexity: {np.exp(-np.log(y[np.arange(len(test)), gold]).mean()):.3f}")


def predict(p, tables, vocab, prompt, rank=1, heads=None):
    if rank not in range(1, CHOICES + 1):
        raise ValueError(f"Choose a rank from 1 to {CHOICES}")
    ids = [vocab.index(w) + 1 for w in prompt.lower().split()]
    if not 1 <= len(ids) <= 2:
        raise ValueError("Enter one or two words")
    trace = []
    for step in range(LIMIT):
        x = np.asarray([([0] * CONTEXT + ids)[-CONTEXT:]], dtype=np.int32)
        y, attention = forward(p, x, heads=heads, suffixes=lookup(x, tables))
        winner = int(np.argsort(-y[0], kind="stable")[rank - 1 if step == 0 else 0])
        trace.append((winner, y[0], attention[0]))
        if not winner:
            break
        ids.append(winner)
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--corpus", help="Local TinyStoriesV2-GPT4-train.txt or its first 128 MiB")
    parser.add_argument("--rank", type=int, choices=range(1, CHOICES + 1), default=1)
    parser.add_argument("prompts", nargs="*")
    args = parser.parse_args()
    if args.train or args.evaluate:
        vocab, tables, train, test = dataset(args.corpus)
    if args.train:
        p = fit(train, tables)
        data = {
            "words": vocab,
            "tables": [t.tolist() for t in tables],
            "weights": checkpoint.encode(p),
        }
        MODEL.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    data = checkpoint.read(MODEL)
    p = checkpoint.decode(data["weights"])
    if args.train or args.evaluate:
        if data["words"] != vocab or data["tables"] != [t.tolist() for t in tables]:
            raise ValueError("The corpus does not match the checkpoint")
        evaluate(p, tables, train, test)
    vocab = data["words"]
    tables = [np.array(t) for t in data["tables"]]
    for prompt in args.prompts:
        trace = predict(p, tables, vocab, prompt, args.rank)
        result = "".join(" " + vocab[w - 1] if w else "." for w, _, _ in trace)
        print(f"{prompt} →{result}")


if __name__ == "__main__":
    main()
