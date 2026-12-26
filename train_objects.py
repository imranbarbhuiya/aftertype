# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Learn event detection and next-token adjustments with a frozen story model."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

import checkpoint
import deep_stories
import object_stories
from long_stories import examples
from sentence.data import corpus
from story import association, handoffs, objects
from story.depth import CONTEXT, WIDTH
from story.memory import HISTORY
from story.objects import FRAME, HIDDEN, TAGS
from train import adam


def features(data, text, stories=2048):
    """Score the frozen model on the training side of the story corpus."""
    p = checkpoint.decode(data["weights"])
    rows, valid = examples(text, data["words"], stories, HISTORY)
    print(len(valid), "natural targets", flush=True)
    yield from deep_stories.batches(p, rows, valid, features=True)


def generated(data, rows):
    p = checkpoint.decode(data["weights"])
    for i in range(0, len(rows), 128):
        batch = rows[i : i + 128]
        x = batch[:, :-1]
        recent = x[:, -CONTEXT:]
        low, _ = deep_stories.block(p, p["embed"][recent], recent, 0)
        high, _ = deep_stories.block(p, low, recent, 1, last_only=True)
        output = deep_stories.summarize(p, high[:, 0], x)
        yield batch, deep_stories.readout(p, output, x), output


def initialize(prefix, rng):
    writer = prefix == "write"
    output = 1 if writer else 2
    p = {
        prefix + "Filter": rng.normal(0, 0.09, (FRAME * TAGS, HIDDEN)),
        prefix + "Bias": np.full(HIDDEN, 0.2),
        prefix + "Out": rng.normal(0, 0.1, HIDDEN if writer else (HIDDEN, 2)),
        prefix + "Base": np.full(output, 0.0 if writer else 1.0),
    }
    p[prefix + "Filter"][::TAGS] = 0
    if not writer:
        p["askProject"] = rng.normal(0, 0.015, (WIDTH, HIDDEN))
    return p


def backward(p, prefix, seq, h, ds, output=None):
    ds = ds / len(seq)
    dh = (ds.reshape(len(seq), -1) @ p[prefix + "Out"].reshape(HIDDEN, -1).T) * (h > 0)
    filt = np.zeros_like(p[prefix + "Filter"])
    for i in range(FRAME):
        np.add.at(filt, i * TAGS + seq[:, i], dh)
    filt[::TAGS] = 0
    g = {
        prefix + "Filter": filt,
        prefix + "Bias": dh.sum(0),
        prefix + "Out": h.T @ ds,
        prefix + "Base": np.atleast_1d(ds.sum(0)),
    }
    if output is not None:
        g["askProject"] = output.T @ dh
    return g


def fit_writer(seq, label, epochs=5):
    """Binary cross-entropy on whether to save the nearest (object, person) pair."""
    rng = np.random.default_rng(470)
    p = initialize("write", rng)
    update = adam(p)
    step = 0
    for epoch in range(epochs):
        order = rng.permutation(len(seq))
        correct = 0
        for start in range(0, len(seq), 1024):
            idx = order[start : start + 1024]
            h = object_stories.hidden(p, seq[idx], "write")
            score = h @ p["writeOut"] + p["writeBase"][0]
            ds = 1 / (1 + np.exp(-score)) - label[idx]
            correct += ((score > 0) == label[idx]).sum()
            step += 1
            update(backward(p, "write", seq[idx], h, ds), 0.016 * (1 - 0.85 * epoch / epochs), step)
        print("write", epoch + 1, round(correct / len(seq), 5), flush=True)
    return checkpoint.encode(p)


def extract(writer, batches):
    """Compress the frozen distribution into two disjoint sets of readable answers."""
    samples = []
    for batch, prior, h in batches:
        seq, r, word, side = object_stories.read_targets(writer, batch[:, :-1])
        if len(r):
            rows, index = np.unique(r, return_inverse=True)
            mass = np.zeros((len(rows), 2))
            gold = np.zeros_like(mass)
            np.add.at(mass, (index, side), prior[r, word].astype("f"))
            np.add.at(gold, (index, side), word == batch[r, -1])
            samples.append((seq[rows], h[rows].astype("f"), mass, gold))
    return tuple(np.concatenate(a) for a in zip(*samples, strict=True))


def read_step(p, seq, h, mass, gold, weight):
    hidden = object_stories.hidden(p, seq, "ask", h)
    logits = hidden @ p["askOut"] + p["askBase"]
    delta = logits.clip(0, 24)
    # Compute the exact change in the full vocabulary softmax denominator.
    z = 1 + (mass * np.expm1(delta)).sum(1, keepdims=True)
    loss = (np.log(z[:, 0]) - (gold * delta).sum(1)) @ weight
    ds = (mass * np.exp(delta) / z - gold) * weight[:, None] * (delta == logits)
    return loss, backward(p, "ask", seq, hidden, ds, h)


def fit_reader(real, made, epochs=8):
    rng = np.random.default_rng(1216)
    p = initialize("ask", rng)
    update = adam(p)
    data = [np.concatenate((a, b)) for a, b in zip(real, made, strict=True)]
    n = len(data[0])
    print("readable natural and generated", len(real[0]), len(made[0]), flush=True)
    step = 0
    for epoch in range(epochs):
        loss = 0.0
        order = rng.permutation(n)
        for start in range(0, n, 1024):
            idx = order[start : start + 1024]
            change, grads = read_step(
                p, *(a[idx] for a in data), np.where(idx < len(real[0]), 1.0, 0.16)
            )
            step += 1
            loss += change
            update(grads, 0.014 * (1 - 0.85 * epoch / epochs), step)
        print("read", epoch + 1, round(loss / n, 5), flush=True)
    return checkpoint.encode(p)


def save(weights, dest):
    data = {"weights": weights, "base": sha256(association.MODEL.read_bytes()).hexdigest()}
    dest.write_text(json.dumps(data, separators=(",", ":")) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus")
    parser.add_argument("--out", type=Path, default=objects.MODEL)
    args = parser.parse_args()
    data = association.load()
    rows, frames, labels = handoffs.examples(data["words"])
    weights = fit_writer(frames, labels)
    writer = checkpoint.decode(weights)
    synth = extract(writer, generated(data, rows))
    natural = extract(writer, features(data, corpus(args.corpus)[0]))
    weights.update(fit_reader(natural, synth))
    save(weights, args.out)


if __name__ == "__main__":
    main()
