# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Train a small retrieval head on frozen model activations."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

import checkpoint
import deep_stories
from association_stories import gates, matches
from long_stories import examples
from sentence.data import corpus
from story import VOCAB, association, memory
from story.association import DECAY, HIGH, LOW, QUERY, RADIUS, UNITS
from story.depth import CONTEXT, WIDTH
from story.facts import scenes
from train import adam


def extract(data, batches):
    """Keep only rows with retrieval candidates. The other gradients are zero."""
    samples = []
    kinds = np.array(association.types(data))
    salience = np.array(association.cues(data))
    offset = 0
    for batch, y, output in batches:
        query, r, word, lag, band, value = matches(batch[:, :-1], kinds, salience)
        if not len(r):
            continue
        rows, remap = np.unique(r, return_inverse=True)
        samples.append(
            (
                output[rows].astype("f"),
                query[rows],
                batch[rows, -1],
                remap + offset,
                word,
                lag,
                band,
                value.astype("f"),
                y[r, word].astype("f"),
            )
        )
        offset += len(rows)
    return tuple(np.concatenate(col) for col in zip(*samples, strict=True))


def natural(data, text, count=4096):
    rows, valid = examples(text, data["words"], count, memory.HISTORY)
    p = checkpoint.decode(data["weights"])
    print(len(valid), "natural targets", flush=True)
    return extract(data, deep_stories.batches(p, rows, valid, features=True))


def synthetic(data):
    rows = np.concatenate((scenes(data), scenes(data, 16384, 915, follow_up=True)))
    p = checkpoint.decode(data["weights"])

    def batches():
        for i in range(0, len(rows), 128):
            batch = rows[i : i + 128]
            x = batch[:, :-1]
            recent = x[:, -CONTEXT:]
            low, _ = deep_stories.block(p, p["embed"][recent], recent, 0)
            high, _ = deep_stories.block(p, low, recent, 1, last_only=True)
            output = deep_stories.summarize(p, high[:, 0], x)
            yield batch, deep_stories.readout(p, output, x), output

    print(len(rows), "synthetic targets", flush=True)
    return extract(data, batches())


def initialize(rng):
    return {
        "linkHidden": rng.normal(0, 0.05, (WIDTH, UNITS)),
        "linkBias": np.full(UNITS, 0.1),
        "linkLex": np.zeros((VOCAB, UNITS)),
        "linkKey": np.ones(VOCAB),
        "linkOut": rng.normal(0, 0.12, (UNITS, association.KINDS * 2)),
        "linkBase": np.zeros(association.KINDS * 2),
        "linkTap": np.ones(QUERY),
        "linkBand": np.ones(2 * RADIUS),
    }


def step(p, batch, kinds, importance):
    """Differentiate the exact softmax, storing only logits that can change."""
    h, q, gold, rows, word, lag, band, value, prior = batch
    hidden, gate = gates(p, h, q)
    col = kinds[word] * 2 + (band >= RADIUS)
    g = gate[rows, col]
    tap, kernel = p["linkTap"][lag], p["linkBand"][band]
    # Multiple matches for one output token share a logit and a normalizer.
    _, first, index = np.unique(rows * VOCAB + word, return_index=True, return_inverse=True)
    r, prob = rows[first], prior[first]
    cue = q[rows, lag]
    key = p["linkKey"][cue]
    raw = np.bincount(index, weights=g * tap * kernel * value * key)
    shift = raw.clip(LOW, HIGH)
    z = 1 + np.bincount(r, weights=prob * np.expm1(shift), minlength=len(h))
    label = word[first] == gold[r]
    loss = np.log(z) @ importance - shift[label] @ importance[r[label]]
    ds = (prob * np.exp(shift) / z[r] - label) * (shift == raw) * importance[r] / len(h)
    d = ds[index] * value * key
    channels = gate.shape[1]
    dg = np.bincount(
        rows * channels + col, weights=d * kernel * tap, minlength=len(h) * channels
    ).reshape(-1, channels)
    dh = (dg @ p["linkOut"].T) * (hidden > 0)
    lex = np.zeros_like(p["linkLex"])
    for j in range(QUERY):
        np.add.at(lex, q[:, j], dh * DECAY**j)
    lex[0] = 0
    return loss / len(h), {
        "linkHidden": h.T @ dh,
        "linkLex": lex,
        "linkBias": dh.sum(0),
        "linkOut": hidden.T @ dg,
        "linkBase": dg.sum(0),
        "linkKey": np.bincount(cue, weights=ds[index] * value * g * tap * kernel, minlength=VOCAB),
        "linkTap": np.bincount(lag, weights=d * g * kernel, minlength=QUERY),
        "linkBand": np.bincount(band, weights=d * g * tap, minlength=2 * RADIUS),
    }


def train(data, real, artificial, epochs=5):
    rng = np.random.default_rng(845)
    p = initialize(rng)
    update = adam(p)
    kinds = np.array(association.types(data))
    nr = len(real[0])
    total = nr + len(artificial[0])
    joined = [
        np.concatenate((a, b + nr if j == 3 else b))
        for j, (a, b) in enumerate(zip(real, artificial, strict=True))
    ]
    row = joined[3]
    size = 4096
    offsets = np.searchsorted(row, np.arange(total + 1))
    num = 0
    for epoch in range(epochs):
        order = rng.permutation(total)
        loss = 0.0
        for start in range(0, total, size):
            idx = order[start : start + size]
            count = offsets[idx + 1] - offsets[idx]
            r = np.repeat(np.arange(len(idx)), count)
            m = np.arange(len(r)) + (offsets[idx] + count - count.cumsum())[r]
            batch = (*[a[idx] for a in joined[:3]], r, *[a[m] for a in joined[4:]])
            score, grads = step(p, batch, kinds, np.where(idx < nr, 1.0, 0.22))
            num += 1
            loss += len(idx) * score
            update(grads, 0.016 * (1 - 0.85 * (epoch + start / total) / epochs), num)
        print("epoch", epoch + 1, "matched-row log loss change", round(loss / total, 5), flush=True)
    return p


def save(p, dest):
    result = {
        "base": sha256(memory.MODEL.read_bytes()).hexdigest(),
        "weights": checkpoint.encode(p),
    }
    dest.write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus")
    parser.add_argument("--out", type=Path, default=association.MODEL)
    args = parser.parse_args()
    data = memory.load()
    head, _ = corpus(args.corpus)
    save(train(data, natural(data, head), synthetic(data)), args.out)
