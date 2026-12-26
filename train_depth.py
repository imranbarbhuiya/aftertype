# /// script
# requires-python = ">=3.12"
# dependencies = ["mlx==0.33.0", "numpy==2.5.5"]
# ///
"""Train both causal blocks from scratch on Apple silicon. The browser needs no MLX."""

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx import nn

import checkpoint
from long_stories import passages
from sentence.data import corpus
from story import PAD, UNKNOWN, VOCAB
from story.depth import CONTEXT, DEPTH, EPS, HEADS, HIDDEN, MODEL, WIDTH, WINDOWS
from story.memory import HISTORY

LENGTH = 64
BATCH = 48
SEED = 2718


def init():
    def weight(rows, cols, scale=1.0):
        return mx.random.normal((rows, cols)) * (scale / rows**0.5)

    p = {"embed": weight(VOCAB, WIDTH, 4), "read": weight(WIDTH, VOCAB), "bias": mx.zeros(VOCAB)}
    for i, span in enumerate(WINDOWS):
        for kind in ("q", "k", "v"):
            p[f"{kind}{i}"] = weight(WIDTH, HEADS * DEPTH, 0.7)
        p[f"o{i}"] = weight(HEADS * DEPTH, WIDTH, 0.35)
        p[f"up{i}"] = weight(WIDTH, HIDDEN)
        p[f"down{i}"] = weight(HIDDEN, WIDTH, 0.4)
        p[f"pos{i}"] = -mx.array([0.0, 0.08, 0.4, 1.2])[:, None] * mx.arange(span)
    # A dynamic shared gate scales the learned per-word recall adjustment.
    p["recall"] = mx.zeros(VOCAB - 3)
    p["recent"] = mx.zeros(VOCAB - 3)
    p["gate"] = mx.zeros(WIDTH)
    return p


def norm(h):
    return mx.fast.rms_norm(h, None, EPS)


def logits(p, x):
    # PAD delimits stories. Only valid queries contribute to the loss.
    b, t = x.shape
    index = mx.arange(t)
    lag = index[:, None] - index[None, :]
    group = mx.cumsum((x == PAD).astype(mx.int32), axis=1)
    source = (x[:, None, :] != PAD) & (group[:, :, None] == group[:, None, :])
    h = p["embed"][x]
    for i, span in enumerate(WINDOWS):
        n = norm(h)
        projected = [
            (n @ p[f"{key}{i}"]).reshape(b, t, HEADS, DEPTH).transpose(0, 2, 1, 3)
            for key in ("q", "k", "v")
        ]
        q, k, v = projected
        valid = source & ((lag >= 0) & (lag < span))
        bias = p[f"pos{i}"][:, mx.clip(lag, 0, span - 1)]
        scores = (q @ k.swapaxes(-1, -2)) * DEPTH**-0.5 + bias
        a = mx.softmax(mx.where(valid[:, None], scores, -1e5), axis=-1)
        h = h + (a @ v).transpose(0, 2, 1, 3).reshape(b, t, -1) @ p[f"o{i}"]
        h = h + mx.maximum(0, norm(h) @ p[f"up{i}"]) @ p[f"down{i}"]
    if "topic" in p:
        # Sum a learned vector per token, with exactly the same story boundary
        # and causal mask as attention. Padding never contributes.
        history = source & (lag >= 0) & (lag < HISTORY)
        summary = history.astype(h.dtype) @ p["topic"][x]
        h = h + norm(summary) @ p["project"]
    h = norm(h)
    scores = h @ p["read"] + p["bias"]
    # Compute the most recent occurrence using only the causal prefix. A
    # passage boundary invalidates all earlier stamps, including a repeated name.
    hits = x[:, None, :] == mx.arange(3, VOCAB)[None, :, None]
    last = mx.cummax(mx.where(hits, index, -100), axis=-1)
    boundary = mx.cummax(mx.where(x == PAD, index, -100), axis=1)
    age = mx.where(last > boundary[:, None, :], index - last, HISTORY).swapaxes(1, 2)
    boost = 1 + mx.tanh(mx.sum(h * p["gate"], axis=-1, keepdims=True))
    recall = (age < CONTEXT) * p["recall"]
    if "distant" in p:
        recall = recall + ((age >= CONTEXT) & (age < HISTORY)) * p["distant"]
    change = recall * boost + (age < 4) * p["recent"]
    return mx.concatenate((scores[:, :, :3], scores[:, :, 3:] + change), axis=-1)


def loss(p, batch):
    x, y = batch[:, :-1], batch[:, 1:]
    valid = (x != PAD) & (y != PAD) & (y != UNKNOWN)
    ce = nn.losses.cross_entropy(logits(p, x), y)
    return mx.sum(ce * valid) / mx.sum(valid)


def tokens(text, words):
    from array import array

    ids = array("H")
    for seq in passages(text, words):
        ids.extend(seq)
        ids.append(PAD)
    return np.frombuffer(ids, dtype=np.uint16)


def train(ids, steps, words, path, *, initialize=init, length=LENGTH, batch_size=BATCH, peak=0.005):
    mx.random.seed(SEED)
    p = initialize()
    opt = optim.AdamW(learning_rate=0.001, betas=[0.9, 0.98], weight_decay=0.02)
    opt.init(p)
    grad = mx.value_and_grad(loss)
    data = mx.array(ids.astype(np.int32))
    mx.eval(data, p, opt.state)

    @mx.compile
    def step(p, state, start, rate):
        opt.state = state
        opt.learning_rate = rate
        batch = data[start[:, None] + mx.arange(length + 1)]
        value, grads = grad(p, batch)
        return opt.apply_gradients(grads, p), opt.state, value

    state = opt.state
    print(
        f"{len(ids):,} input IDs including boundaries. {sum(v.size for v in p.values()):,} parameters.",
        flush=True,
    )
    start_time = time.monotonic()
    rng = np.random.default_rng(SEED)
    for i in range(1, steps + 1):
        offset = mx.array(rng.integers(0, len(ids) - length, size=batch_size, dtype=np.int32))
        rate = peak * min(1.0, i / 150, 0.08 + (steps - i) / (steps * 0.58))
        p, state, value = step(p, state, offset, mx.array(rate))
        mx.eval(p, state, value)
        if i in (1, 10, 50) or i % 250 == 0 or i == steps:
            print(
                f"step {i:5d}  loss {value.item():.4f}  {time.monotonic() - start_time:.1f}s",
                flush=True,
            )
    weights = checkpoint.encode({k: np.asarray(v) for k, v in p.items()})
    path.write_text(json.dumps({"words": words, "weights": weights}, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus")
    parser.add_argument("--steps", type=int, default=16000)
    parser.add_argument("--out", type=Path, default=MODEL)
    args = parser.parse_args()
    words = checkpoint.read("story/model.json")["words"]
    head, _ = corpus(args.corpus)
    train(tokens(head, words), args.steps, words, args.out)
