# /// script
# requires-python = ">=3.12"
# dependencies = ["mlx==0.33.0", "numpy==2.5.5"]
# ///
"""Train a residual mixture of experts on the frozen story model with MLX."""

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx import nn

import checkpoint
from sentence.data import corpus
from story import PAD, UNKNOWN, VOCAB, memory, objects
from story.depth import CONTEXT, DEPTH, HEADS, WIDTH, WINDOWS
from story.experts import COUNT, LEVELS, MODEL, UNITS
from story.memory import HISTORY
from train_depth import norm, tokens

SEED = 9743
BATCH = 16
LENGTH = 160


def frozen(p, x):
    """Keep Block 2’s keys and values for the new query."""
    b, t = x.shape
    ix = mx.arange(t)
    lag = ix[:, None] - ix[None, :]
    group = mx.cumsum((x == PAD).astype(mx.int32), axis=1)
    source = (x[:, None, :] != PAD) & (group[:, :, None] == group[:, None, :]) & (lag >= 0)
    h = p["embed"][x]
    for i, span in enumerate(WINDOWS):
        n = norm(h)
        q, k, v = [
            (n @ p[f"{kind}{i}"]).reshape(b, t, HEADS, DEPTH).transpose(0, 2, 1, 3)
            for kind in "qkv"
        ]
        valid = source & (lag < span)
        offset = mx.clip(lag, 0, span - 1)
        score = (q @ k.swapaxes(-1, -2)) * DEPTH**-0.5 + p[f"pos{i}"][:, offset]
        a = mx.softmax(mx.where(valid[:, None], score, -1e5), axis=-1)
        h = h + (a @ v).transpose(0, 2, 1, 3).reshape(b, t, -1) @ p[f"o{i}"]
        h = h + mx.maximum(0, norm(h) @ p[f"up{i}"]) @ p[f"down{i}"]
    summary = (source & (lag < HISTORY)).astype(h.dtype) @ p["topic"][x]
    return norm(h + norm(summary) @ p["project"]), k, v, offset, valid


def fit_tree(features):
    """Split training states at their median along the leading principal axis."""
    planes = np.empty((WIDTH, COUNT - 1))
    biases = np.empty(COUNT - 1)

    def split(x, node):
        if node >= COUNT - 1:
            return
        centered = x - x.mean(0)
        axis = np.linalg.eigh(centered.T @ centered)[1][:, -1]
        # Resolve the arbitrary sign before naming the two subtrees.
        axis *= np.sign(axis[np.abs(axis).argmax()])
        projection = x @ axis
        threshold = np.median(projection)
        mask = projection > threshold
        planes[:, node] = axis
        biases[node] = -threshold
        split(x[~mask], 2 * node + 1)
        split(x[mask], 2 * node + 2)

    split(features.astype(float), 0)
    return {"planes": planes.round(8), "thresholds": biases.round(8)}


def route(tree, h):
    tests = h @ tree["planes"] + tree["thresholds"] > 0
    node = mx.zeros(h.shape[:-1], dtype=mx.int32)
    for _ in range(LEVELS):
        yes = mx.take_along_axis(tests, node[..., None], axis=-1)[..., 0]
        node = node * 2 + 1 + yes.astype(mx.int32)
    return node - COUNT + 1


def expert_layer(p, h, ids):
    # Sort into padded batches for batched matmul. In the unlikely event of
    # overflow, leave excess positions to the shared attention branch.
    n = ids.size
    capacity = 3 * n // COUNT
    ids = ids.reshape(-1)
    order = mx.argsort(ids)
    counts = mx.sum(ids[:, None] == mx.arange(COUNT), axis=0)
    start = mx.cumsum(counts) - counts
    rows = start[:, None] + mx.arange(capacity)
    gather = order[mx.minimum(rows, n - 1)]
    data = h.reshape(-1, WIDTH)[gather]
    result = mx.maximum(0, data @ p["expand"]) @ p["contract"]
    offset = mx.argsort(order).astype(mx.int32) - start[ids]
    indices = ids * capacity + mx.minimum(offset, capacity - 1)
    y = result.reshape(-1, WIDTH)[indices] * (offset < capacity)[:, None]
    return y.reshape(h.shape), mx.sum(offset >= capacity)


def loss(p, base, tree, batch):
    x, y = batch[:, :-1], batch[:, 1:]
    h, k, v, offset, mask = frozen(base, x)
    b, t = x.shape
    q = (h @ p["q2"]).reshape(b, t, HEADS, DEPTH).transpose(0, 2, 1, 3)
    scores = (q @ k.swapaxes(-1, -2)) * DEPTH**-0.5 + p["pos2"][:, offset]
    a = mx.softmax(mx.where(mask[:, None], scores, -1e5), axis=-1)
    u = h + (a @ v).transpose(0, 2, 1, 3).reshape(b, t, -1) @ p["o2"]
    z, dropped = expert_layer(p, norm(u), route(tree, h))
    logits = (u + z) @ base["read"] + base["bias"]
    index = mx.arange(t)
    hits = x[:, None, :] == mx.arange(3, VOCAB)[None, :, None]
    last = mx.cummax(mx.where(hits, index, -HISTORY), axis=-1)
    boundary = mx.cummax(mx.where(x == PAD, index, -HISTORY), axis=1)
    age = mx.where(last > boundary[:, None, :], index - last, HISTORY).swapaxes(1, 2)
    boost = 1 + mx.tanh(mx.sum(h * base["gate"], axis=-1, keepdims=True))
    recall = (age < CONTEXT) * base["recall"] + ((age >= CONTEXT) & (age < HISTORY)) * base[
        "distant"
    ]
    change = recall * boost + (age < 4) * base["recent"]
    logits = mx.concatenate((logits[:, :, :3], logits[:, :, 3:] + change), axis=-1)
    valid = (x != PAD) & (y != PAD) & (y != UNKNOWN)
    ce = nn.losses.cross_entropy(logits, y)
    return mx.sum(ce * valid) / mx.sum(valid), dropped


def save(p, tree, path):
    params = {k: np.asarray(v) for k, v in p.items()}
    weights = checkpoint.encode({k: v for k, v in params.items() if v.ndim != 3})
    for key in ("expand", "contract"):
        for j, value in enumerate(params[key]):
            weights.update(checkpoint.encode({f"{key}{j}": value}))
    for key, value in tree.items():
        weights[key] = {"values": value.tolist()}
    path.write_text(
        json.dumps(
            {
                "base": sha256(objects.MODEL.read_bytes()).hexdigest(),
                "weights": weights,
            },
            separators=(",", ":"),
        )
        + "\n"
    )


def train(ids, steps, path, interval=0):
    rng = np.random.default_rng(SEED)
    mx.random.seed(SEED)
    base = {
        k: mx.array(v, dtype=mx.float32)
        for k, v in checkpoint.decode(memory.load()["weights"]).items()
    }
    data = mx.array(ids.astype(np.int32))

    def starts(n):
        return mx.array(rng.integers(0, len(ids) - LENGTH, n, dtype=np.int32))

    def get_batch(start):
        return data[start[:, None] + mx.arange(LENGTH + 1)]

    p = {
        "expand": mx.random.normal((COUNT, WIDTH, UNITS)) * 0.065,
        "contract": mx.zeros((COUNT, UNITS, WIDTH)),
        "q2": mx.random.normal((WIDTH, HEADS * DEPTH)) * 0.055,
        "o2": mx.zeros((HEADS * DEPTH, WIDTH)),
        "pos2": -mx.array([0.0, 0.04, 0.14, 0.45])[:, None] * mx.arange(WINDOWS[1]),
    }
    features = []
    for _ in range(32):
        seq = get_batch(starts(BATCH))[:, :-1]
        h = frozen(base, seq)[0]
        features.append(np.array(h).reshape(-1, WIDTH))
    tree = fit_tree(np.concatenate(features))
    router = {k: mx.array(v, dtype=mx.float32) for k, v in tree.items()}
    opt = optim.AdamW(learning_rate=0.001, betas=[0.9, 0.98], weight_decay=0.05)
    opt.init(p)
    grad = mx.value_and_grad(loss)
    mx.eval(p, opt.state, router, base, data)

    @mx.compile
    def step(p, state, start, rate):
        opt.state = state
        opt.learning_rate = rate
        (value, dropped), g = grad(p, base, router, get_batch(start))
        return opt.apply_gradients(g, p), opt.state, value, dropped

    state = opt.state
    started = time.monotonic()
    print(
        f"{len(ids):,} training IDs. {sum(v.size for v in p.values()) + sum(v.size for v in tree.values()):,} new parameters.",
        flush=True,
    )
    skipped = 0
    running = []
    for i in range(1, steps + 1):
        rate = 0.002 * min(1.0, i / 250, 0.05 + (steps - i) / (0.63 * steps))
        p, state, value, dropped = step(p, state, starts(BATCH), mx.array(rate))
        mx.eval(p, state, value, dropped)
        skipped += dropped.item()
        running.append(value.item())
        if i in (1, 10, 50) or i % 250 == 0 or i == steps:
            print(
                f"{i:5d} loss {np.mean(running):.4f}, skipped {skipped}, {time.monotonic() - started:.1f}s",
                flush=True,
            )
            running = []
        if interval and i % interval == 0:
            save(p, tree, path.with_suffix(f".{i}.json"))
    save(p, tree, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus")
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--out", type=Path, default=MODEL)
    parser.add_argument("--interval", type=int, default=0)
    args = parser.parse_args()
    head, _ = corpus(args.corpus)
    train(tokens(head, memory.load()["words"]), args.steps, args.out, args.interval)
