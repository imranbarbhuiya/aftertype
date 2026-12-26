# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Train an eight-letter, single-block causal attention model and save its parameters."""

from hashlib import sha256
from pathlib import Path
from string import ascii_lowercase
from urllib.request import urlopen

import numpy as np

import checkpoint

ALPHABET = "." + ascii_lowercase  # zero is left padding on input and stop on output
V, T, H, D, F = 27, 8, 4, 8, 128
C = H * D
BANKS = 3
SEED = 4366
CORPUS = "https://www.norvig.com/ngrams/count_1w.txt"
CHECKSUM = "51df159fd3de12b20e403c108f526e96dbd723d9cabdd5f17955cdc16059e690"


def tokenize(text):
    return [ALPHABET.index(ch) for ch in text.lower()]


def data():
    source = Path("count_1w.txt")
    raw = source.read_bytes() if source.is_file() else urlopen(CORPUS, timeout=60).read()
    if sha256(raw).hexdigest() != CHECKSUM:
        raise ValueError("Unexpected corpus. Check the file before training.")
    words = []
    for line in raw.decode().splitlines():
        w, count = line.split()
        if w.isascii() and w.isalpha() and len(w) >= 3:
            words.append((w, int(count)))
        if len(words) == 25000:
            break
    np.random.default_rng(SEED).shuffle(words)

    def windows(items):
        x, mass = [], []
        for word, count in items:
            sequence = [0] * T + tokenize(word) + [0]
            for pos in range(len(word) + 1):
                x.append(sequence[pos : pos + T + 1])
                mass.append(count**0.30)
        w = np.array(mass)
        return np.array(x, dtype=np.int32), w / w.sum()

    return windows(words[:24000]), windows(words[24000:])


def initialize(rng, vocab=V, hidden=F, depth=D, rows=(V * V,) * BANKS):
    channels = H * depth

    def rand(*shape, sd=0.4):
        return rng.normal(0, sd, shape).astype("f")

    params = {
        "q": rand(vocab, H, depth),
        "k": rand(vocab, H, depth),
        "v": rand(vocab, H, depth),
        "pos": rand(T, H, sd=0.9),
        "skip": rand(vocab, channels),
        "up": rand(channels, hidden, sd=(2 / channels) ** 0.5),
        "bias": np.zeros(hidden, "f"),
        "down": rand(hidden, vocab, sd=hidden**-0.5),
        "out": np.zeros(vocab, "f"),
        "direct": rand(channels, vocab, sd=channels**-0.5),
    }

    for i, size in enumerate(rows):
        params[f"pair{i}"] = np.zeros((size, hidden), "f")
    return params


def softmax(x, axis):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def forward(p, tokens, target=None, rng=None, heads=None, *, suffixes=None, freeze_tables=False):
    # Compute only the last query. All keys are in its causal past or present.
    if heads is not None and target is not None:
        raise ValueError("Head masking is for inference only")
    _, heads_n, depth = p["q"].shape
    last = tokens[:, -1]
    q, k, v = p["q"][last], p["k"][tokens], p["v"][tokens]
    score = np.einsum("bthd,bhd->bth", k, q) * depth**-0.5 + p["pos"]
    a = softmax(score, 1)
    weights = a if heads is None else a * np.asarray(heads)
    x = np.einsum("bth,bthd->bhd", weights, v).reshape(len(tokens), -1) + p["skip"][last]
    pre = x @ p["up"] + p["bias"]
    pairs = suffixes
    if pairs is None:
        pairs = [tokens[:, -i - 2] * V + tokens[:, -i - 1] for i in range(BANKS)]
    for i, ids in enumerate(pairs):
        pre += p[f"pair{i}"][ids]
    h = np.maximum(0, pre)
    if target is not None:
        keep = (rng.random(h.shape, dtype=np.float32) >= 0.22).astype("f") / 0.78
        h *= keep
    logits = h @ p["down"] + p["out"] + x @ p["direct"]
    # A word contributes once per window even if it occurs multiple times.
    # The long model stores one extra coefficient per ordinary word per window.
    features = {}
    if "recall" in p:
        for key, size in (("recall", tokens.shape[1]), ("recent", 4)):
            seen = np.zeros(logits.shape, dtype=bool)
            seen[np.arange(len(last))[:, None], tokens[:, -size:]] = True
            features[key] = seen[:, 3:]
            logits[:, 3:] += features[key] * p[key]
    y = softmax(logits, 1)
    if target is None:
        return y, a
    # Cross-entropy gradient, back through ReLU, residual, and attention.
    g = {}
    dy = y.copy()
    dy[np.arange(len(last)), target] -= 1
    dy /= len(last)
    for key, feature in features.items():
        g[key] = (dy[:, 3:] * feature).sum(0)
    g["down"], g["out"], g["direct"] = h.T @ dy, dy.sum(0), x.T @ dy
    dh = (dy @ p["down"].T) * (h > 0) * keep
    g["up"], g["bias"] = x.T @ dh, dh.sum(0)
    dx = dh @ p["up"].T + dy @ p["direct"].T
    dxh = dx.reshape(-1, heads_n, depth)
    da = np.einsum("bhd,bthd->bth", dxh, v)
    ds = a * (da - (a * da).sum(axis=1, keepdims=True))
    g["pos"] = ds.sum(0)
    ds *= depth**-0.5

    def collect(name, ids, deriv):
        grad = np.zeros_like(p[name])
        np.add.at(grad, ids, deriv)
        g[name] = grad

    if not freeze_tables:
        for i, ids in enumerate(pairs):
            collect(f"pair{i}", ids, dh)
    collect("skip", last, dx)
    collect("v", tokens, np.einsum("bth,bhd->bthd", a, dxh))
    collect("q", last, np.einsum("bth,bthd->bhd", ds, k))
    collect("k", tokens, np.einsum("bth,bhd->bthd", ds, q))
    return g


def adam(p):
    m, v = ({n: np.zeros_like(w) for n, w in p.items()} for _ in range(2))

    def update(grads, lr, i):
        for name, w in p.items():
            g = grads[name]
            m[name] = 0.9 * m[name] + 0.1 * g
            v[name] = 0.99 * v[name] + 0.01 * g * g
            w -= lr * (m[name] / (1 - 0.9**i)) / (np.sqrt(v[name] / (1 - 0.99**i)) + 1e-8)

    return update


def train(steps=10000):
    (train_x, mass), (test_x, _) = data()
    print(f"{len(train_x)} train, {len(test_x)} test windows")
    rng = np.random.default_rng(SEED)
    p = initialize(rng)
    update = adam(p)
    print(sum(w.size for w in p.values()), "parameters")
    sampling = np.cumsum(mass)
    for i in range(1, steps + 1):
        batch = train_x[sampling.searchsorted(rng.random(320))]
        grads = forward(p, batch[:, :T], batch[:, T], rng=rng)
        lr = 0.006 * min(1, (steps - i) / 3500 + 0.07)
        update(grads, lr, i)
        if i % 1000 == 0 or i == steps:
            probs, _ = forward(p, test_x[:, :T])
            acc = (probs.argmax(1) == test_x[:, T]).mean()
            loss = -np.log(probs[np.arange(len(test_x)), test_x[:, T]]).mean()
            print(f"{i}: held-out accuracy {acc:.3%}, nats {loss:.4f}", flush=True)
    # Always use the final iteration. The held-out words do not guide optimization.
    checkpoint.save(p, "weights.json")
    return p


if __name__ == "__main__":
    train()
