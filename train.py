# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Train a four-letter, single-block causal attention model and save its parameters."""

from pathlib import Path
from hashlib import sha256
from string import ascii_lowercase
from urllib.request import urlopen
import json
import numpy as np

ALPHABET = "." + ascii_lowercase  # zero is left padding on input and stop on output
V, T, H, D, F = 27, 4, 4, 8, 128
C = H * D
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
            sequence = [0]*T + tokenize(word) + [0]
            for pos in range(len(word)+1):
                x.append(sequence[pos:pos+T+1])
                mass.append(count**0.65)
        w = np.array(mass)
        return np.array(x, dtype=np.int32), w/w.sum()
    return windows(words[:24000]), windows(words[24000:])


def initialize(rng):
    def rand(*shape, sd=0.4):
        return rng.normal(0, sd, shape).astype("f")
    return dict(q=rand(V,H,D), k=rand(V,H,D), v=rand(V,H,D),
                pos=rand(T,H,sd=0.9), skip=rand(V,C),
                up=rand(C,F,sd=(2/C)**0.5), bias=np.zeros(F,"f"),
                down=rand(F,V,sd=F**-0.5), out=np.zeros(V,"f"),
                direct=rand(C,V,sd=C**-0.5))


def softmax(x, axis):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def forward(p, tokens, target=None):
    # Compute only the last query. All four keys are in its causal past or present.
    last = tokens[:, -1]
    q, k, v = p["q"][last], p["k"][tokens], p["v"][tokens]
    score = np.einsum("bthd,bhd->bth", k, q) * D**-0.5 + p["pos"]
    a = softmax(score, 1)
    x = np.einsum("bth,bthd->bhd", a, v).reshape(-1,C) + p["skip"][last]
    h = np.maximum(0, x @ p["up"] + p["bias"])
    y = softmax(h @ p["down"] + p["out"] + x @ p["direct"], 1)
    if target is None:
        return y, a
    # Cross-entropy gradient, back through ReLU, residual, and attention.
    g = {}
    dy = y.copy()
    dy[np.arange(len(last)),target] -= 1
    dy /= len(last)
    g["down"], g["out"], g["direct"] = h.T @ dy, dy.sum(0), x.T @ dy
    dh = (dy @ p["down"].T) * (h > 0)
    g["up"], g["bias"] = x.T @ dh, dh.sum(0)
    dx = dh @ p["up"].T + dy @ p["direct"].T
    dxh = dx.reshape(-1,H,D)
    da = np.einsum("bhd,bthd->bth", dxh, v)
    ds = a * (da - (a * da).sum(axis=1, keepdims=True))
    g["pos"] = ds.sum(0)
    ds *= D**-0.5

    def collect(name, ids, deriv):
        grad = np.zeros_like(p[name])
        np.add.at(grad, ids, deriv)
        g[name] = grad
    collect("skip", last, dx)
    collect("v", tokens, np.einsum("bth,bhd->bthd", a,dxh))
    collect("q", last, np.einsum("bth,bthd->bhd", ds,k))
    collect("k", tokens, np.einsum("bth,bhd->bthd", ds,q))
    return g


def train(steps=16000):
    (train_x, mass), (test_x, _) = data()
    print(f"{len(train_x)} train, {len(test_x)} test windows")
    rng = np.random.default_rng(SEED)
    p = initialize(rng)
    m, v = ({n:np.zeros_like(w) for n,w in p.items()} for _ in range(2))
    print(sum(w.size for w in p.values()), "parameters")
    sampling = np.cumsum(mass)
    for i in range(1,steps+1):
        batch = train_x[sampling.searchsorted(rng.random(384))]
        grads = forward(p, batch[:,:T], batch[:,T])
        lr = 0.008 * min(1, (steps-i)/3500 + 0.1)
        for name, w in p.items():
            g = grads[name]
            m[name] = 0.9*m[name] + 0.1*g
            v[name] = 0.99*v[name] + 0.01*g*g
            w -= lr * (m[name] / (1 - 0.9**i)) / (np.sqrt(v[name]/(1 - 0.99**i)) + 1e-8)
        if i % 1000 == 0 or i == steps:
            probs, _ = forward(p, test_x[:,:T])
            acc = (probs.argmax(1)==test_x[:,T]).mean()
            loss = -np.log(probs[np.arange(len(test_x)),test_x[:,T]]).mean()
            print(f"{i}: held-out accuracy {acc:.3%}, nats {loss:.4f}", flush=True)
    # Always use the final iteration. The held-out words do not guide optimization.
    params = {n:w.astype(float).round(6).tolist() for n,w in p.items()}
    Path("weights.json").write_text(json.dumps(params, separators=(',',':'))+'\n')
    return p


if __name__ == "__main__":
    train()
