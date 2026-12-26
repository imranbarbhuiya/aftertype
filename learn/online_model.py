"""NumPy reference for learning one association at a time without replay."""

import numpy as np

from learn.char_model import ALPHABET, encode

D = 22
CAPACITY = 12
RIDGE = 0.006
KNOWN = 0.012
NOVEL = 0.35
WIDTH = 8
FEATURES = np.random.default_rng(27164).uniform(-np.pi, np.pi, (D, WIDTH + 1))


def initial():
    """Return the inverse covariance scaled by RIDGE, readout and key count."""
    return np.eye(D), np.zeros((WIDTH, D)), 0


def padded(text):
    """Right-pad with zero so all the character positions line up."""
    if not 1 <= len(text) <= WIDTH:
        raise ValueError(f"Expected 1 to {WIDTH} characters")
    return np.array(encode(text) + [0] * (WIDTH - len(text)))


def hidden(key):
    return np.sin(FEATURES[:, :-1] @ padded(key) + FEATURES[:, -1])


def train(state, key, value):
    """Return a new state, or leave it unchanged for uncertain or excess keys."""
    s, weights, count = state
    h = hidden(key)
    target = padded(value) / len(ALPHABET)
    z = s @ h
    q = h @ z
    if q >= NOVEL and count < CAPACITY:
        # Sherman-Morrison update. Previously seen directions have less
        # influence on the new write. A correction reuses this geometry.
        s = s - np.outer(z, z) / (RIDGE + q)
        count += 1
    elif not (count and 0 < q < KNOWN):
        return state
    # Scale the update to fit this target exactly before storage rounding.
    weights = weights + np.outer(target - weights @ h, z / q)
    return s, weights, count


def predict(state, key):
    """Read only keys whose hidden vector lies close to the learned subspace."""
    s, weights, count = state
    h = hidden(key)
    if not count or h @ (s @ h) >= KNOWN:
        return None
    ids = np.clip(np.floor(len(ALPHABET) * (weights @ h) + 0.5), 0, len(ALPHABET))
    return "".join(ALPHABET[int(i) - 1] for i in ids if i)
