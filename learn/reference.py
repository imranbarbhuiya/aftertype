"""NumPy reference for the single-head next-token model trained by the page."""

import numpy as np

WORDS = ("Mia", "Ben", "Tom", "Lily", "Sam", "Ava", "Max", "Zoe", "dax", "wug")
WIDTH = 8
# Token and position embeddings, query, key, value and output, all row-major.
SHAPES = ((10, 8), (3, 8), (8, 8), (8, 8), (8, 8), (8, 10))
OFFSETS = np.cumsum([0] + [m * n for m, n in SHAPES])

TRAIN = np.array(
    [(i, (i + j) % 8, op) for i in range(8) for j in (1, 2) for op in (8, 9)]
)
# Offsets 6 and 7 also occur in training if you reverse the two names.
TEST = np.array(
    [
        (i, j, op)
        for i in range(8)
        for j in range(8)
        if 3 <= abs(i - j) <= 5
        for op in (8, 9)
    ]
)


def initial(seed):
    """Draw the same untrained weights used to initialize CSS."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal(OFFSETS[-1]) / np.sqrt(WIDTH)


def labels(reverse=False):
    """Default answers, in the same order as the editable training rows."""
    return TRAIN[np.arange(len(TRAIN)), (TRAIN[:, 2] - 8) ^ int(reverse)]


def _matrices(weights):
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (OFFSETS[-1],):
        raise ValueError(f"Expected {OFFSETS[-1]} weights")
    return tuple(
        weights[start : start + m * n].reshape(m, n)
        for start, (m, n) in zip(OFFSETS[:-1], SHAPES, strict=True)
    )


def _softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _predict(matrices, rows):
    embed, position, query, key, value, output = matrices
    x = embed[rows] + position
    # Only the last position needs a prediction. It can see all three tokens.
    q = x[:, 2] @ query
    k = x @ key
    v = x @ value
    scores = (q[:, None, :] * k).sum(axis=-1) / np.sqrt(WIDTH)
    attn = _softmax(scores)
    pooled = (attn[:, :, None] * v).sum(axis=1)
    logits = pooled @ output
    return _softmax(logits), attn, (x, q, k, v, pooled, logits)


def forward(weights, rows):
    """Return all ten next-token probabilities and three attention weights per row."""
    rows = np.asarray(rows)
    if rows.ndim != 2 or rows.shape[1] != 3:
        raise ValueError("Expected one triple of token IDs per row")
    if rows.dtype.kind not in "iu" or np.any((rows < 0) | (rows >= len(WORDS))):
        raise ValueError("Expected token IDs from 0 to 9")
    p, attn, _ = _predict(_matrices(weights), rows)
    return p, attn


def gradients(weights, targets):
    """Compute mean cross-entropy and its gradient over all 32 training examples."""
    targets = np.asarray(targets)
    if (
        targets.shape != (len(TRAIN),)
        or targets.dtype.kind not in "iu"
        or np.any((targets < 0) | (targets >= 8))
    ):
        raise ValueError("Expected one name ID from 0 to 7 per training row")

    matrices = _matrices(weights)
    embed, _, query, key, value, output = matrices
    p, attn, (x, q, k, v, pooled, logits) = _predict(matrices, TRAIN)
    # Work in logit space so even a target probability rounded to zero is safe.
    chosen = np.arange(len(TRAIN)), targets
    loss = np.logaddexp.reduce(logits - logits[chosen][:, None], axis=1).mean()
    p[chosen] -= 1
    d_logits = p / len(TRAIN)
    d_output = pooled.T @ d_logits
    d_pooled = d_logits @ output.T

    d_v = d_pooled[:, None, :] * attn[:, :, None]
    d_attn = (d_pooled[:, None, :] * v).sum(axis=-1)
    centered = d_attn - (d_attn * attn).sum(axis=1, keepdims=True)
    d_dot = centered * attn / np.sqrt(WIDTH)
    d_q = (k * d_dot[:, :, None]).sum(axis=1)
    d_k = q[:, None, :] * d_dot[:, :, None]

    d_query = x[:, 2].T @ d_q
    inputs = x.reshape(-1, WIDTH).T
    d_key = inputs @ d_k.reshape(-1, WIDTH)
    d_value = inputs @ d_v.reshape(-1, WIDTH)
    d_x = d_k @ key.T + d_v @ value.T
    d_x[:, 2] += d_q @ query.T
    # A token can appear in many rows and in different positions.
    d_embed = np.zeros_like(embed)
    np.add.at(d_embed, TRAIN, d_x)
    grads = d_embed, d_x.sum(axis=0), d_query, d_key, d_value, d_output
    return float(loss), np.concatenate([g.ravel() for g in grads])


def train(seed, targets, steps=32, rate=0.055):
    """Return weights at initialization and after each full-batch Adam update."""
    if steps < 0 or rate < 0 or not np.isfinite(rate):
        raise ValueError("Invalid step count or learning rate")
    weights = initial(seed)
    history = [weights]
    m = np.zeros_like(weights)
    v = np.zeros_like(weights)
    for t in range(1, steps + 1):
        _, g = gradients(weights, targets)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g**2
        step = rate * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
        weights = weights - step
        history.append(weights)
    return history
