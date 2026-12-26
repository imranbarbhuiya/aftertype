"""NumPy reference for a character decoder trained on a single short text."""

from string import ascii_lowercase

import numpy as np

ALPHABET = ascii_lowercase + " .,'!"
WIDTH = 8
HIDDEN = 16
CONTEXT = 8
MAX_TEXT = 48
EPS = 1e-5
# E, Q, K, V, O, relative keys (oldest first), MLP up and down, output.
SHAPES = (
    (len(ALPHABET) + 1, WIDTH),
    (WIDTH, WIDTH),
    (WIDTH, WIDTH),
    (WIDTH, WIDTH),
    (WIDTH, WIDTH),
    (CONTEXT, WIDTH),
    (WIDTH, HIDDEN),
    (HIDDEN, WIDTH),
    (WIDTH, len(ALPHABET)),
)
OFFSETS = np.cumsum([0] + [m * n for m, n in SHAPES])


def initial(seed):
    """Draw the flat starting vector in the order used by the stylesheet."""
    rng = np.random.default_rng(seed)
    return np.concatenate(
        [
            rng.standard_normal(m * n) / np.sqrt(WIDTH if i in (0, 5) else m)
            for i, (m, n) in enumerate(SHAPES)
        ]
    )


def encode(text):
    """IDs 1 through 31 are printable. Zero is reserved for left padding."""
    if not text.isascii():
        raise ValueError("Expected ASCII characters")
    return [ALPHABET.index(c) + 1 for c in text.lower()]


def examples(text):
    """Predict each character from its strict prefix, including the first."""
    if not 1 <= len(text) <= MAX_TEXT:
        raise ValueError(f"Expected 1 to {MAX_TEXT} training characters")
    tokens = np.array(encode(text))
    padded = np.pad(tokens[:-1], (CONTEXT, 0))
    rows = np.lib.stride_tricks.sliding_window_view(padded, CONTEXT)
    return rows, tokens - 1


def _matrices(weights):
    weights = np.asarray(weights, dtype=float)
    if weights.shape != (OFFSETS[-1],):
        raise ValueError(f"Expected {OFFSETS[-1]} weights")
    return tuple(
        weights[start : start + m * n].reshape(m, n)
        for start, (m, n) in zip(OFFSETS[:-1], SHAPES, strict=True)
    )


def _rms(x):
    return np.sqrt((x * x).mean(axis=-1, keepdims=True) + EPS)


def _rms_backward(x, grad):
    scale = _rms(x)
    normalized = x / scale
    projection = (grad * normalized).mean(axis=-1, keepdims=True)
    return (grad - normalized * projection) / scale


def _softmax(logits):
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _predict(matrices, rows):
    embed, query, key, value, out, relative, up, down, lm = matrices
    e = embed[rows]
    x = e / _rms(e)
    q = x[:, -1] @ query
    k = x @ key + relative
    v = x @ value
    attention = _softmax((k * q[:, None, :]).sum(axis=-1) / np.sqrt(WIDTH))
    pooled = (attention[:, :, None] * v).sum(axis=1)
    h = e[:, -1] + pooled @ out
    hidden = (h / _rms(h)) @ up
    sigmoid = np.exp(-np.logaddexp(0, -hidden))
    y = h + (hidden * sigmoid) @ down
    logits = (y / _rms(y)) @ lm
    cache = e, x, q, k, v, pooled, h, hidden, sigmoid, y, logits
    return _softmax(logits), attention, cache


def forward(weights, rows):
    """Rows are eight character IDs each. Column j predicts character ID j+1."""
    rows = np.asarray(rows)
    if rows.ndim != 2 or rows.shape[1] != CONTEXT:
        raise ValueError(f"Expected {CONTEXT} character IDs per row")
    if rows.dtype.kind not in "iu" or np.any((rows < 0) | (rows > len(ALPHABET))):
        raise ValueError("Unknown character ID")
    p, attention, _ = _predict(_matrices(weights), rows)
    return p, attention


def gradients(weights, text, *, skip_first=False):
    """Return mean cross-entropy and gradients of the entire causal batch."""
    rows, targets = examples(text)
    if skip_first:
        if len(text) < 2:
            raise ValueError("Need a context character and at least one target")
        rows, targets = rows[1:], targets[1:]
    matrices = _matrices(weights)
    embed, query, key, value, out, _, up, down, lm = matrices
    p, attention, cache = _predict(matrices, rows)
    e, x, q, k, v, pooled, h, hidden, sigmoid, y, logits = cache
    chosen = np.arange(len(rows)), targets
    loss = np.logaddexp.reduce(logits - logits[chosen][:, None], axis=1).mean()
    p[chosen] -= 1
    d_logits = p / len(rows)
    d_lm = (y / _rms(y)).T @ d_logits
    d_y = _rms_backward(y, d_logits @ lm.T)

    d_down = (hidden * sigmoid).T @ d_y
    d_hidden = (d_y @ down.T) * sigmoid * (1 + hidden * (1 - sigmoid))
    d_up = (h / _rms(h)).T @ d_hidden
    d_h = d_y + _rms_backward(h, d_hidden @ up.T)
    d_out = pooled.T @ d_h
    d_pooled = d_h @ out.T

    d_v = d_pooled[:, None, :] * attention[:, :, None]
    d_attention = (d_pooled[:, None, :] * v).sum(axis=-1)
    centered = d_attention - (d_attention * attention).sum(axis=1, keepdims=True)
    d_scores = centered * attention / np.sqrt(WIDTH)
    d_q = (k * d_scores[:, :, None]).sum(axis=1)
    d_k = q[:, None, :] * d_scores[:, :, None]
    d_relative = d_k.sum(axis=0)
    d_query = x[:, -1].T @ d_q
    inputs = x.reshape(-1, WIDTH).T
    d_key = inputs @ d_k.reshape(-1, WIDTH)
    d_value = inputs @ d_v.reshape(-1, WIDTH)
    d_x = d_k @ key.T + d_v @ value.T
    d_x[:, -1] += d_q @ query.T

    # Repeated characters and padding share embeddings across all windows.
    d_e = _rms_backward(e, d_x)
    d_e[:, -1] += d_h
    d_embed = np.zeros_like(embed)
    np.add.at(d_embed, rows, d_e)
    grads = d_embed, d_query, d_key, d_value, d_out, d_relative, d_up, d_down, d_lm
    return float(loss), np.concatenate([g.ravel() for g in grads])


def train(seed, text, steps=32, rate=0.055):
    """Train with full-batch Adam and keep every step, including initialization."""
    if steps < 0 or rate < 0 or not np.isfinite(rate):
        raise ValueError("Invalid step count or learning rate")
    if steps == 0:
        examples(text)
    weights = initial(seed)
    history = [weights]
    m = np.zeros_like(weights)
    v = np.zeros_like(weights)
    for t in range(1, steps + 1):
        _, g = gradients(weights, text)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g**2
        step = rate * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
        weights = weights - step
        history.append(weights)
    return history


def generate(weights, prompt, length=24, temperature=0, seed=27164):
    """Generate just the new characters using greedy or seeded min-p decoding."""
    if (
        len(prompt) > CONTEXT
        or length < 0
        or temperature < 0
        or not np.isfinite(temperature)
    ):
        raise ValueError("Invalid generation settings")
    ids = [0] * CONTEXT + encode(prompt)
    output = []
    for _ in range(length):
        probabilities, _ = forward(weights, [ids[-CONTEXT:]])
        p = probabilities[0]
        if temperature == 0:
            i = int(p.argmax())
        else:
            seed = (seed * 251) % 65521
            top = p.max()
            mass = np.where(p > top * 0.05, (p / top) ** (1 / temperature), 0)
            cdf = mass.cumsum()
            i = int(cdf.searchsorted(seed / 65521 * cdf[-1], side="right"))
        output.append(ALPHABET[i])
        ids.append(i + 1)
    return "".join(output)
