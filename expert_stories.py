"""NumPy reference for the second read of the key/value cache and sparse routing."""

import numpy as np

import deep_stories
from object_stories import predict, tokenize
from story import PAD
from story.depth import CONTEXT, DEPTH, HEADS, WINDOWS
from story.experts import COUNT, LEVELS, load
from train import softmax

__all__ = ["analyze", "load", "predict", "tokenize"]


def route(p, output):
    """A node owns a learned separating plane. Its right child takes positive scores."""
    decisions = output @ p["planes"] + p["thresholds"] > 0
    node = np.zeros(len(output), dtype=int)
    for _ in range(LEVELS):
        node = 2 * node + 1 + decisions[np.arange(len(node)), node]
    return node - COUNT + 1


def refine(p, output, low, recent):
    """Revisit the previous block's keys and values with a memory-aware query."""
    span = WINDOWS[1]
    n = len(output)
    keys = deep_stories.norm(low[:, -span:])
    q = (output @ p["q2"]).reshape(n, HEADS, 1, DEPTH)
    k, v = [
        (keys @ p[key]).reshape(n, span, HEADS, DEPTH).transpose(0, 2, 1, 3) for key in ("k1", "v1")
    ]
    scores = (q @ k.swapaxes(-1, -2))[:, :, 0] / np.sqrt(DEPTH)
    scores += p["pos2"][:, ::-1]
    attention = softmax(np.where(recent[:, None, -span:] != PAD, scores, -1e5), -1)
    values = (attention[:, :, None] @ v).reshape(n, -1)
    y = output + values @ p["o2"]
    features = deep_stories.norm(y)
    selected = route(p, output)
    for index in np.unique(selected):
        group = selected == index
        hidden = np.maximum(0, features[group] @ p[f"expand{index}"])
        y[group] += hidden @ p[f"contract{index}"]
    return y, attention.transpose(0, 2, 1), selected


def analyze(p, x, heads=None):
    recent = x[:, -CONTEXT:]
    low, local = deep_stories.block(p, p["embed"][recent], recent, 0)
    high, upper = deep_stories.block(p, low, recent, 1, heads, last_only=True)
    output = deep_stories.summarize(p, high[:, 0], x)
    refined, weights, selected = refine(p, output, low, recent)
    probs = deep_stories.readout(p, output, x, refined=refined)
    return probs, upper, local, weights, selected
