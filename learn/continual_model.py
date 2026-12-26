"""NumPy reference for continuing the character GPT from a previous lesson."""

from dataclasses import dataclass

import numpy as np

from learn import char_model as model

LINE = 16
STEPS = 24
COMPACT_STEPS = 16
BETA1 = 0.6
FIRST_RATE = 0.05
RATE = 0.055
SEED = 11


@dataclass(frozen=True)
class State:
    weights: np.ndarray
    recent: tuple[str, ...] = ()
    lessons: int = 0


def initial():
    return State(model.initial(SEED))


def batch(weights, lines):
    """Each sentence starts at position zero. Average over actual targets."""
    size = sum(len(line) - 1 for line in lines)
    loss, grad = 0.0, np.zeros_like(weights)
    for line in lines:
        value, derivative = model.gradients(weights, line, skip_first=True)
        loss += (len(line) - 1) * value
        grad += (len(line) - 1) * derivative
    return loss / size, grad / size


def teach(state, text, practice=True, *, steps=STEPS):
    """Carry all weights but restart Adam's two moments and bias corrections."""
    if not 2 <= len(text) <= LINE:
        raise ValueError(f"Expected 2 to {LINE} characters")
    model.encode(text)
    recent = (text.lower(), *state.recent[:2])
    lines = recent if practice else recent[:1]
    rate = RATE if state.lessons else FIRST_RATE
    weights = state.weights
    m, v = np.zeros_like(weights), np.zeros_like(weights)
    for step in range(1, steps + 1):
        _, g = batch(weights, lines)
        m = BETA1 * m + (1 - BETA1) * g
        v = 0.999 * v + 0.001 * g * g
        weights = weights - rate * (m / (1 - BETA1**step)) / (
            np.sqrt(v / (1 - 0.999**step)) + 1e-8
        )
    return State(weights, recent, state.lessons + 1)
