# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Reference for retrieving locally associated words from the rolling prefix."""

from functools import lru_cache

import numpy as np

import memory_stories
from memory_stories import tokenize
from story import PERIOD, VOCAB, association, memory
from story.association import BRIDGE, DECAY, HIGH, LOW, MIN_AGE, QUERY, RADIUS, load

__all__ = ["load", "matches", "predict", "tokenize"]


def matches(x, kinds, salience):
    """Find each candidate's most recent occurrence and align its neighbors with the query.

    All rows contain prefix tokens only. Earlier phrases stop at periods.
    Allow one previous sentence when the new clause has 1–4 tokens.
    """
    n, width = x.shape
    idx = np.arange(n)
    query = x[:, -QUERY:][:, ::-1]
    t = np.arange(QUERY)
    cost = np.where((t > 0) & (t <= BRIDGE), 1, 2)
    query = np.where(np.cumsum((query == PERIOD) * cost, axis=1) < 2, query, 0)
    last = np.full((n, VOCAB), -1, dtype=np.int16)
    np.maximum.at(last, (idx[:, None], x), np.arange(width))
    rows, pos, lag = np.nonzero(
        (x[:, : width - QUERY, None] == query[:, None, :]) & (salience[query][:, None, :] > 0)
    )
    strength = salience[x[rows, pos]]
    group = np.cumsum(x == PERIOD, axis=1)
    offsets = np.r_[1 : RADIUS + 1, -1 : -RADIUS - 1 : -1]
    targets = pos[:, None] + offsets
    here = targets.clip(0, width - 1)
    ids = x[rows[:, None], here]
    events, band = np.nonzero(
        (targets >= 0)
        & (targets <= width - MIN_AGE)
        & (kinds[ids] >= 0)
        & (last[rows[:, None], ids] == targets)
        & (group[rows[:, None], here] == group[rows, pos, None])
    )
    return query, rows[events], ids[events, band], lag[events], band, strength[events]


def gates(p, output, query):
    lookup = p["linkLex"][query]
    hidden = np.maximum(
        0,
        output @ p["linkHidden"]
        + p["linkBias"]
        + (lookup * (DECAY ** np.arange(QUERY))[:, None]).sum(axis=1),
    )
    return hidden, hidden @ p["linkOut"] + p["linkBase"]


@lru_cache(maxsize=1)
def tables():
    data = memory.load()
    return np.array(association.types(data)), np.array(association.cues(data))


def adjust(scores, p, output, x):
    kinds, salience = tables()
    query, row, word, lag, band, value = matches(x, kinds, salience)
    if not len(row):
        return
    _, gate = gates(p, output, query)
    direction = kinds[word] * 2 + (band >= RADIUS)
    strength = value * p["linkKey"][query[row, lag]] * p["linkTap"][lag] * p["linkBand"][band]
    delta = np.zeros_like(scores)
    np.add.at(delta, (row, word), strength * gate[row, direction])
    scores += delta.clip(LOW, HIGH)


def predict(p, words, prompt, rank=None, heads=None, *, associations=True, memory=True, **options):
    if not associations:
        p = {k: v for k, v in p.items() if not k.startswith("link")}
    return memory_stories.predict(p, words, prompt, rank, heads, memory=memory, **options)
