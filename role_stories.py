# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""A learned pointer from a clause to earlier actors and locations."""

from functools import lru_cache

import numpy as np

import expert_stories
from expert_stories import tokenize
from story import experts
from story.roles import (
    CUT,
    MAX_GAIN,
    MAX_LEAD,
    NEGATIVE,
    OFFSETS,
    PERSON,
    PLACE,
    QUERY,
    SCALE,
    STRIDE,
    TAGS,
    codes,
    load,
)

__all__ = ["load", "predict", "tokenize"]


@lru_cache(maxsize=1)
def vocabulary():
    return np.array(codes(experts.load()["words"]), dtype=np.int32)


def align(x, mapping):
    """Find repeated keys with a candidate answer in the same earlier clause.

    Return sparse edges (row, answer position, query lag, offset index, type).
    A negative marker between cue and answer breaks the link.
    """
    width = x.shape[1]
    tag, key = np.divmod(mapping[x], STRIDE)
    stop = tag == CUT
    query = tag[:, -QUERY:][:, ::-1]
    valid = ~np.maximum.accumulate(query == CUT, axis=1)
    query = np.where(valid, query, 0)
    recent = np.where(valid, key[:, -QUERY:][:, ::-1], -1)
    earlier = np.maximum.accumulate(stop[:, ::-1], axis=1)[:, ::-1]
    row, source, lag = np.nonzero(
        (key[:, :, None] == recent[:, None, :]) & ((key != 0) & earlier)[:, :, None]
    )
    clause = np.cumsum(stop | (tag == NEGATIVE), axis=1)
    index = source[:, None] + np.array(OFFSETS)
    target = index.clip(0, width - 1)
    kind = tag[row[:, None], target]
    event, band = np.nonzero(
        (index == target)
        & ((kind == PERSON) | (kind == PLACE))
        & (clause[row[:, None], target] == clause[row, source, None])
        & (key[row[:, None], target] != key[row, source, None])
    )
    return query, (
        row[event],
        target[event, band],
        lag[event],
        band,
        kind[event, band] - PERSON,
    )


def hidden(p, query):
    taps = p["roleInput"].reshape(QUERY, TAGS, -1)
    return np.maximum(0, taps[np.arange(QUERY), query].sum(1) + p["roleBias"])


def retrieve(p, x):
    """Score both directions. On an exact tie take the more recent answer."""
    query, edges = align(x, vocabulary())
    row, pos, lag, band, kind = edges
    n, width = x.shape
    result = np.zeros(n, dtype=int)
    if len(row):
        h = hidden(p, query)
        # Quantize read scores as in the CSS. Age occupies the low byte.
        y = np.floor((h @ p["roleOut"] + p["roleBase"]) * SCALE + 0.5).astype(int)
        y = y.reshape(n, 2, QUERY + len(OFFSETS))
        score = y[row, kind, lag] + y[row, kind, QUERY + band]
        np.maximum.at(result, row, score * 256 + 256 - (width - pos))
    gain = np.clip(result // 256, 0, MAX_GAIN * SCALE) / SCALE
    age = np.where(gain > 0, 256 - result % 256, 0)
    word = np.where(age > 0, x[np.arange(n), -age], 0)
    return word, age, gain


def adjust(scores, p, x, owner=0, owner_gain=0, *, exclude=None):
    word, _, gain = retrieve(p, x)
    # An explicit read from the mutable owner table takes precedence over
    # older mentions. If both point to the same person, use the larger boost.
    claimed = (vocabulary()[word] // STRIDE == PERSON) & (owner_gain > 0)
    credit = np.where(owner == word, np.maximum(0, gain - owner_gain), 0)
    gain = np.where(claimed, credit, gain)
    if exclude is not None:
        gain = np.where(exclude, 0, gain)
    # Limit new evidence relative to the strongest original prediction.
    rows = np.arange(len(x))
    scores[rows, word] += np.minimum(
        gain, scores.max(1) + MAX_LEAD - scores[rows, word]
    )


def predict(p, words, prompt, rank=None, heads=None, *, roles=True, **options):
    if not roles:
        p = {k: v for k, v in p.items() if not k.startswith("role")}
    return expert_stories.predict(p, words, prompt, rank, heads, **options)
