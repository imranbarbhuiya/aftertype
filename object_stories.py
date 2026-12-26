# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""NumPy reference for learned writes and two-way reads of the object memory."""

from functools import lru_cache

import numpy as np

import association_stories
from memory_stories import tokenize
from story import VOCAB, association
from story.objects import FRAME, ITEM, PERSON, TAGS, load, tags

__all__ = ["load", "predict", "tokenize"]


@lru_cache(maxsize=1)
def table():
    return np.array(tags(association.load()["words"]), dtype=np.int16)


def hidden(p, seq, prefix, output=None):
    """A causal finite impulse response filter over word classes, then ReLU."""
    matrices = p[prefix + "Filter"].reshape(FRAME, TAGS, -1)
    h = matrices[np.arange(FRAME), seq].sum(1) + p[prefix + "Bias"]
    if output is not None:
        h += output @ p["askProject"]
    return np.maximum(0, h)


def latest(seq, tokens, tag):
    hit = seq == tag
    return np.where(
        hit.any(1), tokens[np.arange(len(tokens)), FRAME - 1 - hit[:, ::-1].argmax(1)], 0
    )


def state(p, x):
    """Replay complete frames only, with one token of delay for the CSS write.

    A key may be written many times. Keep the last accepted write for that
    object, even if a different object changed hands more recently.
    """
    n = len(x)
    frames = np.lib.stride_tricks.sliding_window_view(x, FRAME, axis=1)
    roles = table()[x]
    end = roles[:, FRAME - 1 : -1]
    row, t = np.nonzero((end == PERSON) | (end == ITEM))
    tokens = frames[row, t]
    seq = table()[tokens]
    person = latest(seq, tokens, PERSON)
    item = latest(seq, tokens, ITEM)
    eligible = (person != 0) & (item != 0)
    row, t, person, item, seq = (v[eligible] for v in (row, t, person, item, seq))
    score = hidden(p, seq, "write") @ p["writeOut"] + p["writeBase"][0]
    ok = score > 0
    last = np.full((n, VOCAB), -1, dtype=np.int32)
    np.maximum.at(last, (row[ok], item[ok]), np.flatnonzero(ok))
    owners = np.where(last < 0, 0, np.append(person, 0)[last])
    return owners


def read_targets(p, x):
    """The same table supports asking for an owner and asking for their object."""
    owners = state(p, x)
    words = x[:, -FRAME:]
    query = table()[words]
    who = latest(query, words, PERSON)
    what = latest(query, words, ITEM)
    key = owners[np.arange(len(x)), what]
    asks = np.flatnonzero(key)
    row, item = np.nonzero((owners == who[:, None]) & (who[:, None] > 0))
    return query, np.r_[asks, row], np.r_[key[asks], item], np.repeat([0, 1], [len(asks), len(row)])


def read_scores(p, query, output):
    inputs = hidden(p, query, "ask", output)
    return inputs @ p["askOut"] + p["askBase"]


def adjust(scores, p, output, x):
    query, row, word, side = read_targets(p, x)
    # Each prefix can request at most one owner, but several owned items.
    owner = np.zeros(len(x), dtype=int)
    owner_gain = np.zeros(len(x))
    if len(row):
        gains = np.clip(read_scores(p, query, output)[row, side], 0, 24)
        scores[row, word] += gains
        asking = side == 0
        owner[row[asking]] = word[asking]
        owner_gain[row[asking]] = gains[asking]
    return owner, owner_gain


def predict(p, words, prompt, rank=None, heads=None, *, updates=True, **options):
    if not updates:
        p = {k: v for k, v in p.items() if not k.startswith(("write", "ask"))}
    return association_stories.predict(p, words, prompt, rank, heads, **options)
