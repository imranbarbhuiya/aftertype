# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Learned writes, chronological replay and a bounded next-token adjustment."""

from functools import lru_cache
from itertools import pairwise
from typing import NamedTuple

import numpy as np

import role_stories
from role_stories import tokenize
from story import events, roles
from story.events import (
    ACTOR,
    CAPACITY,
    CURRENT,
    FIRST_ACTOR,
    GIVE,
    INITIAL,
    IT,
    ITEM,
    MAX_GAIN,
    MAX_LEAD,
    OBTAIN,
    PASS,
    PERSON,
    PREVIOUS,
    RECEIVER,
    RETURN,
    SCALE,
    SHOW,
    SPAN,
    TAKE,
    VERB,
    load,
    tags,
)

__all__ = ["load", "predict", "tokenize"]


class Frame(NamedTuple):
    operation: int
    actor: int
    other: int
    item: int
    verb: int


class Event(NamedTuple):
    item: int
    actor: int
    other: int
    verb: int
    holder: int
    previous: int


@lru_cache(maxsize=1)
def vocabulary():
    return np.array(tags(roles.load()["words"]), dtype=int)


def classify(p, classes, write, *, spec=events, prefix="event"):
    """Sum class vectors inside a clause and add the final tag or a boundary."""
    allowed = spec.WRITE if write else spec.READ
    final = 0 if write else classes[:, -1]
    h = (
        p[prefix + "In"][classes].sum(1)
        + p[prefix + "In"][spec.TAGS + final]
        + p[prefix + "Bias"]
    )
    before = np.maximum.accumulate(classes >= spec.VERB, axis=1) == 0
    h += (
        np.any((classes == spec.PERSON) & before, axis=1)[:, None]
        * p[prefix + "In"][-1]
    )
    logits = np.maximum(0, h) @ p[prefix + "Out"] + p[prefix + "Base"]
    scores = np.floor(logits[:, allowed] * SCALE + 0.5)
    if not write:
        scores[:, 0] += SCALE
    return np.asarray(allowed)[scores.argmax(1)]


def frame(tokens, classes, kind):
    actor = other = item = verb = 0
    for token, tag in zip(tokens, classes, strict=True):
        if tag == PERSON:
            if verb:
                other = token
            else:
                actor = token
        elif tag == ITEM:
            item = token
        elif tag == IT:
            item = 1
        elif tag >= VERB:
            verb = tag
    return Frame(kind, actor, other, item, verb)


def replay(frames):
    """Rebuild the inventory from just the events inside the rolling window."""
    records = []
    focus = 0
    inventory = {}
    for kind, subject, partner, item, verb in frames:
        if item == 1:
            item = focus
            if subject and kind in (PASS, SHOW, RETURN):
                # A giver's most recent still-owned item wins over a distractor.
                for e in reversed(records):
                    if inventory[e.item][0] == subject and e.holder == subject:
                        item = e.item
                        break
        if not item:
            continue
        previous, stack = inventory.get(item, (0, ()))
        actor = subject or previous
        other = partner
        holder = previous
        if kind == TAKE:
            holder = subject or partner or previous
            actor = holder
            if verb in OBTAIN and partner and subject:
                actor, other = partner, subject
        elif kind == PASS:
            holder = partner or previous
        elif kind == RETURN and stack:
            holder, other = stack[-1], stack[-1]
            stack = stack[:-1]
        if not holder and not actor:
            continue
        if kind != RETURN and holder and holder != previous:
            source = actor if actor != holder else previous
            if source:
                stack = (*stack, source)
        focus = item
        inventory[item] = (holder, stack)
        records.append(Event(item, actor, other, verb, holder, previous))
    return records


def read(records, query):
    kind, subject, partner, item, verb = query
    if not records or not item:
        return 0, []
    if item == 1:
        item = records[-1].item
    trail = []
    match = 0
    found_actor = False
    who = partner or subject
    for event in records:
        if event.item != item:
            continue
        if event.holder and event.holder != event.previous:
            trail.append(event.holder)
        # Active and reverse descriptions of the same handoff share endpoints.
        if event.verb == verb or (
            event.verb in (*OBTAIN, GIVE) and verb in (*OBTAIN, GIVE)
        ):
            if (kind == ACTOR or (kind == FIRST_ACTOR and not found_actor)) and (
                not who or who == event.other
            ):
                # An unnamed first actor still counts as the first match.
                found_actor = True
                match = event.actor
            if kind == RECEIVER and (not who or who == event.actor):
                match = event.other
    if kind == CURRENT and trail:
        match = trail[-1]
    if kind == INITIAL and trail:
        match = trail[0]
    if kind == PREVIOUS:
        for i in range(1, len(trail)):
            if not who or trail[i] == who:
                match = trail[i - 1]
    return match, trail


def trace(p, tokens):
    """A complete event needs a visible left boundary, a clause and a right boundary."""
    t = vocabulary()[tokens]
    cuts = np.flatnonzero(t == 0)
    starts = [
        (a + 1, b)
        for a, b in pairwise(cuts)
        if 1 < b - a <= SPAN + 1
        and np.any((t[a + 1 : b] == IT) | (t[a + 1 : b] == ITEM))
    ]
    frames = []
    if starts:
        rows = np.zeros((len(starts), SPAN), dtype=int)
        for j, (a, b) in enumerate(starts):
            rows[j, -(b - a) :] = t[a:b]
        for (a, b), op in zip(starts, classify(p, rows, True), strict=True):
            if op:
                frames.append(frame(tokens[a:b], t[a:b], op))
    return replay(frames[-CAPACITY:])


def retrieve(p, x):
    """Skip replay for rows without a read request, the usual case in prose."""
    t = vocabulary()[x[:, -SPAN - 1 :]]
    valid = ~np.maximum.accumulate(t[:, ::-1] == 0, axis=1)[:, ::-1]
    rows = np.flatnonzero(~valid[:, 0] & (valid & ((t == IT) | (t == ITEM))).any(1))
    answer = np.zeros(len(x), dtype=int)
    mode = np.zeros(len(x), dtype=int)
    path = np.zeros((len(x), 4), dtype=int)
    if len(rows):
        classes = np.where(valid[rows], t[rows], 0)[:, 1:]
        for j, op in enumerate(classify(p, classes, False)):
            if not op:
                continue
            i = rows[j]
            q = frame(x[i, -SPAN:], classes[j], op)
            a, trail = read(trace(p, x[i]), q)
            answer[i], mode[i] = a, op
            path[i] = ([0] * 4 + trail)[-4:]
    return answer, mode, path


def adjust(scores, answers):
    rows = np.flatnonzero(answers)
    if len(rows):
        chosen = rows, answers[rows]
        scores[chosen] = np.minimum(
            scores[chosen] + MAX_GAIN, scores[rows].max(1) + MAX_LEAD
        )


def predict(p, words, prompt, rank=None, heads=None, *, events=True, **options):
    if not events:
        p = {k: v for k, v in p.items() if not k.startswith("event")}
    return role_stories.predict(p, words, prompt, rank, heads, **options)
