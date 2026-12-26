# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Reference for the CSS location graph. Parent links move with their targets."""

from functools import lru_cache
from itertools import pairwise
from typing import NamedTuple

import numpy as np

import event_stories
from event_stories import tokenize
from story import events
from story import spatial as s
from story.spatial import load

__all__ = ["load", "predict", "tokenize"]


class Frame(NamedTuple):
    kind: int
    actor: int
    other: int
    item: int
    target: int
    site: int


@lru_cache(maxsize=1)
def vocabulary():
    return np.array(s.tags(events.load()["words"]), dtype=int)


def classify(p, classes, write):
    return event_stories.classify(p, classes, write, spec=s, prefix="space")


def frame(tokens, classes, kind):
    actor = other = item = target = site = 0
    verb = False
    for word, tag in zip(tokens, classes, strict=True):
        if tag >= s.VERB:
            verb = True
        if tag == s.PERSON:
            if verb:
                other = s.PERSON_OFFSET + word
            else:
                actor = s.PERSON_OFFSET + word
        if tag in (s.THING, s.CONTAINER, s.IT):
            target = 1 if tag == s.IT else word
            item = item or target
        elif tag == s.SITE:
            target = site = word
    return Frame(kind, actor, other, item, target, site)


def clauses(p, tokens):
    t = vocabulary()[tokens]
    starts = [
        (a + 1, b)
        for a, b in pairwise(np.flatnonzero(t == 0))
        if 1 < b - a <= events.SPAN + 1
        and np.any((t[a + 1 : b] >= s.THING) & (t[a + 1 : b] <= s.IT))
    ]
    if not starts:
        return []
    rows = np.zeros((len(starts), events.SPAN), dtype=int)
    for j, (a, b) in enumerate(starts):
        rows[j, -(b - a) :] = t[a:b]
    return [
        frame(tokens[a:b], t[a:b], kind)
        for (a, b), kind in zip(starts, classify(p, rows, True), strict=True)
        if kind
    ][-s.CAPACITY :]


def resolve(frames, query):
    """Keep links live until detached. A drop copies the carrier's location now."""
    links = {}
    sources = {}
    person = focus = 0
    for kind, actor, other, item, target, site in frames:
        person = actor or person
        if item == 1:
            item = focus
        if kind in (s.MOVE, s.CARRY) and person:
            # The unresolved reference marker is never a location token.
            links[person] = site or (target if target != 1 else 0)
        if not item or kind == s.MOVE:
            continue
        focus = item
        if kind == s.PUT:
            dest = target if target != item and target != 1 else 0
        elif kind == s.GIVE:
            dest = other
        elif kind == s.BACK:
            dest = sources.get(item, 0)
        elif kind == s.DROP:
            dest = links.get(person, 0)
        else:
            dest = person
        links[item] = dest
        sources[item] = person if kind == s.GIVE else 0
        # After a transfer, an unnamed next actor defaults to the recipient.
        if kind in (s.GIVE, s.BACK) and dest:
            person = dest
    current = query.item or query.actor or query.other or query.site
    if current == 1:
        current = focus
    path = [current]
    for _ in range(s.HOPS):
        if current not in links:
            break
        current = links[current]
        if not current or current in path:
            return 0, []
        path.append(current)
        if query.kind == s.INSIDE:
            break
    if (
        len(path) < 2
        or current >= s.PERSON_OFFSET
        or (query.kind == s.WHERE and current in links)
    ):
        return 0, []
    return current, [k % s.PERSON_OFFSET for k in path]


def retrieve(p, x):
    """Classify only the unfinished clause, replaying on positive requests."""
    t = vocabulary()[x[:, -events.SPAN - 1 :]]
    valid = ~np.maximum.accumulate(t[:, ::-1] == 0, axis=1)[:, ::-1]
    rows = np.flatnonzero(~valid[:, 0] & (valid & (t >= s.PERSON) & (t <= s.IT)).any(1))
    answer = np.zeros(len(x), dtype=int)
    mode = np.zeros(len(x), dtype=int)
    path = np.zeros((len(x), s.HOPS + 1), dtype=int)
    if len(rows):
        classes = np.where(valid[rows], t[rows], 0)[:, 1:]
        for j, kind in enumerate(classify(p, classes, False)):
            if kind:
                i = rows[j]
                q = frame(x[i, -events.SPAN :], classes[j], kind)
                a, trail = resolve(clauses(p, x[i]), q)
                answer[i], mode[i] = a, kind
                path[i, : len(trail)] = trail
    return answer, mode, path


def predict(p, words, prompt, rank=None, heads=None, *, spatial=True, **options):
    if not spatial:
        p = {k: v for k, v in p.items() if not k.startswith("space")}
    return event_stories.predict(p, words, prompt, rank, heads, **options)
