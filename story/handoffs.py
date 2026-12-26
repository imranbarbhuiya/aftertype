"""Randomized handoffs and non-transfers for supervised memory training."""

from random import Random

import numpy as np

from story import PERIOD
from story.association import COLORS
from story.memory import HISTORY
from story.objects import FRAME, ITEM, ITEMS, PEOPLE, PERSON, tags


def examples(words, count=32768, seed=132):
    """Return story prefixes with the final word as label and labeled write frames.

    An asterisk marks the end of a real acquisition. Other mentions are negatives.
    The colors, people, objects and order are independent of the question.
    """
    ids = {w: i for i, w in enumerate(words)}
    ids["."] = PERIOD
    mapping = tags(words)
    rng = Random(seed)
    rows = np.zeros((count, HISTORY + 1), dtype=np.int16)
    frames = []
    labels = []
    pool = sorted(PEOPLE)
    objects = sorted(ITEMS)

    def fact(person, item):
        return rng.choice(
            [
                "{n} had a {o}*",
                "{n} had the {o}*",
                "{n} got a {o}*",
                "{n} found a {o}*",
                "{n} held the {o}*",
                "{n} took a {o}*",
                "{n} made a {o}*",
                "{n} was holding a {o}*",
                "{n} picked up a {o}*",
                "{n} bought a {o}*",
                "the {o} was with {n}*",
                "the {o} was for {n}*",
                "{n} kept the {o}*",
                "{n} had a " + rng.choice(COLORS) + " {o}*",
            ]
        ).format(n=person, o=item)

    def give(a, o, b):
        return rng.choice(
            [
                "{a} gave the {o} to {b}*",
                "{a} gave a {o} to {b}*",
                "{a} gave her {o} to {b}*",
                "{a} gave his {o} to {b}*",
                "{a} gave {b} the {o}*",
                "{a} gave {b} a {o}*",
                "{a} gave the {o} back to {b}*",
                "then {a} gave the {o} to {b}*",
                "{b} got the {o}* from {a}",
                "{b} took the {o}* from {a}",
                "{a} brought the {o} to {b}*",
                "{a} gave the " + rng.choice(COLORS) + " {o} to {b}*",
                "{a} gave {b} a little {o}*",
                "{b} now had the {o}*",
                "the {o} was now with {b}*",
                "{b} got a {o}*",
            ]
        ).format(a=a, b=b, o=o)

    def distract(a, o, b):
        return rng.choice(
            [
                "{a} looked at the {o}",
                "{b} saw the {o}",
                "{a} liked the {o}",
                "{a} showed the {o} to {b}",
                "{b} wanted the {o}",
                "{a} wanted to give {b} the {o}",
                "{b} asked for the {o}",
                "{a} did not give the {o} to {b}",
                "{a} did not give {b} the {o}",
                "{a} showed {b} the {o}",
                "{a} gave {b} a big hug",
                "{a} wanted to give the {o} to {b}",
                "{a} talked to {b}",
                "{b} loved the {o}",
                "{a} and {b} went home",
                "{a} went to play with {b}",
                "the {o} was next to {a}",
                "{b} did not have a {o}",
                "{a} played with {b}",
                "{a} could see the {o}",
                "{a} smiled at {b}",
                "the {o} was on the ground",
                "{b} looked for the {o}",
            ]
        ).format(a=a, b=b, o=o)

    fillers = [
        "it was time to go home .",
        "they had a lot of fun that day .",
        "they laughed and played together for a long time .",
        "the sky was blue .",
        "after that everyone went for a walk .",
        "it was a sunny day outside .",
        "they ran around the park .",
        "they were happy to be together .",
        "then it was time to eat .",
        "they sat down by the big tree .",
        "the sun was going down .",
        "soon it was getting dark .",
        "they were all very tired .",
        "everyone was happy .",
        "the grass was green .",
        "they played and played .",
    ]
    for row in rows:
        a, b, c, d, e, f = rng.sample(pool, 6)
        x, y = rng.sample(objects, 2)
        parts = [fact(a, x)]
        if rng.random() < 0.85:
            parts.append(give(a, x, b))
            if rng.random() < 0.55:
                if rng.random() < 0.32:
                    parts.append(
                        rng.choice(
                            [
                                "{b} gave it to {c}*",
                                "then {b} gave it to {c}*",
                                "she gave it to {c}*",
                            ]
                        ).format(b=b, c=c)
                    )
                else:
                    parts.append(give(b, x, c))
                holder = c
            else:
                holder = b
        else:
            holder = a
        if rng.random() < 0.7:
            other = [fact(d, y), give(d, y, e)]
            parts = other + parts if rng.random() < 0.5 else parts + other
        if rng.random() < 0.7:
            parts.append(distract(holder, x, f))
        if rng.random() < 0.5:
            target = holder
            query = rng.choice(
                [
                    "the {} was with",
                    "the {} was now with",
                    "the {} is with",
                    "now the {} was with",
                    "the {} was in the hands of",
                    "the new owner of the {} was",
                    "the owner of the {} was",
                    "the {} was now in the hands of",
                    "the {} was for",
                    "the {} was still with",
                    "in the end the {} was with",
                    "the one who had the {} was",
                    "the {} was now held by",
                    "the one with the {} was",
                    "the {} was now the toy of",
                    "the {} was now for",
                    "the friend who got the {} was",
                    "the {} had a new owner . it was",
                ]
            ).format(x)
        else:
            target = x
            query = rng.choice(
                [
                    "{} had the",
                    "{} now had the",
                    "now {} had a",
                    "{} got a",
                    "{} took the",
                    "{} went to get her",
                    "{} played with the",
                    "{} was holding the",
                    "{} held the",
                    "{} was happy with the",
                    "in the end {} had the",
                    "{} still had a",
                    "{} went home with the",
                    "{} looked at his",
                    "{} wanted to play with the",
                    "{} went to find the",
                    "{} had a new",
                    "the gift for {} was a",
                    "the thing {} got was a",
                    "{} went back to get the",
                    "{} got a gift . it was a",
                    "it was time for {} to play with the",
                ]
            ).format(holder)
        events = (" . ".join(parts) + " .").split()
        buf = [0] * FRAME
        for token in events:
            word = token.rstrip("*")
            tag = mapping[ids[word]]
            buf = buf[1:] + [tag]
            if tag in (PERSON, ITEM) and PERSON in buf and ITEM in buf:
                frames.append(buf)
                labels.append(token.endswith("*"))
        rest = query.split() + [target]
        length = rng.randint(12, HISTORY - len(events) - len(rest))
        middle = []
        for filler in rng.sample(fillers, len(fillers)):
            if len(middle) + len(filler.split()) <= length:
                middle.extend(filler.split())
        tokens = events + middle + rest
        row[-len(tokens) :] = [ids[w.rstrip("*")] for w in tokens]
    return rows, np.array(frames, dtype=np.int16), np.array(labels)
