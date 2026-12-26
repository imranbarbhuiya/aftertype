# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Train a joint clause encoder for storing events and selecting a read operation."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from random import Random

import numpy as np

import checkpoint
from long_stories import examples
from sentence.data import corpus
from story import roles
from story.events import (
    ACTOR,
    CURRENT,
    FIRST_ACTOR,
    HIDDEN,
    INITIAL,
    IT,
    ITEM,
    MODEL,
    PASS,
    PERSON,
    PREVIOUS,
    RECEIVER,
    RETURN,
    SHOW,
    SKIP,
    SPAN,
    TAGS,
    TAKE,
    VERB,
    tags,
)
from story.objects import ITEMS, PEOPLE
from train import adam, softmax

SEED = 1182

# The same action can be asserted, negated, observed or queried. Vary
# grammatical form separately from the names and the item being moved.
WRITES = {
    TAKE: (
        "{a} {take} {x}",
        "{a} {take} {x} from {b}",
        "{a} was holding {x}",
        "{a} picked up {x}",
        "{a} picked {x} up",
        "{a} still had {x}",
        "{a} {move} {x}",
        "{a} got {x} for a gift",
        "{a} took {x} back from {b}",
        "{x} was with {b}",
        "{x} was now in the hands of {b}",
        "{x} was for {b}",
        "{a} ran to the park with {x}",
        "{a} had {x} in the end",
    ),
    PASS: (
        "{a} {pass} {x} to {b}",
        "{a} {pass} {x} back to {b}",
        "{a} gave {b} {x}",
        "{a} brought {b} {x}",
        "{x} went to {b}",
        "{a} gave {x} to a friend named {b}",
        "{x} was a gift from {a} to {b}",
        "{a} gave {x} to {b} in the end",
        "{a} gave {x} to {b} to play with",
        "{a} gave {x} to {b} for a day",
        "{a} {pass} {x} over to {b}",
    ),
    RETURN: (
        "{a} gave {x} back",
        "{a} gave back {x}",
        "{a} brought {x} back",
        "{a} gave {x} back again",
        "{a} gave {x} back to him",
        "{a} gave {x} back to her",
        "{a} gave {x} back",
        "{a} threw {x} back",
        "{a} rolled {x} back",
    ),
    SHOW: (
        "{a} showed {x} to {b}",
        "{a} showed {b} {x}",
        "{a} showed {x}",
        "{a} showed {x} again",
    ),
    SKIP: (
        "{a} {look} {x}",
        "{a} saw {b} with {x}",
        "{a} looked at {x}",
        "{a} asked {b} for {x}",
        "{a} asked for {x}",
        "{a} wanted to give {x} to {b}",
        "{a} did not give {b} {x}",
        "{a} did not give {x} to {b}",
        "{a} never gave {b} {x}",
        "{a} did not {verb} {x}",
        "{a} could not {verb} {x}",
        "{a} tried to {verb} {x}",
        "{a} wanted {b} to {verb} {x}",
        "{a} decided to give {b} {x}",
        "{a} gave {b} a hug",
        "{a} did not have {x}",
        "{a} played with {x}",
        "{a} did not give {x} back",
        "{a} wanted to give {x} back",
        "{a} never gave {x} back",
        "{a} did not give {x} back to {b}",
        "{a} painted {x}",
        "{a} drew {x}",
        "{a} read {x}",
        "{a} watched {x}",
        "{a} looked for {x}",
        "{x} was near {b}",
        "{a} lost {x}",
        "{a} dropped {x}",
        "{a} smiled at {b}",
        "{a} was happy",
        "{a} told {b} about {x}",
        "{a} was going to give {x} to {b}",
        "{a} would give {x} to {b}",
    ),
}
QUESTIONS = {
    CURRENT: (
        "the {title} who {now} held {x} was",
        "the {title} who held {x} was",
        "the {title} who had {x} at the end was",
        "the {title} with {x} in the end was",
        "{x} was {now} with",
        "{x} is {now} with",
        "{x} was with",
        "{x} was in the hands of",
        "{x} was {now} in the hands of",
        "the {title} who had {x} was",
        "the {title} who {now} had {x} was",
        "the {title} with {x} was",
        "the {title} holding {x} was",
        "the {title} who had {x} in the end was",
        "the {title} who had {x} last was",
        "the {title} who was holding {x} was",
        "the {title} who held {x} at the end was",
        "the {title} who has {x} now is",
        "the {title} who had {x} now was",
        "the owner of {x} was",
        "the new owner of {x} is",
        "the owner of {x} was now",
        "the new owner of {x} was",
        "the last {title} to hold {x} was",
        "the {title} who got {x} was",
        "the {title} who kept {x} was",
        "{x} was {now} held by",
        "{x} was back with",
        "now {x} was with",
    ),
    INITIAL: (
        "the first owner of {x} was",
        "the first {title} with {x} was",
        "the first {title} who had {x} was",
        "the {title} who had {x} first was",
        "at first {x} was with",
        "the first {title} to hold {x} was",
        "{x} was first with",
    ),
    FIRST_ACTOR: (
        "the {title} who first {act} {x} was",
        "the {title} who {act} {x} first was",
        "the first {title} who {act} {x} was",
        "the {title} who {act} {x} at first was",
    ),
    PREVIOUS: (
        "the {title} who had {x} before {b} was",
        "the {title} with {x} before {b} was",
        "before {b} had {x} {x} was with",
        "before {b} {x} was with",
    ),
    ACTOR: (
        "the {title} who gave {x} to {b} was",
        "the {title} who showed {x} to {b} was",
        "the {title} who {act} {x} to {b} was called",
        "the {title} who {act} {x} was",
        "the {title} who {act} {x} was called",
        "the {title} who {act} {x} was named",
        "the name of the {title} who {act} {x} was",
        "the {title} who {act} {x} to {b} was",
        "the {title} who gave {b} {x} was",
        "the {title} who picked up {x} was",
        "{b} got {x} from",
        "{b} got {x} back from",
        "{b} got {x} from",
        "{b} took {x} from",
        "{b} got {x} from a friend named",
        "the {title} who {act} {x} from {b} was",
    ),
    RECEIVER: (
        "{a} gave {x} to",
        "{a} {pass} {x} to",
        "{a} showed {x} to",
        "the {title} who got {x} from {a} was",
        "the {title} who took {x} from {a} was",
        "the {title} who got {x} was named",
        "the {title} who {a} gave {x} to was",
        "the {title} that {a} showed {x} to was",
        "{x} went from {a} to",
    ),
}


def samples(words, count=65536, seed=SEED):
    ids = {w: i for i, w in enumerate(words)}
    rng = Random(seed)
    pick = rng.choice
    names, objects = sorted(PEOPLE), sorted(ITEMS | {"toy"})
    for i in range(count):
        write = i % 2 == 0
        bank = WRITES if write else QUESTIONS
        label = pick(tuple(bank))
        a, b = rng.sample(names, 2)
        if write and rng.random() < 0.32:
            a = pick(["he", "she", ""])
        item = pick(objects)
        x = (
            pick(
                ["the ", "the ", "a " if write else "the ", "his " if write else "the "]
            )
            + pick(["", "", "", "little ", "red ", "blue ", "new "])
            + item
        )
        if rng.random() < (0.45 if write else 0.10):
            x = "it"
        take = pick(
            [
                "had",
                "held",
                "found",
                "caught",
                "got",
                "took",
                "picked",
                "kept",
                "bought",
                "made",
                "wore",
                "hid",
                "grabbed",
            ]
        )
        move = pick(["kicked", "threw", "rolled", "pushed", "pulled", "hit"])
        values = {
            "a": a,
            "b": b,
            "x": x,
            "take": take,
            "move": move,
            "pass": pick(["gave", "gave", "brought", move]),
            "act": pick(
                [
                    "caught",
                    "kicked",
                    "threw",
                    "gave",
                    "showed",
                    "found",
                    "rolled",
                    "picked",
                    "pushed",
                    "brought",
                    "hit",
                    "took",
                ]
            ),
            "verb": pick(
                ["give", "kick", "find", "catch", "hold", "take", "get", "have"]
            ),
            "look": pick(["wanted", "saw", "liked", "loved", "asked about"]),
            "title": pick(
                ["one", "girl", "friend", "boy", "man", "little girl", "little boy"]
            ),
            "now": pick(["still", "now", "back", "finally", ""]),
        }
        text = pick(bank[label]).format_map(values)
        if rng.random() < 0.35:
            text = (
                pick(
                    [
                        "now ",
                        "later ",
                        "at the end ",
                        "in the end ",
                        "one day ",
                        "soon ",
                    ]
                )
                + text
            )
        seq = [ids[w] for w in text.split()]
        yield seq, write, label
        if i % 4 == 0:
            yield seq, False, SKIP


def dataset(words, text):
    table = np.array(tags(words))
    rows = []

    def add(seq, write, label):
        row = table[seq][-SPAN:]
        if not len(row) or len(seq) > SPAN:
            return
        assert 0 not in row, "Each observation must contain just one clause"
        before = np.maximum.accumulate(row >= VERB) == 0
        named = np.any((row == PERSON) & before)
        rows.append(
            (np.bincount(row, minlength=TAGS), 0 if write else row[-1], named, label)
        )

    for seq, write, label in samples(words):
        add(seq, write, label)
    made = len(rows)
    prefixes, valid = examples(text, words, 2048, SPAN)
    for line in prefixes[valid]:
        if table[line[-1]] == PERSON:
            continue
        window = table[line[:-1]]
        if window[-1] == 0:
            continue
        stops = np.flatnonzero(window == 0)
        start = stops[-1] + 1 if len(stops) else 0
        if not ((window[start:] == ITEM) | (window[start:] == IT)).any():
            continue
        add(line[start:-1], False, SKIP)
    print("Synthetic and natural examples", made, len(rows) - made, flush=True)
    inputs, ends, named, labels = map(np.array, zip(*rows, strict=True))
    return np.concatenate([inputs, np.eye(TAGS)[ends], named[:, None]], 1), labels


def objective(p, x, labels, prefix="event"):
    h = np.maximum(0, x @ p[prefix + "In"] + p[prefix + "Bias"])
    probs = softmax(h @ p[prefix + "Out"] + p[prefix + "Base"], 1)
    row = np.arange(len(labels))
    loss = -np.log(probs[row, labels]).mean()
    probs[row, labels] -= 1
    dy = probs / len(labels)
    dh = (dy @ p[prefix + "Out"].T) * (h > 0)
    return loss, {
        prefix + "In": x.T @ dh,
        prefix + "Bias": dh.sum(0),
        prefix + "Out": h.T @ dy,
        prefix + "Base": dy.sum(0),
    }


def train(words, text, epochs=14):
    x, y = dataset(words, text)
    return fit(x, y, SEED, HIDDEN, 11, epochs, "event")


def fit(x, y, seed, hidden, classes, epochs, prefix):
    """Both clause readers share an encoder architecture and optimizer."""
    rng = np.random.default_rng(seed)
    p = {
        prefix + "In": rng.normal(0, 0.14, (x.shape[1], hidden)),
        prefix + "Bias": np.full(hidden, 0.1),
        prefix + "Out": rng.normal(0, 0.1, (hidden, classes)),
        prefix + "Base": np.zeros(classes),
    }
    p[prefix + "In"][0] = 0  # Left padding contributes nothing to the sum.
    update = adam(p)
    step = 0
    for epoch in range(epochs):
        order = rng.permutation(len(x))
        total = 0
        for k in range(0, len(x), 512):
            idx = order[k : k + 512]
            loss, grad = objective(p, x[idx], y[idx], prefix)
            step += 1
            update(grad, 0.012 * (1 - 0.92 * epoch / epochs), step)
            total += loss * len(idx)
        print(epoch + 1, round(total / len(x), 6), flush=True)
    return p


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus")
    parser.add_argument("--out", type=Path, default=MODEL)
    args = parser.parse_args()
    p = train(roles.load()["words"], corpus(args.corpus)[0])
    model = {
        "base": sha256(roles.MODEL.read_bytes()).hexdigest(),
        "weights": checkpoint.encode(p),
    }
    args.out.write_text(json.dumps(model, separators=(",", ":")) + "\n")
