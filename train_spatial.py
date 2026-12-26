# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Train the clause reader without any full routes or graph answers."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from random import Random

import numpy as np

import checkpoint
from long_stories import examples
from sentence.data import corpus
from story import events
from story import spatial as s
from story.events import SPAN
from train_events import fit

SEED = 9137
# Arguments are sampled independently of the operation. In particular, the
# network sees no token IDs that could encode a specific person's destination.
WRITES = {
    s.MOVE: (
        "{a} {go} to {p}",
        "{a} {go} into {p}",
        "{a} {go} from {q} to {p}",
        "{a} {go} back to {p}",
        "{a} was {at} {p}",
        "{a} is now {at} {p}",
        "{a} was still in {p}",
        "{a} stayed {at} {p}",
        "{a} arrived at {p}",
        "{a} sat in {p}",
        "{a} lived in {p}",
        "{a} went home",
        "{a} ran outside",
        "{a} went to {p} to play",
        "{a} walked to {p} alone",
        "{a} got to {p}",
        "{a} went to {p} with {b}",
        "{a} came to {p}",
        "{a} reached {p}",
        "{a} was sitting in {p}",
    ),
    s.PUT: (
        "{x} was {at} {p}",
        "{x} is {at} {y}",
        "{x} was {at} {y}",
        "{x} was inside {y}",
        "{x} was still {at} {y}",
        "{x} was now {at} {p}",
        "{x} stayed in {p}",
        "{x} fell into {y}",
        "{x} sat on {p}",
        "{x} was on {p}",
        "{x} moved to {p}",
        "{a} put {x} {at} {y}",
        "{a} put {x} {at} {p}",
        "{a} put {x} into {y}",
        "{a} put {x} down in {p}",
        "{a} put {x} back into {y}",
        "{a} hid {x} {at} {y}",
        "{a} left {x} in {p}",
        "{a} left {x} inside {y}",
        "{a} dropped {x} into {y}",
        "{a} dropped {x} at {p}",
        "{a} moved {x} from {y} to {z}",
        "{a} moved {x} into {y}",
        "{a} moved {x} to {p}",
        "{a} put {x} on {p}",
        "{x} was hidden in {y}",
        "{x} is now in {p}",
    ),
    s.TAKE: (
        "{a} had {x}",
        "{a} held {x}",
        "{a} found {x}",
        "{a} was holding {x}",
        "{a} picked up {x}",
        "{a} picked {x} up",
        "{a} took {x}",
        "{a} grabbed {x}",
        "{a} took {x} from {b}",
        "{a} took {x} from {y}",
        "{a} took {x} out of {y}",
        "{a} picked up {x} from {p}",
        "{a} got {x} from {b}",
        "{a} took {x} back",
        "{a} kept {x}",
        "{a} had {x} with her",
        "{a} held on to {x}",
        "{a} got {x}",
    ),
    s.GIVE: (
        "{a} gave {x} to {b}",
        "{a} gave {b} {x}",
        "{a} gave {x} back to {b}",
        "{a} brought {x} to {b}",
        "{x} was with {b}",
        "{x} went to {b}",
    ),
    s.BACK: ("{a} gave {x} back", "{a} gave back {x}"),
    s.DROP: (
        "{a} dropped {x}",
        "{a} put {x} down",
        "{a} left {x} there",
        "{a} left {x} behind",
        "{a} put down {x}",
        "{a} left {x}",
    ),
    s.CARRY: (
        "{a} took {x} to {p}",
        "{a} took {x} into {p}",
        "{a} brought {x} to {p}",
        "{a} took {x} from {q} to {p}",
        "{a} took {x} out to {p}",
        "{a} {go} to {p} with {x}",
        "{a} {go} with {x} to {p}",
        "{a} {go} into {p} with {x}",
        "{a} took {x} with her to {p}",
        "{a} took {x} back to {p}",
        "{a} took {x} home",
        "{a} was in {p} with {x}",
        "{a} took {x} to {p} with {b}",
        "{a} held {x} in {p}",
        "{a} had {x} in {p}",
    ),
    s.SKIP: (
        "{a} did not put {x} in {p}",
        "{a} did not take {x} to {p}",
        "{a} did not go to {p}",
        "{a} never went to {p}",
        "{a} was not {at} {p}",
        "{a} wanted to go to {p}",
        "{a} wanted to take {x} to {p}",
        "{a} did not give {x} to {b}",
        "{a} did not leave {x} in {p}",
        "{a} did not pick up {x}",
        "{a} tried to move {x}",
        "{a} did not move {x} to {p}",
        "{a} wanted to put {x} into {y}",
        "{a} liked {x}",
        "{a} showed {x} to {b}",
        "{a} saw {x} in {p}",
        "{a} looked at {p}",
        "{a} looked in {y}",
        "{a} looked for {x}",
        "{a} played with {x}",
        "{a} opened {y}",
        "{a} was very happy",
        "{a} said hello",
        "{a} was a good friend",
        "{a} went to see {b}",
        "{a} left {p}",
        "{a} was near {p}",
        "{a} ran around {p}",
        "{a} could see {p}",
        "{x} was not in {y}",
        "{x} was very nice",
        "there was a little bird",
        "it was a nice day",
        "it was time to go home",
        "it was very sunny",
    ),
}
READS = {
    s.WHERE: (
        "{u} was {loc}",
        "{u} is {loc}",
        "{u} was now {loc}",
        "{u} is now {loc}",
        "now {u} was {loc}",
        "{u} was still at the",
        "{u} stayed at the",
        "the place where {u} was now was the",
        "the place with {u} was the",
        "the building with {u} was the",
        "the room with {u} was the",
        "the place where {u} was is the",
        "in the end {u} was {loc}",
        "they found {u} at the",
        "they found {u} in the",
        "they saw {u} at the",
        "{u} was at the",
        "{u} could be found at the",
        "the place that had {u} was the",
        "the building where {u} was now was the",
        "the place {u} was in was the",
        "the place where {u} was had to be the",
        "{u} was in the",
        "{u} was still in the",
        "now {u} is in the",
        "at the end {u} was at the",
        "{u} could be in the",
    ),
    s.INSIDE: (
        "{x} was inside the",
        "{x} is inside the",
        "{x} was still inside the",
        "{x} was now inside the",
        "{x} was right inside the",
        "{x} was on the",
        "{x} was under the",
        "they found {x} inside the",
        "now {x} was inside the",
        "the thing with {x} inside was the",
        "{x} was hidden inside the",
    ),
    s.SKIP: (
        "{u} was now with",
        "{u} was",
        "the girl who found {x} was",
        "{a} was in a",
        "{a} walked to the",
        "{a} looked at the",
        "{a} put {x} in the",
        "{a} went to the",
        "{a} took {x} to the",
        "{a} ran to the",
        "{a} had a",
        "{a} was happy to",
        "{a} found {x} in the",
        "{a} saw {x} in the",
        "{a} put {x} inside the",
        "{a} was looking at the",
        "{a} took {x} out of the",
        "{a} picked up the",
        "{a} got {x} from",
        "{a} gave {x} to",
        "the one who had {x} was",
        "the owner of {x} was",
        "{u} was not in the",
        "{a} hid {x} inside the",
        "it was a sunny day in the",
    ),
}


def samples(words, count=98304):
    rng = Random(SEED)
    pick = rng.choice
    ids = {w: i for i, w in enumerate(words)}
    names, things, boxes, sites = [
        sorted(g & set(words)) for g in (s.PEOPLE, s.THINGS, s.CONTAINERS, s.SITES)
    ]
    for i in range(count):
        write = i % 3 != 0
        patterns = WRITES if write else READS
        op = pick(tuple(patterns))
        a, b = rng.sample(names, 2)
        if write and rng.random() < 0.30:
            a = pick(("she", "he", "they", ""))
        y, z = rng.sample(boxes, 2)
        p, q = rng.sample(sites, 2)

        def noun(w):
            return (
                pick(("the ", "the ", "a ", "my ", "his ", "her "))
                + pick(("", "", "", "big ", "little ", "blue "))
                + w
            )

        x = "it" if rng.random() < 0.17 else noun(pick(things + boxes * 3))
        text = pick(patterns[op]).format(
            a=a,
            b=b,
            x=x,
            y=noun(y),
            z=noun(z),
            p=noun(p),
            q=noun(q),
            u=pick((a, x, x, noun(p))),
            loc=pick(("at the", "in the")),
            at=pick(("in", "at", "inside")),
            go=pick(("walked", "ran", "went", "came")),
        )
        if rng.random() < 0.25:
            text = pick(("now ", "later ", "quickly ", "one day ", "finally ")) + text
        seq = [ids[z] for z in text.split()]
        if len(seq) <= SPAN:
            yield seq, write, op
            if write and i % 4 == 1:
                yield seq, False, s.SKIP


def dataset(words, text):
    table = np.array(s.tags(words))
    rows = []

    def add(row, write, label):
        assert 0 not in row, "Clause boundary in training example"
        first = np.maximum.accumulate(row >= s.VERB) == 0
        named = np.any((row == s.PERSON) & first)
        rows.append(
            (np.bincount(row, minlength=s.TAGS), 0 if write else row[-1], named, label)
        )

    for seq, write, op in samples(words):
        add(table[seq], write, op)
    made = len(rows)
    prefixes, valid = examples(text, words, 2048, SPAN)
    for line in prefixes[valid]:
        if table[line[-1]] in (s.CONTAINER, s.SITE, s.THING):
            continue
        row = table[line[:-1]]
        cuts = np.flatnonzero(row == 0)
        tail = row[cuts[-1] + 1 :] if len(cuts) else row
        if np.any((tail >= s.PERSON) & (tail <= s.IT)):
            add(tail, False, s.SKIP)
    print("Synthetic and natural examples", made, len(rows) - made, flush=True)
    inputs, ends, named, labels = map(np.array, zip(*rows, strict=True))
    return np.concatenate([inputs, np.eye(s.TAGS)[ends], named[:, None]], 1), labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus")
    parser.add_argument("--out", type=Path, default=s.MODEL)
    args = parser.parse_args()
    x, y = dataset(events.load()["words"], corpus(args.corpus)[0])
    p = fit(x, y, SEED, s.HIDDEN, max(s.READ) + 1, 14, "space")
    model = {
        "base": sha256(events.MODEL.read_bytes()).hexdigest(),
        "weights": checkpoint.encode(p),
    }
    args.out.write_text(json.dumps(model, separators=(",", ":")) + "\n")
