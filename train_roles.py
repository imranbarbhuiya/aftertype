# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Learn a sparse alignment head with an explicit abstention option."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from random import Random

import numpy as np

import checkpoint
import role_stories as model
from long_stories import examples
from sentence.data import corpus
from story import experts
from story.memory import HISTORY
from story.roles import HIDDEN, MODEL, OFFSETS, QUERY, TAGS, codes
from train import adam

SEED = 614
WIDTH = QUERY + len(OFFSETS)
# A pointer must overcome the frozen model's strong preferences for ordinary
# words over rare names. Reserve this much logit margin over abstention.
MARGIN = 14
# fmt: off
NAMES = {
    "amy", "ann", "billy", "bob", "emma", "jane", "john", "lila", "max", "mimi", "ollie", "remy",
    "sam", "sara", "tim", "tom",
}
VERBS = {
    "asked", "ate", "broke", "climbed", "danced", "drew", "dropped", "found", "grabbed", "held",
    "helped", "hopped", "jumped", "kicked", "looked", "moved", "opened", "painted", "picked",
    "played", "pulled", "ran", "rolled", "sat", "shared", "shouted", "smiled", "started",
    "stopped", "talked", "threw", "turned", "waited", "walked", "watched", "waved",
}
THINGS = {
    "baby", "bag", "bear", "bell", "bird", "bunny", "butterfly", "carrot", "cat", "cheese",
    "cookie", "crown", "dog", "doll", "drum", "duck", "egg", "fish", "flowers", "fox", "frog",
    "hat", "kite", "leaf", "letter", "pencil", "picture", "puppy", "robot", "sandwich", "seed",
    "shirt", "sock", "spoon", "stick", "stone", "toy", "turtle",
}
PLACES = {
    "bag", "beach", "bed", "bench", "boat", "box", "bus", "cave", "chair", "farm", "field",
    "forest", "garden", "gate", "hole", "house", "jar", "kitchen", "lake", "park", "pocket",
    "pond", "road", "room", "shelf", "street", "table", "town", "tree", "yard",
}
# fmt: on
BRIDGE = (
    "it was a very nice day . a warm wind blew through the trees . the sun was high "
    "in the sky . the children had a little rest . they had a snack and talked for "
    "a long time . they had so much fun . "
)


def generated(words, count=49152, seed=SEED):
    """Random clauses with independently sampled answers, key order and distances."""
    ids = {word: i for i, word in enumerate(words)}
    rng = Random(seed)
    pick = rng.choice

    def pool(group):
        return sorted(group.intersection(ids))

    names, verbs, things, places = map(pool, (NAMES, VERBS, THINGS, PLACES))
    rows = np.zeros((count, HISTORY + 1), dtype=np.int16)
    for row in rows:
        actor = rng.random() < 0.5
        a, b, extra = rng.sample(names if actor else places, 3)
        x, y = rng.sample(verbs if actor else things, 2)
        u, v = rng.sample(things, 2)
        n, m = rng.sample(names, 2)
        desc = pick(["little", "nice", "big", "happy", ""])
        join = pick([" and ", " . ", " but ", " . then "])
        if actor:
            title = pick(["girl", "boy", "one", "friend", "man", "lady"])
            action = pick(
                [
                    "{v}",
                    "{v} the {o}",
                    "{v} a {o}",
                    "was {v}",
                    "had {v}",
                    "{v} with {n}",
                ]
            )
            first = a + " " + action.format(v=x, o=u, n=extra)
            second = b + " " + action.format(v=y, o=v, n=extra)
            if rng.random() < 0.2:
                # Both people did the same thing to different objects.
                first, second = f"{a} {x} the {u}", f"{b} {x} the {v}"
                cue = pick([f"{x} a {u}", f"{x} the {u}", f"with the {u}"])
            else:
                cue = pick(
                    [
                        x,
                        x,
                        x,
                        x + " first",
                        x + " something",
                        x + " the " + u if u in first.split() else x,
                    ]
                )
            question = pick(
                [
                    f"the {title} who {cue} was",
                    f"the {desc} {title} who {cue} was",
                    f"the one that {cue} was",
                    f"the {title} that {cue} was",
                    f"the name of the {title} who {cue} was",
                    f"the {title} {cue} was",
                    f"the one who {cue} is",
                    f"the {title} who {cue} was named",
                    f"the {title} who {cue} was called",
                ]
            )
            if rng.random() < 0.13:
                second = f"{b} did not {x}"
        else:
            prep = pick(
                ["in", "in", "on", "by", "under", "inside", "near", "behind", "at"]
            )
            verb = pick(["was", "sat", "stayed", "waited", "lived", "hid", "played"])
            if rng.random() < 0.25:
                x, y = n, m
                first, second = f"{x} went to the {a}", f"{y} went to the {b}"
                question = pick(
                    [
                        f"{x} was at the",
                        f"{x} went to the",
                        f"they saw {x} in the",
                        f"{x} was still in the",
                    ]
                )
            else:
                frame = pick(
                    [
                        "the {} " + verb + " " + prep + " the {}",
                        n + " put the {} " + prep + " the {}",
                        "a " + desc + " {} was " + prep + " a {}",
                        prep + " the {1} was a {0}",
                        "the {} was left " + prep + " the " + desc + " {}",
                    ]
                )
                first, second = frame.format(x, a), frame.format(y, b)
                question = pick(
                    [
                        f"the {x} was {prep} the",
                        f"the {x} was still {prep} the",
                        f"she saw the {x} {prep} the",
                        f"the {desc} {x} {verb} {prep} the",
                        f"they got the {x} from the",
                        f"he left the {x} {prep} the",
                        f"the {x} was {prep} a",
                        f"the {x} was {prep} the {desc}",
                    ]
                )
        first, second = pick([(first, second), (second, first)])
        gap = pick(["", "", BRIDGE, BRIDGE * 2])
        prefix = (first + join + second + " . " + gap + question).split()
        seq = [ids[w] for w in prefix] + [ids[a]]
        row[-len(seq) :] = seq
    return rows


def prepare(rows, mapping, supervised):
    """Store possible alignments only. Ordinary story prefixes teach abstention."""
    parts = []
    for block in range(0, len(rows), 2048):
        batch = rows[block : block + 2048]
        query, (r, pos, lag, band, kind) = model.align(batch[:, :-1], mapping)
        if not len(r):
            continue
        gold = (batch[r, pos] == batch[r, -1]) & supervised
        keep = np.unique(r[gold]) if supervised else np.unique(r)
        # An ordinary repeated target might be a real link. Don't mark it negative.
        if not supervised:
            keep = np.setdiff1d(keep, r[batch[r, pos] == batch[r, -1]])
        if not len(keep):
            continue
        tag = query[keep]
        mask = np.isin(r, keep)
        idx = np.searchsorted(keep, r[mask])
        parts.append(
            (
                tag,
                np.bincount(idx),
                np.stack(
                    [
                        kind[mask] * WIDTH + lag[mask],
                        kind[mask] * WIDTH + QUERY + band[mask],
                        gold[mask],
                    ],
                    1,
                ),
            )
        )
    return tuple(np.concatenate(z) for z in zip(*parts, strict=True))


def objective(p, queries, offsets, edges, selected):
    """Cross-entropy over source edges and a null edge with score zero.

    Marginalize all matching positive edges so the model need only find one.
    The margin against the null edge applies to supervised examples only.
    """
    q = queries[selected]
    h = model.hidden(p, q)
    y = h @ p["roleOut"] + p["roleBase"]
    counts = offsets[selected + 1] - offsets[selected]
    row = np.repeat(np.arange(len(selected)), counts)
    start = np.cumsum(counts) - counts
    i, j, correct = edges[offsets[selected[row]] + np.arange(len(row)) - start[row]].T
    logits = y[row, i] + y[row, j]
    positive = np.bincount(row, correct) > 0
    null = positive * MARGIN
    peak = null.copy().astype(float)
    np.maximum.at(peak, row, logits)
    mass = np.exp(logits - peak[row])
    denom = np.exp(null - peak) + np.bincount(row, mass)
    gold = np.where(positive, np.bincount(row, mass * correct), np.exp(-peak))
    grad = (mass / denom[row] - correct * mass / gold[row]) / len(selected)
    dy = np.zeros_like(y)
    np.add.at(dy, (row, i), grad)
    np.add.at(dy, (row, j), grad)
    dh = (dy @ p["roleOut"].T) * (h > 0)
    kernel = np.zeros_like(p["roleInput"])
    for lag in range(QUERY):
        np.add.at(kernel, lag * TAGS + q[:, lag], dh)
    grads = {
        "roleInput": kernel,
        "roleBias": dh.sum(0),
        "roleOut": h.T @ dy,
        "roleBase": dy.sum(0),
    }
    return np.log(denom / gold).mean(), grads


def train(words, text, epochs=14):
    mapping = np.array(codes(words), dtype=int)
    made = prepare(generated(words), mapping, True)
    rows, valid = examples(text, words, 3072, HISTORY)
    natural = prepare(rows[valid], mapping, False)
    print(
        "Aligned synthetic and natural prefixes",
        len(made[0]),
        len(natural[0]),
        flush=True,
    )
    q, sizes, edges = (np.concatenate(z) for z in zip(made, natural, strict=True))
    offsets = np.r_[0, sizes.cumsum()]
    rng = np.random.default_rng(SEED)
    p = {
        "roleInput": rng.normal(0, 0.12, (TAGS * QUERY, HIDDEN)),
        "roleBias": np.full(HIDDEN, 0.1),
        "roleOut": rng.normal(0, 0.1, (HIDDEN, WIDTH * 2)),
        "roleBase": np.zeros(WIDTH * 2),
    }
    update = adam(p)
    step = 0
    for epoch in range(epochs):
        order = rng.permutation(len(q))
        loss = 0
        for start in range(0, len(q), 512):
            idx = order[start : start + 512]
            change, grads = objective(p, q, offsets, edges, idx)
            step += 1
            update(grads, 0.016 * (1 - 0.9 * epoch / epochs), step)
            loss += change * len(idx)
        print("epoch", epoch + 1, "loss", round(loss / len(q), 6), flush=True)
    return p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus")
    parser.add_argument("--out", type=Path, default=MODEL)
    args = parser.parse_args()
    data = experts.load()
    p = train(data["words"], corpus(args.corpus)[0])
    model = {
        "base": sha256(experts.MODEL.read_bytes()).hexdigest(),
        "weights": checkpoint.encode(p),
    }
    args.out.write_text(json.dumps(model, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
