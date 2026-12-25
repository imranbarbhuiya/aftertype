"""Build contiguous, complete sentence pairs from the pinned TinyStories sample."""

import re
from collections import Counter
from itertools import islice

import numpy as np

from sentence.data import corpus, table_keys
from story import CONTEXT, ORDERS, PAD, VOCAB

ROWS = 20480
SEED = 1739
SENTENCE = re.compile(r"(?:^|(?<=[.!?\n])) *([A-Z][a-zA-Z, ]{5,110})\.")


def pairs(text):
    previous, end = None, 0
    for m in SENTENCE.finditer(text):
        words = m[1].replace(",", "").lower().split()
        current = words if 4 <= len(words) <= 12 else None
        if previous and current and not text[end : m.start()].strip():
            yield previous + ["."] + current + ["."]
        previous, end = current, m.end()


def vocabulary(text):
    counts = Counter(w for pair in pairs(text) for w in pair if w != ".")
    return ["<pad>", ".", "<unk>"] + [w for w, _ in counts.most_common(VOCAB - 3)]


def examples(text, words):
    ids = {w: i for i, w in enumerate(words)}
    for pair in pairs(text):
        if all(w in ids for w in pair):
            yield tuple(ids[w] for w in pair)


def windows(sequences):
    # A sliding causal window, with the opening word supplied as the seed.
    return np.concatenate(
        [
            np.lib.stride_tricks.sliding_window_view(
                np.asarray((PAD,) * (CONTEXT - 1) + seq, dtype=np.int32), CONTEXT + 1
            )
            for seq in sequences
        ]
    )


def dataset(path=None):
    head, tail = corpus(path)
    words = vocabulary(head)
    train = dict.fromkeys(examples(head, words))
    heldout = dict.fromkeys(s for s in examples(tail, words) if s not in train)
    test = windows(islice(heldout, 5000))
    print(f"{len(train):,} training pairs, {min(len(heldout), 5000):,} held out", flush=True)
    x = windows(train)
    tables = []
    for n in ORDERS:
        keys, count = np.unique(table_keys(x[:, :-1], n, VOCAB), return_counts=True)
        assert len(keys) > ROWS
        tables.append(np.sort(keys[np.argsort(-count, kind="stable")[:ROWS]]))
    return words, tables, x, test
