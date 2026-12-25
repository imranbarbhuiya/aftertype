"""Build a word vocabulary and two sparse context tables from TinyStories."""

import re
from collections import Counter
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

from sentence import CONTEXT, ORDERS, VOCAB

REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
URL = f"https://huggingface.co/datasets/roneneldan/TinyStories/resolve/{REVISION}/TinyStoriesV2-GPT4-train.txt"
SIZE = 128 * 1024 * 1024
DIGEST = "7fdce72ef72919e8db78cc2580e100b4d0d17702fd70b261978480e8bad1a618"
SEED = 673
ROWS = 8192


def corpus(path=None):
    if path:
        with Path(path).open("rb") as f:
            raw = f.read(SIZE)
    else:
        req = Request(URL, headers={"Range": f"bytes=0-{SIZE - 1}"})
        with urlopen(req, timeout=120) as f:
            raw = f.read(SIZE)
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Unexpected TinyStories sample")
    # Discard the partial last story. Keep complete declarative sentences only.
    marker = b"<|endoftext|>"
    cut = raw.index(marker, SIZE * 9 // 10)
    return raw[:cut].decode(), raw[cut + len(marker) : raw.rindex(marker)].decode()


def sentences(text):
    for m in re.finditer(r"(?:^|(?<=[.!?\n])) *([A-Z][a-zA-Z, ]{9,110})\.", text):
        words = m[1].replace(",", "").lower().split()
        if 5 <= len(words) <= 12:
            yield words


def table_keys(x, n, vocab=VOCAB):
    key = np.zeros(len(x), dtype=np.int32)
    for col in x[:, -n:].T:
        key = vocab * key + col
    return key


def lookup(x, tables, vocab=VOCAB):
    """Row zero is the trainable fallback for suffixes outside each table."""
    result = []
    for n, table in zip(ORDERS, tables, strict=True):
        keys = table_keys(x, n, vocab)
        ids = np.searchsorted(table, keys)
        match = np.take(table, ids, mode="clip") == keys
        result.append(np.where(match, ids + 1, 0))
    return result


def windows(sentences):
    # Generation starts after a user-supplied word, and includes the final period.
    rows = []
    for words in sentences:
        seq = [0] * CONTEXT + list(words) + [0]
        rows.extend(seq[i : i + CONTEXT + 1] for i in range(1, len(words) + 1))
    return np.asarray(rows, dtype=np.int32)


def dataset(path=None):
    # Split on a story boundary. Choose the vocabulary and suffix tables on train only.
    head, tail = corpus(path)
    counts = Counter(w for words in sentences(head) for w in words)
    vocab = [w for w, _ in counts.most_common(VOCAB - 1)]
    ids = {w: i for i, w in enumerate(vocab, 1)}

    def unique(text):
        return dict.fromkeys(
            tuple(ids[w] for w in s)
            for s in sentences(text)
            if all(w in ids for w in s)
        )

    examples = unique(head)
    heldout = [s for s in unique(tail) if s not in examples][:5000]
    print(
        f"{len(examples):,} unique training sentences, {len(heldout):,} held out",
        flush=True,
    )
    train, test = windows(examples), windows(heldout)
    tables = []
    for n in ORDERS:
        keys, count = np.unique(table_keys(train[:, :-1], n), return_counts=True)
        assert len(keys) > ROWS
        tables.append(np.sort(keys[np.argsort(-count, kind="stable")[:ROWS]]))
    return vocab, tables, train, test
