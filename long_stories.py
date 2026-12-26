# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Fine-tune the story model on complete passages and compare context lengths."""

import argparse
import hashlib
import json
import re
from itertools import islice

import numpy as np

import checkpoint
import stories
from sentence.data import corpus, lookup
from story import PAD, PERIOD, UNKNOWN, VOCAB
from story.long import BASE, CONTEXT, LIMIT, MAX_CHARS, MODEL, load
from story.sampling import DEFAULT_SEED, TEMPERATURES
from train import adam, forward

TRAIN_STORIES = 32768
TEST_STORIES = 1024
STEPS = 3200
BATCH = 1024
SEED = 3217


def passages(text, words):
    vocab = {word: i for i, word in enumerate(words)}
    for story in text.split("<|endoftext|>"):
        parts = re.findall(r"[a-z]+|[.!?]+", story.lower())
        if len(parts) >= 2:
            yield tuple(PERIOD if w[0] in ".!?" else vocab.get(w, UNKNOWN) for w in parts)


def examples(text, words, count, context=CONTEXT):
    # Separate stories with enough left padding to keep windows independent.
    # Keep unknown inputs but never teach the model to emit the unknown ID.
    chunks = []
    for ids in islice(passages(text, words), count):
        chunks.append(np.asarray((PAD,) * (context - 1) + ids, dtype=np.int16))
    tokens = np.concatenate(chunks)
    rows = np.lib.stride_tricks.sliding_window_view(tokens, context + 1)
    valid = (rows[:, -2] != PAD) & (rows[:, -1] != PAD) & (rows[:, -1] != UNKNOWN)
    return rows, np.flatnonzero(valid)


def fit(data, text):
    rng = np.random.default_rng(SEED)
    rows, valid = examples(text, data["words"], TRAIN_STORIES)
    tables = [np.array(t) for t in data["tables"]]
    params = {k: v.astype("f") for k, v in checkpoint.decode(data["weights"]).items()}
    # Initially favor the familiar local window, then learn each older position.
    older = params["pos"][0] - np.linspace(4, 1, CONTEXT - 8, dtype="f")[:, None]
    params["pos"] = np.concatenate((older, params["pos"]))
    for key in ("recall", "recent"):
        params[key] = np.zeros(VOCAB - 3, dtype="f")
    trainable = {k: v for k, v in params.items() if not k.startswith("pair")}
    fresh = ("recall", "recent")
    update = adam({k: v for k, v in trainable.items() if k not in fresh})
    update_fresh = adam({k: trainable[k] for k in fresh})
    print(f"{len(valid):,} target positions, {STEPS * BATCH:,} training draws", flush=True)
    for i in range(1, STEPS + 1):
        batch = rows[rng.choice(valid, BATCH)].astype(np.int32)
        x = batch[:, :-1]
        grads = forward(
            params, x, batch[:, -1], rng, suffixes=lookup(x, tables, VOCAB), freeze_tables=True
        )
        # Learn the two new lexical features faster than the pretrained layers.
        rate = min(1.0, (STEPS - i) / (STEPS * 0.55) + 0.08)
        update_fresh(grads, 0.012 * rate, i)
        update(grads, 0.0018 * rate, i)
        if i == 1 or i % 200 == 0:
            print(f"Step {i:,}/{STEPS:,}", flush=True)
    return trainable


def save(params):
    extra = {
        "base": hashlib.sha256(BASE.read_bytes()).hexdigest(),
        "weights": checkpoint.encode(params),
    }
    MODEL.write_text(json.dumps(extra, separators=(",", ":")) + "\n")


def tokenize(words, prompt):
    return stories.tokenize(words, prompt, context=CONTEXT, max_chars=MAX_CHARS)


def predict(p, tables, words, prompt, rank=None, heads=None, *, limit=LIMIT, **options):
    return stories.predict(
        p,
        tables,
        words,
        prompt,
        rank,
        heads,
        limit=limit,
        max_chars=MAX_CHARS,
        lengths=(1, 2, 4, 8),
        **options,
    )


def older_words(batch):
    """Targets that last appeared 9 to 32 positions back. Exclude punctuation."""
    gold = batch[:, -1:]
    return (
        (gold[:, 0] > UNKNOWN)
        & (batch[:, :-9] == gold).any(axis=1)
        & ~(batch[:, -9:-1] == gold).any(axis=1)
    )


def evaluate(data, text):
    """Compare identical held-out targets with progressively less context."""
    rows, valid = examples(text, data["words"], TEST_STORIES)
    tables = [np.array(t) for t in data["tables"]]
    full = checkpoint.decode(data["weights"])
    variants = [
        ("32 tokens", full, CONTEXT),
        ("8 visible", full, 8),
        ("No recall", {k: v for k, v in full.items() if k not in ("recall", "recent")}, CONTEXT),
        ("Previous", checkpoint.decode(checkpoint.read(BASE)["weights"]), 8),
    ]
    results = []
    for label, params, horizon in variants:
        hits = older_hits = older_count = 0
        nll = 0.0
        for start in range(0, len(valid), BATCH):
            batch = rows[valid[start : start + BATCH]].astype(np.int32)
            older = older_words(batch)
            x = batch[:, -len(params["pos"]) - 1 : -1]
            x[:, :-horizon] = PAD
            gold = batch[:, -1]
            probs, _ = forward(params, x, suffixes=lookup(x, tables, VOCAB))
            correct = probs.argmax(1) == gold
            hits += np.count_nonzero(correct)
            older_hits += np.count_nonzero(older & correct)
            older_count += np.count_nonzero(older)
            nll -= np.log(probs[np.arange(len(batch)), gold]).sum()
        results.append((label, hits, len(valid), np.exp(nll / len(valid))))
        print(
            f"{label}: {hits:,}/{len(valid):,} ({hits / len(valid):.3%}), perplexity {results[-1][-1]:.4f}",
            flush=True,
        )
        if older_count:
            print(
                f"  Older words: {older_hits:,}/{older_count:,} ({older_hits / older_count:.3%})",
                flush=True,
            )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--corpus")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--temperature", type=float, choices=TEMPERATURES, default=0.9)
    parser.add_argument("--rank", choices=(1, 2, 3), type=int)
    parser.add_argument("--sentences", type=int, choices=(1, 2, 4, 8), default=2)
    parser.add_argument("--window", type=int, choices=(8, CONTEXT), default=CONTEXT)
    parser.add_argument("--no-reduce", action="store_true")
    parser.add_argument("prompts", nargs="*")
    args = parser.parse_args()
    if args.train or args.evaluate:
        head, tail = corpus(args.corpus)
        if args.train:
            save(fit(checkpoint.read(BASE), head))
        if args.evaluate:
            evaluate(load(), tail)
    if args.prompts:
        data = load()
        params = checkpoint.decode(data["weights"])
        tables = [np.array(t) for t in data["tables"]]
        for prompt in args.prompts:
            trace = predict(
                params,
                tables,
                data["words"],
                prompt,
                args.rank,
                temperature=args.temperature,
                seed=args.seed,
                reduce=not args.no_reduce,
                sentences=args.sentences,
                window=args.window,
            )
            print(
                prompt
                + "".join("." if i == PERIOD else " " + data["words"][i] for i, _, _ in trace)
            )


if __name__ == "__main__":
    main()
