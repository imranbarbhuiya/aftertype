# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Train, evaluate and run the two-sentence Aftertype checkpoint."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

import checkpoint
from sentence.data import lookup
from story import CONTEXT, MAX_CHARS, ORDERS, PAD, PERIOD, PROMPT, UNKNOWN, VOCAB
from story.data import ROWS, SEED, dataset
from story.sampling import (
    DEFAULT_SEED,
    LONG_LIMIT,
    MIN_P,
    MODULUS,
    MULTIPLIER,
    PENALTY,
    TEMPERATURES,
)
from train import adam, forward, initialize

MODEL = Path("story/model.json")


def fit(x, tables, epochs=2):
    rng = np.random.default_rng(SEED)
    p = initialize(rng, vocab=VOCAB, hidden=48, depth=5, rows=(ROWS + 1,) * len(ORDERS))
    print(f"{sum(v.size for v in p.values()):,} parameters, {len(x):,} training tokens", flush=True)
    update = adam(p)
    batch_size = 1024
    steps = (len(x) + batch_size - 1) // batch_size
    for epoch in range(epochs):
        order = rng.permutation(len(x))
        for i in range(steps):
            batch = x[order[i * batch_size : (i + 1) * batch_size]]
            context = batch[:, :-1]
            # Teach a fallback embedding for words outside the fixed vocabulary.
            mask = rng.random(context.shape, dtype=np.float32) < 0.03
            context[mask & (context > UNKNOWN)] = UNKNOWN
            grads = forward(p, context, batch[:, -1], rng, suffixes=lookup(context, tables, VOCAB))
            step = epoch * steps + i + 1
            lr = 0.008 * min(1, (steps * epochs - step) / (steps * 0.8) + 0.07)
            update(grads, lr, step)
            if step % 1000 == 0:
                print(f"{step:,} / {steps * epochs:,} steps", flush=True)
    return p


def evaluate(p, tables, train, test):
    counts = np.zeros((VOCAB, VOCAB))
    np.add.at(counts, (train[:, -2], train[:, -1]), 1)
    gold = test[:, -1]
    baseline = counts.argmax(1)[test[:, -2]]
    hits, nll = 0, 0.0
    for batch in np.array_split(test, 100):
        x, target = batch[:, :-1], batch[:, -1]
        y, _ = forward(p, x, suffixes=lookup(x, tables, VOCAB))
        hits += (y.argmax(1) == target).sum()
        nll -= np.log(y[np.arange(len(y)), target]).sum()
    print(f"Bigram baseline: {sum(baseline == gold)}/{len(test)} ({(baseline == gold).mean():.2%})")
    print(f"Model: {hits}/{len(test)} ({hits / len(test):.2%})")
    print(f"Perplexity: {np.exp(nll / len(test)):.3f}")


def tokenize(words, prompt, *, context=CONTEXT, max_chars=MAX_CHARS):
    if len(prompt) > max_chars or not re.fullmatch(PROMPT, prompt):
        raise ValueError(
            f"Use up to {max_chars} ASCII letters, spaces, commas or periods, including a token"
        )
    ids = {w: i for i, w in enumerate(words)}
    return [ids.get(w, UNKNOWN) for w in re.findall(r"[a-z]+|\.", prompt.lower())][-context:]


def predict(
    p,
    tables,
    words,
    prompt,
    rank=None,
    heads=None,
    *,
    temperature=0,
    seed=DEFAULT_SEED,
    reduce=False,
    sentences=2,
    limit=LONG_LIMIT,
    max_chars=MAX_CHARS,
    lengths=(1, 2, 4),
    window=None,
):
    """Choose a rank at the opening or draw from the model at every step."""

    def score(x):
        return forward(p, x, heads=heads, suffixes=lookup(x, tables, VOCAB))

    return generate(
        score,
        words,
        prompt,
        rank,
        context=len(p["pos"]),
        temperature=temperature,
        seed=seed,
        reduce=reduce,
        sentences=sentences,
        limit=limit,
        max_chars=max_chars,
        lengths=lengths,
        window=window,
    )


def generate(
    score,
    words,
    prompt,
    rank,
    *,
    context,
    temperature,
    seed,
    reduce,
    sentences,
    limit,
    max_chars,
    lengths,
    window=None,
    adjust=None,
):
    """Share the exact decoding policy across models."""
    if rank not in (None, 1, 2, 3):
        raise ValueError("Choose a rank from 1 to 3")
    if temperature not in TEMPERATURES or not 1 <= seed < MODULUS:
        raise ValueError("Invalid temperature or seed")
    if sentences not in lengths:
        raise ValueError(f"Sentence count must be one of {lengths}")
    window = context if window is None else window
    if window not in (CONTEXT, context):
        raise ValueError(f"Choose a context of {CONTEXT} or {context} tokens")
    ids = tokenize(words, prompt, context=context, max_chars=max_chars)
    trace = []
    count = 0
    before = np.full(VOCAB, -1, dtype=int)
    for step in range(limit):
        x = np.array([([PAD] * context + ids)[-context:]], dtype=np.int32)
        x[:, :-window] = PAD
        y, attention = score(x)
        scores = y[0].copy()
        scores[[PAD, UNKNOWN]] = 0
        if reduce:
            scores[before == ids[-1]] *= np.exp(-PENALTY)
        if step and adjust:
            adjust(scores, ids)
        seed = seed * MULTIPLIER % MODULUS
        if rank is not None and step == 0:
            winner = int(np.argsort(-scores, kind="stable")[rank - 1])
        elif temperature:
            scores /= scores.max()
            scores[scores <= MIN_P] = 0
            cumulative = np.cumsum(scores ** (1 / temperature))
            winner = int(cumulative.searchsorted(cumulative[-1] * seed / MODULUS, side="right"))
        else:
            winner = int(scores.argmax())
        trace.append((winner, y[0], attention[0]))
        if winner != PERIOD:
            before[winner] = ids[-1]
        ids.append(winner)
        count += winner == PERIOD
        if count == sentences:
            break
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--corpus", help="TinyStoriesV2-GPT4-train.txt or its first 128 MiB")
    parser.add_argument("--rank", type=int, choices=(1, 2, 3), help="Override the first draw")
    parser.add_argument("--temperature", type=float, choices=TEMPERATURES, default=0)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--reduce-repeats", action="store_true")
    parser.add_argument("--sentences", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("prompts", nargs="*")
    args = parser.parse_args()
    if args.train or args.evaluate:
        words, tables, train, test = dataset(args.corpus)
    if args.train:
        p = fit(train, tables)
        data = {
            "words": words,
            "tables": [t.tolist() for t in tables],
            "weights": checkpoint.encode(p),
        }
        MODEL.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    data = checkpoint.read(MODEL)
    p = checkpoint.decode(data["weights"])
    if args.train or args.evaluate:
        if data["words"] != words or data["tables"] != [t.tolist() for t in tables]:
            raise ValueError("The corpus does not match the checkpoint")
        evaluate(p, tables, train, test)
    words = data["words"]
    tables = [np.array(t) for t in data["tables"]]
    for prompt in args.prompts:
        trace = predict(
            p,
            tables,
            words,
            prompt,
            args.rank,
            temperature=args.temperature,
            seed=args.seed,
            reduce=args.reduce_repeats,
            sentences=args.sentences,
            limit=LONG_LIMIT,
        )
        result = "".join(" " + words[w] if w != PERIOD else "." for w, _, _ in trace)
        print(f"{prompt} →{result}")


if __name__ == "__main__":
    main()
