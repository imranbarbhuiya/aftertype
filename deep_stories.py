# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Reference inference and held-out evaluation of the two-block CSS transformer."""

import argparse

import numpy as np

import checkpoint
import stories
from long_stories import TEST_STORIES, examples, older_words, tokenize
from sentence.data import corpus
from story import PAD, PERIOD
from story.depth import (
    CONTEXT,
    DEFAULT_SEED,
    DEPTH,
    EPS,
    HEADS,
    INTRODUCTIONS,
    LIMIT,
    NAME_COST,
    NAMES,
    TRIPLE_COST,
    WINDOWS,
    load,
)
from story.long import MAX_CHARS
from story.sampling import TEMPERATURES
from train import softmax

__all__ = ["evaluate", "forward", "load", "predict", "tokenize"]


def norm(x):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS)


def block(p, h, tokens, i, heads=None, last_only=False):
    """Queries use their own input and the preceding span-1 non-padding keys."""
    b, t, _ = h.shape
    normalized = norm(h)

    def project(kind, x):
        return (x @ p[f"{kind}{i}"]).reshape(b, -1, HEADS, DEPTH).transpose(0, 2, 1, 3)

    start = t - 1 if last_only else 0
    q = project("q", normalized[:, start:])
    k, v = project("k", normalized), project("v", normalized)
    lag = np.arange(start, t)[:, None] - np.arange(t)[None, :]
    span = WINDOWS[i]
    valid = (tokens[:, None, None, :] != PAD) & (lag >= 0) & (lag < span)
    logits = q @ k.swapaxes(-1, -2) / np.sqrt(DEPTH)
    logits += p[f"pos{i}"][:, np.clip(lag, 0, span - 1)]
    weights = softmax(np.where(valid, logits, -1e5), -1)
    values = weights @ v
    if heads is not None:
        values *= np.asarray(heads)[None, :, None, None]
    x = h[:, start:] + values.transpose(0, 2, 1, 3).reshape(b, t - start, -1) @ p[f"o{i}"]
    h = x + np.maximum(0, norm(x) @ p[f"up{i}"]) @ p[f"down{i}"]
    return h, weights[:, :, -1, :].transpose(0, 2, 1)


def summarize(p, h, x):
    if "topic" in p:
        summary = (p["topic"][x] * (x != PAD)[..., None]).sum(1)
        h = h + norm(summary) @ p["project"]
    return norm(h)


def readout(p, output, x, *, refined=None):
    # Preserve the original features for recall, associations and ownership.
    scores = (output if refined is None else refined) @ p["read"] + p["bias"]
    if "gate" in p:
        gate = 1 + np.tanh(output @ p["gate"])
        for size, key in ((CONTEXT, "recall"), (4, "recent")):
            seen = np.zeros_like(scores, dtype=bool)
            seen[np.arange(len(x))[:, None], x[:, -size:]] = True
            change = seen[:, 3:] * p[key]
            if key == "recall":
                if "distant" in p and x.shape[1] > CONTEXT:
                    older = np.zeros_like(seen)
                    older[np.arange(len(x))[:, None], x[:, :-CONTEXT]] = True
                    change += (older & ~seen)[:, 3:] * p["distant"]
                change *= gate[:, None]
            scores[:, 3:] += change
    if "linkTap" in p:
        from association_stories import adjust

        adjust(scores, p, output, x)
    owner = owner_gain = 0
    if "writeFilter" in p:
        from object_stories import adjust as update

        owner, owner_gain = update(scores, p, output, x)
    answers = None
    if "eventIn" in p or "spaceIn" in p:
        import event_stories

        answers = np.zeros(len(x), dtype=int)
        if "eventIn" in p:
            answers, _, _ = event_stories.retrieve(p, x)
        if "spaceIn" in p:
            import spatial_stories

            places, _, _ = spatial_stories.retrieve(p, x)
            answers = np.where(places, places, answers)
        # When replay supplies an answer it replaces competing name boosts.
        if "writeFilter" in p:
            rows = np.flatnonzero(answers)
            scores[rows, owner[rows]] -= owner_gain[rows]
        event_stories.adjust(scores, answers)
    if "roleInput" in p:
        from role_stories import adjust as retrieve

        retrieve(scores, p, x, owner, owner_gain, exclude=answers)
    return softmax(scores, 1)


def forward(p, x, heads=None):
    if "q2" in p:
        from expert_stories import analyze

        return analyze(p, x, heads)[:3]
    recent = x[:, -CONTEXT:]
    low, local = block(p, p["embed"][recent], recent, 0)
    high, upper = block(p, low, recent, 1, heads, last_only=True)
    probs = readout(p, summarize(p, high[:, 0], x), x)
    return probs, upper, local


def predict(
    p,
    words,
    prompt,
    rank=None,
    heads=None,
    *,
    temperature=0.9,
    seed=DEFAULT_SEED,
    reduce=True,
    sentences=2,
    limit=LIMIT,
    fewer_names=True,
    stronger_repeats=True,
    context=CONTEXT,
    max_chars=MAX_CHARS,
):
    # Keep the opening distribution unchanged. After each draw, remember
    # the two tokens preceding the latest occurrence of each generated ID.
    names = {i for i, w in enumerate(words) if w in NAMES} if fewer_names else set()
    last_pair = {}
    previous, opening = {}, {}
    history = "topic" in p

    def adjust(scores, ids):
        if reduce and stronger_repeats:
            if history:
                if not last_pair:
                    # The first call follows the first draw. Exclude that draw
                    # and skip the first two prompt tokens without a full pair.
                    for i in range(2, len(ids) - 1):
                        opening[ids[i]] = tuple(ids[i - 2 : i])
                previous[ids[-1]] = last_pair.get(ids[-1])
            last_pair[ids[-1]] = tuple(ids[-3:-1])
            suffix = tuple(ids[-2:])
            for word in last_pair.keys() | opening.keys():
                if suffix in (last_pair.get(word), previous.get(word), opening.get(word)):
                    scores[word] *= np.exp(-TRIPLE_COST)
        if names and words[ids[-1]] not in INTRODUCTIONS and not names.isdisjoint(ids):
            scores[list(names.difference(ids))] *= np.exp(-NAME_COST)

    return stories.generate(
        lambda x: forward(p, x, heads)[:2],
        words,
        prompt,
        rank,
        context=context,
        temperature=temperature,
        seed=seed,
        reduce=reduce,
        sentences=sentences,
        limit=limit,
        max_chars=max_chars,
        lengths=(1, 2, 4, 8),
        adjust=adjust,
    )


def batches(p, rows, valid, stride=48, *, window=None, features=False):
    """Reuse overlapping states. Score each target with exactly 31 tokens of left overlap."""
    window = window or rows.shape[1] - 1
    ids = np.concatenate(
        (rows[0, -CONTEXT - 1 : -1], rows[:, -1], np.zeros(stride, dtype=rows.dtype))
    )
    all_windows = np.lib.stride_tricks.sliding_window_view(ids, CONTEXT - 1 + stride)[::stride]
    for offset in range(0, len(rows), stride * 24):
        selected = valid[
            np.searchsorted(valid, offset) : np.searchsorted(valid, offset + stride * 24)
        ]
        if not len(selected):
            continue
        x = all_windows[offset // stride : offset // stride + 24]
        low, _ = block(p, p["embed"][x], x, 0)
        high, _ = block(p, low, x, 1)
        seq, pos = np.divmod(selected - offset, stride)
        batch = rows[selected]
        x = batch[:, -window - 1 : -1]
        output = summarize(p, high[seq, pos + CONTEXT - 1], x)
        refined = None
        if "q2" in p:
            from expert_stories import refine

            indices = pos[:, None] + np.arange(CONTEXT - WINDOWS[1], CONTEXT)
            keys = low[seq[:, None], indices]
            refined, _, _ = refine(p, output, keys, x)
        result = (batch, readout(p, output, x, refined=refined))
        yield (*result, output) if features else result


def evaluate(data, text):
    rows, valid = examples(text, data["words"], TEST_STORIES)
    p = checkpoint.decode(data["weights"])
    hits = older_hits = older_count = 0
    nll = 0.0
    for batch, probs in batches(p, rows, valid):
        gold = batch[:, -1]
        correct = probs.argmax(1) == gold
        older = older_words(batch)
        hits += np.count_nonzero(correct)
        older_hits += np.count_nonzero(older & correct)
        older_count += np.count_nonzero(older)
        nll -= np.log(probs[np.arange(len(batch)), gold]).sum()
    print(
        f"All: {hits:,}/{len(valid):,} ({hits / len(valid):.3%}), perplexity {np.exp(nll / len(valid)):.4f}"
    )
    print(f"Older words: {older_hits:,}/{older_count:,} ({older_hits / older_count:.3%})")
    print(
        f"Rest: {hits - older_hits:,}/{len(valid) - older_count:,} ({(hits - older_hits) / (len(valid) - older_count):.3%})"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--corpus")
    parser.add_argument("--temperature", type=float, choices=TEMPERATURES, default=0.9)
    parser.add_argument("--rank", type=int, choices=(1, 2, 3))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--allow-names", action="store_true", help="Disable the new-name penalty")
    parser.add_argument("--no-reduce", action="store_true")
    parser.add_argument("--sentences", type=int, choices=(1, 2, 4, 8), default=2)
    parser.add_argument("prompts", nargs="*")
    args = parser.parse_args()
    data = load()
    if args.evaluate:
        _, tail = corpus(args.corpus)
        evaluate(data, tail)
    p = checkpoint.decode(data["weights"])
    for prompt in args.prompts:
        trace = predict(
            p,
            data["words"],
            prompt,
            args.rank,
            temperature=args.temperature,
            seed=args.seed,
            reduce=not args.no_reduce,
            fewer_names=not args.allow_names,
            sentences=args.sentences,
        )
        print(prompt + "".join("." if i == PERIOD else " " + data["words"][i] for i, _, _ in trace))


if __name__ == "__main__":
    main()
