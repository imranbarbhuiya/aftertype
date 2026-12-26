# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Compare learned 128-token memory, the same model limited to 32, and the previous model."""

import argparse

import numpy as np

import checkpoint
import deep_stories
import stories
from long_stories import TEST_STORIES, examples
from sentence.data import corpus
from story import PERIOD
from story.depth import CONTEXT, DEFAULT_SEED
from story.memory import HISTORY, MAX_CHARS, load
from story.sampling import TEMPERATURES

__all__ = ["load", "predict", "tokenize"]


def tokenize(words, prompt):
    return stories.tokenize(words, prompt, context=HISTORY, max_chars=MAX_CHARS)


def predict(p, words, prompt, rank=None, heads=None, *, memory=True, **options):
    return deep_stories.predict(
        p,
        words,
        prompt,
        rank,
        heads,
        context=HISTORY if memory else CONTEXT,
        max_chars=MAX_CHARS,
        **options,
    )


def distance(rows):
    """One-based distance to the last matching word. Zero means absent or punctuation."""
    match = (rows[:, :-1] == rows[:, -1:]) & (rows[:, -1:] >= 3)
    return np.where(match.any(1), 1 + match[:, ::-1].argmax(1), 0)


def evaluate(
    text, count=TEST_STORIES, *, associations=False, updates=False, routed=False,
    ablate=False, aligned=False, events=False, spatial=False
):
    data = load()
    baseline = deep_stories.load()
    if baseline["words"] != data["words"]:
        raise ValueError("Models must share a vocabulary")
    rows, valid = examples(text, data["words"], count, HISTORY)
    age = distance(rows[valid])
    groups = {
        "All": age >= 0,
        "33–128": age > CONTEXT,
        "1–32": (age > 0) & (age <= CONTEXT),
        "Other": age == 0,
    }
    variants = (
        ("Two blocks", baseline, CONTEXT),
        ("Memory 32", data, CONTEXT),
        ("Memory 128", data, HISTORY),
    )
    if spatial:
        import event_stories
        import spatial_stories

        variants = (("Events", event_stories.load(), HISTORY), ("Spatial", spatial_stories.load(), HISTORY))
    elif events:
        import event_stories
        import role_stories

        variants = (("Roles", role_stories.load(), HISTORY), ("Events", event_stories.load(), HISTORY))
    elif aligned:
        from story import experts, roles

        variants = (("Experts", experts.load(), HISTORY), ("Roles", roles.load(), HISTORY))
    elif routed:
        from story import experts, objects

        model = experts.load()
        variants = (("Object memory", objects.load(), HISTORY), ("Experts", model, HISTORY))
        if ablate:
            variants += (("Attention only", model, HISTORY), ("Experts only", model, HISTORY))
    elif updates:
        from story import association, objects

        variants = (
            ("Associations", association.load(), HISTORY),
            ("Object memory", objects.load(), HISTORY),
        )
    elif associations:
        from story.association import load as load_associations

        variants = (variants[-1], ("Associations", load_associations(), HISTORY))
    for name, source, window in variants:
        p = checkpoint.decode(source["weights"])
        if name == "Attention only":
            for key in p:
                if key.startswith("contract"):
                    p[key].fill(0)
        elif name == "Experts only":
            p["o2"].fill(0)
        hits, losses = [], []
        queries = answered = 0
        if name == "Experts":
            from expert_stories import route
            from story.experts import COUNT

            counts = np.zeros(COUNT, dtype=int)
        for batch, y, features in deep_stories.batches(
            p, rows, valid, window=window, features=True
        ):
            if name == "Experts":
                counts += np.bincount(route(p, features), minlength=COUNT)
            elif name in ("Events", "Spatial"):
                reader = event_stories if name == "Events" else spatial_stories
                answers, modes, _ = reader.retrieve(p, batch[:, :-1])
                queries += np.count_nonzero(modes)
                answered += np.count_nonzero(answers)
            truth = batch[:, -1]
            hits.append(y.argmax(1) == truth)
            losses.append(-np.log(y[np.arange(len(batch)), truth]))
        if name == "Experts":
            print(f"Expert counts {counts.tolist()}", flush=True)
        elif name in ("Events", "Spatial"):
            print(f"{name} queries {queries:,}, answers {answered:,} on {len(valid):,} prefixes")
        hit, loss = np.concatenate(hits), np.concatenate(losses)
        for label, mask in groups.items():
            print(
                f"{name} {label}  {hit[mask].sum():,}/{mask.sum():,} "
                f"({hit[mask].mean():.3%}) perplexity {np.exp(loss[mask].mean()):.4f}",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    version = parser.add_mutually_exclusive_group()
    version.add_argument("--spatial", action="store_true", help="Follow location links")
    version.add_argument("--events", action="store_true", help="Replay object histories")
    version.add_argument("--roles", action="store_true", help="Enable actor and place retrieval")
    version.add_argument("--experts", action="store_true", help="Run the mixture of experts")
    version.add_argument("--objects", action="store_true", help="Enable object ownership tracking")
    version.add_argument(
        "--associations", action="store_true", help="Enable the learned association layer"
    )
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--ablate", action="store_true", help="Measure each new branch separately")
    parser.add_argument("--corpus")
    parser.add_argument("--short", action="store_true", help="Limit memory to the latest 32 tokens")
    parser.add_argument("--temperature", type=float, choices=TEMPERATURES, default=0.9)
    parser.add_argument("--rank", type=int, choices=(1, 2, 3))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--allow-names", action="store_true")
    parser.add_argument("--no-reduce", action="store_true")
    parser.add_argument("--sentences", type=int, choices=(1, 2, 4, 8), default=2)
    parser.add_argument("prompts", nargs="*")
    args = parser.parse_args()
    if args.ablate and not (args.experts and args.evaluate):
        parser.error("--ablate requires --experts --evaluate")
    if args.evaluate:
        evaluate(
            corpus(args.corpus)[1],
            associations=args.associations,
            updates=args.objects,
            routed=args.experts,
            aligned=args.roles,
            events=args.events,
            spatial=args.spatial,
            ablate=args.ablate,
        )
    if args.spatial:
        import spatial_stories

        data = spatial_stories.load()
    elif args.events:
        import event_stories

        data = event_stories.load()
    elif args.roles:
        from story import roles

        data = roles.load()
    elif args.experts:
        from story import experts

        data = experts.load()
    elif args.objects:
        from story import objects

        data = objects.load()
    elif args.associations:
        from story import association

        data = association.load()
    else:
        data = load()
    p = checkpoint.decode(data["weights"])
    words = data["words"]
    for prompt in args.prompts:
        trace = predict(
            p,
            words,
            prompt,
            args.rank,
            memory=not args.short,
            seed=args.seed,
            temperature=args.temperature,
            sentences=args.sentences,
            reduce=not args.no_reduce,
            fewer_names=not args.allow_names,
        )
        print(prompt + "".join("." if i == PERIOD else " " + words[i] for i, _, _ in trace))
