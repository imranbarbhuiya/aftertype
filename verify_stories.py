# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Run the real input reader and compare the CSS network with Python."""

import argparse
import re
from pathlib import Path

import numpy as np

import association_stories
import checkpoint
import deep_stories
import event_stories
import expert_stories
import long_stories
import memory_stories
import object_stories
import role_stories
import spatial_stories
import stories
from story import (
    CONTEXT,
    LIMIT,
    PAD,
    association_ui,
    depth,
    depth_css,
    event_ui,
    lookup,
    memory,
    memory_css,
    memory_ui,
    object_ui,
    role_ui,
    spatial_ui,
)
from story.sampling import LONG_LIMIT, PENALTY
from verify_sentences import checks

CASES = (
    ("Tim saw a big", 1),
    ("Lily found a", 2),
    ("Once upon a time there was a little", 3),
    ("The cat,  Xyzzy. Tim saw a big", 1),
    ("noisy noisy noisy noisy noisy noisy noisy noisy", 1),
)


SAMPLES = (
    ("Once upon a time there was a little", 12, 0.9, True, 4),
    ("The sun", 12, 0.6, False, 2),
    ("Lily found a", 42, 1.2, True, 2),
)


LONG_SAMPLES = (
    ("Lily went to the park with Max. She saw a little dog. The dog", 12, 0.9, True, 4),
    (
        "Tim had a little toy. One day there was a big dog in the house. It ran to the door and wanted to play. The little dog looked at",
        42,
        1.2,
        False,
        1,
    ),
    (
        "Lily had a little toy. One day there was a big dog in the house. It ran to the door and wanted to play. The little dog looked at",
        42,
        1.2,
        False,
        1,
    ),
)


DEEP_SAMPLES = (
    ("Lily had a blue ball. One day she went to the park and lost her", 27164, 1.2, True, 8),
    ("Xyzzy, the cat", 12, 0.6, False, 1),
)


def attention_fields(params, ids, trace):
    """Check both sets of heads, excluding positions outside each block's span."""
    fields = []
    for winner, _, upper in trace:
        tokens = np.asarray([ids])
        _, local = deep_stories.block(params, params["embed"][tokens], tokens, 0)
        expected = {}
        for h in range(depth.HEADS):
            for t in range(depth.CONTEXT - depth.WINDOWS[0], depth.CONTEXT):
                expected[f"lo{h}_{t}"] = local[0, t, h]
            for t in range(depth.CONTEXT - depth.WINDOWS[1], depth.CONTEXT):
                expected[f"a{h}{t}"] = upper[t, h]
        fields.append(expected)
        ids = ids[1:] + [winner]
    return fields


def generate(
    path,
    sample=False,
    extended=False,
    deep=False,
    history=False,
    associations=False,
    updates=False,
    routed=False,
    page_path=None,
    aligned=False,
    replay=False,
    locations=False,
):
    replay = replay or locations
    aligned = aligned or replay
    routed = routed or aligned
    updates = updates or routed
    associations = associations or updates
    history = history or associations
    # Reuse the page's font, selectors, native input and measurement wrappers.
    # Match several fields with the same specificity as the original ID.
    if history:
        deep = True
        reference, filename = memory_stories, "memory.html"
        samples = (
            (memory_ui.OPENING, depth.DEFAULT_SEED, 0.9, True, 2),
            (memory_ui.OPENING.replace("ball", "kite"), 42, 0.6, True, 1),
            ("Lily " + "a " * 122 + "saw her friend the little", 12, 1.2, False, 2),
            ("The cat, Xyzzy. Tim saw", 42, 0.9, True, 1),
        )
        if associations:
            reference, filename = association_stories, "associations.html"
            samples = (
                (association_ui.OPENING, depth.DEFAULT_SEED, 0.9, True, 2),
                (association_ui.OPENING.replace("Lily went", "Mia went"), 42, 0.6, True, 1),
                *samples[2:],
            )
        if updates:
            reference, filename = object_stories, "objects.html"
            samples = (
                (object_ui.OPENING, depth.DEFAULT_SEED, 0.9, True, 2),
                (object_ui.OPENING.replace("Mia gave", "Mia showed"), 42, 0.6, True, 1),
                *samples[2:],
            )
        if routed:
            reference, filename = expert_stories, "experts.html"
            # Exercise branches not reached by the longer story examples.
            samples += (
                ("Lucy wanted to make a cake", 12, 0.6, True, 1),
                ("Count the flowers", 42, 0.6, True, 1),
            )
        if aligned:
            reference, filename = role_stories, "roles.html"
            far = role_ui.OPENING.replace("The girl", "It was a nice day. " * 8 + "The girl")
            samples = (
                (role_ui.OPENING, depth.DEFAULT_SEED, 0.6, True, 2),
                (role_ui.OTHER, depth.DEFAULT_SEED, 0.6, True, 1),
                ("The apple was in the box. The key was in the cup. They found the apple in the", 42, 0.9, True, 1),
                (far, 12, 0.6, False, 1),
                ("Max had a drum. He gave it to Joe. Now the boy with the drum was", 12, 0.6, True, 1),
                *samples,
            )
        if replay:
            reference, filename = event_stories, "events.html"
            story = event_ui.OPENING.rsplit(".", 1)[0] + ". "
            samples = (
                (event_ui.OPENING, depth.DEFAULT_SEED, 0.6, True, 2),
                (event_ui.OTHER, depth.DEFAULT_SEED, 0.6, True, 1),
                (story + "The boy who kicked the ball was", 42, 0.6, True, 1),
                (story + "The boy who caught the ball was", 12, 0.6, True, 1),
                (story + "It was a nice day. " * 9 + "Lily got the ball from", 42, 0.6, False, 1),
                (("Ben had a ball. Max had a kite. Ben gave it to Amy. Amy gave it to Tim. "
                 "Tim gave it back. Amy gave it back. The ball was now with"), 42, 0.6, True, 1),
                ("Lily had a drum. Lily gave it to Tom. He did not give it back. The drum was with", 42, 0.6, True, 1),
                *samples[:2],
                *samples[4:6],
            )
        if locations:
            reference, filename = spatial_stories, "index.html"
            inside = spatial_ui.OPENING.replace("now at", "still inside")
            carry = "Mia put a key in a box. Tom took the box to the kitchen. "
            chain = (
                "A coin was in a cup. The cup was in a box. The box was in a bag. "
                "The bag was in a basket. Ben took the basket. He went to the park. "
            )
            samples = (
                (spatial_ui.OPENING, depth.DEFAULT_SEED, 0.6, True, 2),
                (spatial_ui.OTHER, depth.DEFAULT_SEED, 0.6, True, 1),
                (inside, 42, 0.9, True, 1),
                (carry + "He left it there. He went to the beach. The key was now in the", 12, 0.6, True, 1),
                (carry + "Tom gave it to Ann. She ran to the garden. The key was now in the", 12, 0.6, True, 1),
                (chain + "It was a nice day. " * 9 + "The coin was now at the", 12, 0.6, False, 1),
                ("Ben went to the store. He did not go to the park. Ben was still at the", 42, 0.6, True, 1),
                ("The box was in the bag. The bag was in the box. The box was now at the", 42, 0.6, True, 1),
                ("Ben took it to Ann. Ben was now at the", 42, 0.6, True, 1),
                samples[0],
                samples[7],
            )
    elif deep:
        reference, filename, samples = deep_stories, "deep.html", DEEP_SAMPLES
    elif extended:
        reference, filename, samples = long_stories, "long.html", LONG_SAMPLES
    else:
        reference, filename, samples = (
            stories,
            "sampling.html" if sample else "stories.html",
            SAMPLES,
        )
    extended = extended or deep
    sample = sample or extended
    context = long_stories.CONTEXT if extended else CONTEXT
    page = Path(page_path or filename).read_text()
    head = page.split("</head>", 1)[0].replace("#prompt", ":is(.probe,#prompt)")
    start = page[page.index('<div class="workbench">') : page.index('<p class="help"')]
    start = start.replace('id="prompt"', 'class="probe" inert').replace(
        'aria-describedby="help"', ""
    )
    end = "</div>" * start.count("<div")
    data = reference.load() if extended else checkpoint.read(stories.MODEL)
    words = data["words"]
    inputs = (words,) if deep else ([np.array(t) for t in data["tables"]], words)
    params = checkpoint.decode(data["weights"])
    rows = []
    steps = 0
    cases = (
        [(s, None, seed, t, reduce, n) for s, seed, t, reduce, n in samples]
        if sample
        else [(s, rank, None, 0, False, 2) for s, rank in CASES]
    )
    for prompt, rank, seed, temp, reduce, n in cases:
        options = (
            {
                "seed": seed,
                "temperature": temp,
                "reduce": reduce,
                "sentences": n,
                "limit": depth.LIMIT if deep else long_stories.LIMIT if extended else LONG_LIMIT,
            }
            if sample
            else {"limit": LIMIT}
        )
        trace = reference.predict(params, *inputs, prompt, rank, **options)
        steps += len(trace)
        ids = ([PAD] * context + reference.tokenize(words, prompt))[-context:]
        heads = attention_fields(params, ids, trace) if deep else None
        if history:
            prefix = ([PAD] * memory.HISTORY + reference.tokenize(words, prompt))[-memory.HISTORY :]
            heads[0].update({f"slot{i}": t for i, t in enumerate(prefix)})
            if routed:
                generated = [i for i, _, _ in trace[:-1]]
                windows = np.lib.stride_tricks.sliding_window_view(
                    np.asarray(prefix + generated), memory.HISTORY
                )
                _, _, _, cross, routes = expert_stories.analyze(params, windows)
                if aligned:
                    answers, ages, _ = role_stories.retrieve(params, windows)
                if replay:
                    people, modes, trails = event_stories.retrieve(params, windows)
                if locations:
                    places, operations, paths = spatial_stories.retrieve(params, windows)
                for k, fields in enumerate(heads):
                    if locations:
                        fields.update(spatialMode=operations[k], spatialAnswer=places[k])
                        fields.update({f"spatialPath{j}": v for j, v in enumerate(paths[k])})
                    if replay:
                        fields.update(eventMode=modes[k], eventAnswer=people[k])
                        fields.update({f"eventTrail{j}": v for j, v in enumerate(trails[k, ::-1])})
                    if aligned:
                        fields.update(roleAge=ages[k], roleAnswer=answers[k])
                    fields["route"] = routes[k]
                    for j, values in enumerate(cross[k], depth.CONTEXT - depth.WINDOWS[1]):
                        fields.update({f"cross{h}_{j}": v for h, v in enumerate(values)})
        content = checks(trace, rank, ids, head_values=heads)
        if deep:
            layers, end_layers = depth_css.layers()
            content = layers + content + end_layers
            if history:
                older, end_older = memory_css.layers()
                content = older + content + end_older
        elif sample:
            content = lookup.prompt_layers(context) + content + "</div>" * (context - 1)
        row = re.sub(r'value="[^"]+"', f'value="{prompt}"', start)
        settings = (
            f"--state:{seed};--temperature:{temp};--penalty:{PENALTY if reduce else 0}"
            if sample
            else ""
        )
        label = f"Seed {seed} · Temperature {temp}" if sample else f"Rank {rank}"
        rows.append(f'{row}<div class="engine" style="{settings}">{label} · {content}</div>{end}')
    enable = '<div hidden class="temps"><input type="radio" checked></div>' if sample else ""
    if deep:
        enable += '<input type="checkbox" id="names" hidden checked>'
    if associations:
        enable += '<input type="checkbox" id="associations" hidden checked>'
    if updates:
        enable += '<input type="checkbox" id="updates" hidden checked>'
    if routed:
        enable += '<input type="checkbox" id="experts" hidden checked>'
    if aligned:
        enable += '<input type="checkbox" id="roles" hidden checked>'
    if replay:
        enable += '<input type="checkbox" id="events" hidden checked>'
    if locations:
        enable += '<input type="checkbox" id="spatial" hidden checked>'
    html = f"""{head}
<style>
@property --ok {{syntax:"<integer>"; inherits:true; initial-value:0}}
main {{--on0:1;--on1:1;--on2:1;--on3:1}}
.workbench {{margin-top:1rem;padding-bottom:.4rem}}
.engine {{padding:8px 0;line-height:2}}
b::before {{counter-reset:token var(--winner);content:" ✗ " counter(token,word);color:#b00}}
@container style(--ok:1) {{b::before {{content:" ✓ " counter(token,word);color:#086244}}}}
</style></head><body><main>{enable}<h1>Story checks</h1>
<p>Expect {steps} green checks. Each case tests all {memory.HISTORY if history else context} input positions, the
first 1,026 probabilities and the top three IDs. Each step tests the winner and
{(sum(depth.WINDOWS) + routed * depth.WINDOWS[1]) * depth.HEADS if deep else context * 4} attention values. Absolute tolerance is 0.00005.</p>
{"".join(rows)}</main></body></html>"""
    path.write_text(html)
    print(f"Open {path} in Chrome. Expect {steps} green checks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    version = parser.add_mutually_exclusive_group()
    version.add_argument("--sample", action="store_true", help="Check the eight-token sampler")
    version.add_argument("--long", action="store_true", help="Check the 32-token model")
    version.add_argument(
        "--deep", action="store_true", help="Check both blocks of the deeper model"
    )
    version.add_argument("--memory", action="store_true", help="Check the 128-token memory model")
    version.add_argument("--associations", action="store_true", help="Check associative memory")
    version.add_argument("--objects", action="store_true", help="Check ownership changes")
    version.add_argument("--spatial", action="store_true", help="Check the location graph")
    version.add_argument("--events", action="store_true", help="Check the event log and returns")
    version.add_argument("--roles", action="store_true", help="Check actor and place retrieval")
    version.add_argument("--experts", action="store_true", help="Check the routed model")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--page", type=Path, help="Page generated with build_stories.py --out")
    args = parser.parse_args()
    label = (
        "spatial"
        if args.spatial
        else "events"
        if args.events
        else "roles"
        if args.roles
        else "experts"
        if args.experts
        else "objects"
        if args.objects
        else "associations"
        if args.associations
        else "memory"
        if args.memory
        else "deep"
        if args.deep
        else "long"
        if args.long
        else "sampling"
        if args.sample
        else "stories"
    )
    generate(
        args.out or Path(f"check-{label}.html"),
        args.sample,
        args.long,
        args.deep,
        args.memory,
        args.associations,
        args.objects,
        args.experts,
        page_path=args.page,
        aligned=args.roles,
        replay=args.events,
        locations=args.spatial,
    )
