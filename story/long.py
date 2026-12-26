"""Shared constants and checkpoint loading for the 32-token model."""

import hashlib
from itertools import chain
from pathlib import Path

import checkpoint

CONTEXT = 32
MAX_CHARS = 480
LIMIT = 96
BASE = Path("story/model.json")
MODEL = Path("story/long.json")


def load():
    """Overlay fine-tuned tensors while keeping the frozen tables in one place."""
    extra = checkpoint.read(MODEL)
    if extra["base"] != hashlib.sha256(BASE.read_bytes()).hexdigest():
        raise ValueError("Long-context weights need their original Stories checkpoint")
    data = checkpoint.read(BASE)
    data["weights"].update(extra["weights"])
    return data


def memory(weights):
    """Record last occurrence in the projection lookup, then advance one clock."""
    yield f".engine{{--window:{CONTEXT}}}"
    for i in range(CONTEXT - 1):
        yield f".slot{i}{{--position:{i}}}"
    yield f".first{{--position:{CONTEXT - 1}}}"
    yield ".step{--priorPosition:var(--position)}.advance{--position:calc(var(--priorPosition) + 1)}"
    # The comparison uses the same 32-position model with 24 padding slots.
    # Replace the cached projections exactly where an older word would enter
    # the masked part of the window. Subsequent shifts carry this padding.
    boundary = CONTEXT - 8 - 1
    short = "main:has(#short:checked)"
    yield short + "{--short:1}"
    yield short + " .engine{--window:8}"
    blank = "".join(f"--c{i}:0;" for i in range(boundary + 1))
    yield short + " .decode{" + blank + "}"
    yield short + f" .advance{{--c{boundary}:0}}"
    pad = "".join(
        f"--{key}{boundary}_{j}:{v};"
        for key in ("k", "v")
        for j, v in enumerate(chain.from_iterable(weights[key]["values"][0]))
    )
    yield short + " .step:not(.first){" + pad + "}"


def customize(fields):
    """Add the context comparison and an eight-column view of the four heads."""
    fields.update(
        TITLE="Long stories",
        WINDOW="32",
        PASS_COUNT="16",
        OPENING="Lily had a blue ball. One day she went to the park and lost her",
        MAX_CHARS=MAX_CHARS,
        HELP="Try switching context from 32 tokens to 8. Each word or period is one token.",
        STORIES_LINK='<a href="index.html">Stories</a><strong aria-current="page">Long stories</strong>',
        TRAINING="The model was fine-tuned on passages from",
        TOKEN_LABEL="<b>1</b> token",
        ONE_LABEL="<b>1</b> sentence",
        TWO_LABEL="<b>2</b> sentences",
        LONG='<label><input type="radio" id="long" name="mode"><span><b>4</b> sentences</span></label>'
        '<label><input type="radio" id="chapter" name="mode"><span><b>8</b> sentences</span></label>',
        PREFIX="".join(
            f'<span class="seed" style="--id:var(--slot{i})"></span>' for i in range(CONTEXT)
        ),
    )
    fields["WINDOW_SWITCH"] = (
        '<div class="window" role="radiogroup" aria-label="Context length"><b>Context</b>'
        '<label><input id="short" type="radio" name="window" aria-label="8 tokens"><span>8</span></label>'
        '<label><input id="full" type="radio" name="window" aria-label="32 tokens" checked><span>32</span></label>'
        "</div>"
    )
    groups = []
    rules = []
    for start in range(0, CONTEXT, 8):
        groups.append(
            f'<label><input type="radio" id="from{start}" name="positions"'
            + (" checked" if start == CONTEXT - 8 else "")
            + f"><span>{start + 1}–{start + 8}</span></label>"
        )
        rules.append(
            f"section:has(#from{start}:checked) .matrix :is(.columns,.head)>span"
            f":nth-child(n+{start + 2}):nth-child(-n+{start + 9}){{display:block}}"
        )
    fields["ATTENTION"] = (
        '<div class="attention-title"><h2>Attention</h2>'
        '<div class="positions" role="radiogroup" aria-label="Input positions">'
        + "".join(groups)
        + "</div></div><p>Position 32 is the newest token. Dots are empty slots. Toggle a head to see its effect.</p>"
    )
    fields["EXTRA_CONTROLS"] = " + 512 * var(--short,0)"
    fields["SAMPLING_CSS"] += Path("story/long.css").read_text() + "\n".join(rules)
