# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5", "fonttools==4.61.1"]
# ///
"""Build the standalone character trainer, including its two font readers."""

import argparse
from html import escape
from pathlib import Path

from learn import char_css as css
from learn import char_input
from learn import char_model as model
from learn.compiler import frames

SAMPLES = {
    "corpus": (
        "The kite is red. A ball is blue.",
        "The kite is blue. A ball is red.",
        "We love cats! We love dogs! We love cats!",
        "Once upon a time there was a little bird.",
    ),
    "prompt": ("The kite", "A ball", "We love", "Once", ""),
}


def editor(name, capacity, label):
    options = SAMPLES[name]
    opening, close = char_input.field(
        name, capacity, options[0], label, minimum=int(name == "corpus")
    )
    # WebKit cannot reliably latch a sequence of font measurements. Supply
    # just the input characters on this path. Training and decoding are shared.
    menu = "".join(
        f'<option value="{i}">{escape(text) or "Empty"}</option>'
        for i, text in enumerate(options)
    )
    preset = f'<select class="preset" id="{name}-preset" aria-label="{label}">{menu}</select>'
    rules = []
    for index, text in enumerate(options):
        ids = model.encode(text)
        props = "".join(
            f"--{name}{i}:{v};" for i, v in enumerate(ids + [0] * (capacity - len(ids)))
        )
        if name == "corpus":
            props += f"--preset:{index};"
        rules.append(
            f"form:has(#{name}-preset option[value='{index}']:checked) .{name}-output"
            f"{{--{name}Length:{len(ids)};--{name}Ready:1;{props}}}"
        )
    return preset + opening, close, "\n".join(rules)


def render():
    assert char_input.ALPHABET == model.ALPHABET
    corpus, corpus_end, samples = editor("corpus", css.N, "Training text")
    prompt, prompt_end, prompts = editor("prompt", css.C, "Prompt")
    start, end = frames(css.STEPS)
    switches = []
    for n in css.STEPS:
        label = f"Train {n} steps" if n == css.STEPS[-1] else str(n)
        switches.append(
            f'<input id="s{n}" type="radio" name="steps" value="{n}"{" checked" if not n else ""}><label for="s{n}">{label}</label>'
        )
    tape = "".join(
        f'<i style="--hit:var(--hit{i});--char:var(--c{i})"><b></b></i>'
        for i in range(css.N)
    )
    bars = "".join(
        f'<i style="--step:{i};--height:var(--L{i})"></i>'
        for i in range(css.STEPS[-1] + 1)
    )
    generation = (
        '<span class="glyph"><span class="advance">' * css.LENGTH
        + "</span></span>" * css.LENGTH
    )
    fields = {
        "MODEL": css.compile_css(),
        "READER": char_input.css(),
        "PRESETS": samples + "\n" + prompts,
        "CORPUS": corpus,
        "CORPUS_END": corpus_end,
        "PROMPT": prompt,
        "PROMPT_END": prompt_end,
        "START": start,
        "END": end,
        "SEEDS": "".join(f'<option value="{i}">{i}</option>' for i in css.SEEDS),
        "STEPS": "".join(switches),
        "SYMBOLS": " ".join(f'"{char}"' for char in model.ALPHABET),
        "ECHO_RESET": " ".join(f"e{i} var(--prompt{i})" for i in range(css.C)),
        "ECHO": " ".join(f"counter(e{i},letter)" for i in range(css.C)),
        "BARS": bars,
        "TAPE": tape,
        "GENERATION": generation,
    }
    html = Path(__file__).with_name("learn").joinpath("char.html.in").read_text()
    for name, value in fields.items():
        key = "{{" + name + "}}"
        assert html.count(key) == 1, key
        html = html.replace(key, value)
    assert "{{" not in html and "<script" not in html
    return html


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("char.html"))
    path = parser.parse_args().out
    path.write_text(render())
    print(f"Wrote {path} ({path.stat().st_size:,} bytes)")
