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


# The step-zero choices share one native group with every training button.
# Switching texts (including switching back) always discards the trained run.
SAMPLE_NAMES = ("Red kite", "Blue kite", "Pets", "Bird")
PREFIXES = ("The kite", "The kite", "We love", "Once")


def slots(name, text, capacity):
    ids = model.encode(text)
    return f"--{name}Length:{len(ids)};--{name}Ready:1;" + "".join(
        f"--{name}{i}:{v};" for i, v in enumerate(ids + [0] * (capacity - len(ids)))
    )


def switches(index=None):
    prefix = "s" if index is None else f"p{index}-s"
    group = "typed-only" if index is None else f"preset-only sample-{index}"
    steps = css.STEPS if index is None else css.PRESET_STEPS
    choices = []
    for n in steps:
        label = f"Train {n} steps" if n == steps[-1] else str(n)
        selected = " checked" if index is None and n == 0 else ""
        classes = f"step{n} line{index or 0}" + (" run" if n else "")
        choices.append(
            f'<input id="{prefix}{n}" class="{classes}" type="radio" name="steps" value="{n}"{selected}>'
            f'<label for="{prefix}{n}">{label}</label>'
        )
    return f'<div class="switch {group}" role="group" aria-label="Training steps">{"".join(choices)}</div>'


def presets():
    choices, lines, rules = [], [], []
    for i, (text, title, prefix) in enumerate(
        zip(SAMPLES["corpus"], SAMPLE_NAMES, PREFIXES, strict=True)
    ):
        choices.append(f'<label for="p{i}-s0">{title}</label>')
        lines.append(f'<p class="sample-{i}">{escape(text)}</p>')
        match = f"form:has(.line{i}:checked)"
        rules.extend(
            [
                f"{match} .corpus-output{{--preset:{i};{slots('corpus', text, css.N)}}}",
                f"{match} .prompt-output{{{slots('prompt', prefix, css.C)}}}",
                f"{match} .samples label[for=p{i}-s0]{{background:white;color:var(--blue);box-shadow:0 1px 4px #25365c24}}",
                f"{match} .sample-{i}{{display:flex}}",
            ]
        )
    menu = ['<option value="auto">Match training text</option>']
    for index, text in enumerate(SAMPLES["prompt"]):
        menu.append(f'<option value="{index}">{escape(text) or "Empty"}</option>')
        rules.append(
            f"form:has(#prompt-preset option[value='{index}']:checked) .prompt-output"
            f"{{{slots('prompt', text, css.C)}}}"
        )
    picker = (
        '<div class="preset-only samples" role="group" aria-label="Training text">'
        + "".join(choices)
        + "</div>"
        + '<div class="preset-only lines">'
        + "".join(lines)
        + "</div>"
    )
    prompt = f'<select class="preset" id="prompt-preset" aria-label="Prompt">{"".join(menu)}</select>'
    return picker, prompt, "\n".join(rules)


def render():
    assert char_input.ALPHABET == model.ALPHABET
    corpus, corpus_end = char_input.field(
        "corpus", css.N, SAMPLES["corpus"][0], "Training text"
    )
    prompt, prompt_end = char_input.field(
        "prompt", css.C, SAMPLES["prompt"][0], "Prompt", minimum=0
    )
    picker, prompt_menu, fallback_rules = presets()
    start, end = frames(css.STEPS)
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
        "PRESETS": fallback_rules,
        "PRESET_RATE": str(css.PRESET_RATE),
        "CORPUS": picker + corpus,
        "CORPUS_END": corpus_end,
        "PROMPT": prompt_menu + prompt,
        "PROMPT_END": prompt_end,
        "START": start,
        "END": end,
        "SEEDS": "".join(f'<option value="{i}">{i}</option>' for i in css.SEEDS),
        "STEPS": switches() + "".join(switches(i) for i in range(len(SAMPLE_NAMES))),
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
