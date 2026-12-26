# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5", "fonttools==4.61.1"]
# ///
"""Compile a character transformer that can keep learning in the same tab."""

import argparse
from pathlib import Path

from build_char_gpt import slots
from learn import char_input
from learn import continual_css as css
from learn.char_model import ALPHABET, CONTEXT
from learn.compiler import frames

CAPACITIES = {"corpus": css.LINE, "prompt": CONTEXT}
SAMPLES = ("The kite is red.", "My cat is gray.", "A star is gold.", "Fish can swim.")
PROMPTS = ("The", "My", "A", "Fish", "The kite", "My cat", "A star", "")


def preset(name, options, label):
    tags, rules = [], []
    for i, text in enumerate(options):
        tags.append(f'<option value="{i}">{text or "Empty"}</option>')
        rules.append(
            f"form:has(#{name}-menu option[value='{i}']:checked) .{name}-output"
            f"{{{slots(name, text, CAPACITIES[name])}}}"
        )
    return (
        f'<select class="menu" id="{name}-menu" aria-label="{label}">{"".join(tags)}</select>',
        "".join(rules),
    )


def spelling(name, indexes):
    reset = " ".join(f"c{i} var(--{name}{j})" for i, j in enumerate(indexes))
    content = " ".join(
        f"counter(c{i},{'letter' if i else 'capital'})" for i in range(len(indexes))
    )
    return f"counter-reset:{reset};content:{content}"


def weights():
    # One horizontal strip per row. Use actual signed weights, including
    # intermediate checkpoints during training, with no extra hidden cells.
    strip = []
    cols = css.char.PARAMETERS // 8
    for row in range(8):
        stops = []
        for i in range(cols):
            value = f"var(--w{row * cols + i})"
            color = f"rgb(calc(105 - 155*{value}) calc(106 - 8*{value}) calc(162 + 190*{value}) / clamp(.08,abs({value})*1.65,1))"
            stops.append(f"{color} {100 * i / cols:.4f}% {100 * (i + 1) / cols:.4f}%")
        strip.append(
            f'<i style="background:linear-gradient(to right,{",".join(stops)})"></i>'
        )
    return "".join(strip)


def render():
    model, markers = css.compile_css()
    corpus, end_corpus = char_input.field(
        "corpus", css.LINE, SAMPLES[0], "New lesson", minimum=2, capacities=CAPACITIES
    )
    prompt, end_prompt = char_input.field(
        "prompt", CONTEXT, PROMPTS[0], "Prompt", minimum=0, capacities=CAPACITIES
    )
    lines, presets = preset("corpus", SAMPLES, "New lesson")
    prefixes, choices = preset("prompt", PROMPTS, "Prompt")
    start, end = frames((0, css.STEPS))
    generation = (
        '<span class="glyph"><span class="advance">' * 16 + "</span></span>" * 16
    )
    result = '<span class="readout"><span class="echo"></span>' + generation + "</span>"
    rows = []
    refs = []
    for i in reversed(range(3)):
        spell = spelling("last", range(i * css.LINE, (i + 1) * css.LINE))
        refs.append(f".probe{i} .reference::before{{{spell}}}")
        rows.append(
            f'<div class="example probe{i}">'
            f'<div class="reference"></div><div>{result}</div></div>'
        )
    fields = {
        "MODEL": model,
        "FONT": char_input.css(CAPACITIES),
        "MENUS": presets + choices,
        "CORPUS": lines + corpus,
        "CORPUS_END": end_corpus,
        "PROMPT": prefixes + prompt,
        "PROMPT_END": end_prompt,
        "START": start,
        "END": end,
        "MARKERS": markers,
        "WEIGHTS": weights(),
        "REFERENCES": "".join(refs),
        "RECALL": "".join(rows),
        "RESULT": result,
        "ECHO": spelling("echo", range(CONTEXT)),
        "SYMBOLS": " ".join(f'"{ch}"' for ch in ALPHABET),
        "CAPITALS": " ".join(f'"{ch}"' for ch in ALPHABET.upper()),
    }
    doc = Path(__file__).with_name("learn").joinpath("continual.html.in").read_text()
    for name, value in fields.items():
        key = "{{" + name + "}}"
        assert doc.count(key) == 1, key
        doc = doc.replace(key, value)
    assert "{{" not in doc and "<script" not in doc
    return doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("continual.html"))
    path = parser.parse_args().out
    path.write_text(render())
    print(f"Wrote {path} ({path.stat().st_size:,} bytes)")
