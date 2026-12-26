# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Build a self-contained stylesheet that trains a next-token attention head."""

import argparse
from pathlib import Path

from learn import compiler as css
from learn.reference import SHAPES, TEST, TRAIN, WORDS


def choice(name, text, values, active, *, tokens=True):
    options = "".join(
        f'<option value="{i}"{" selected" if i == active else ""}>{WORDS[i] if tokens else i}</option>'
        for i in values
    )
    return f'<select aria-label="{text}" id="{name}">{options}</select>'


def targets():
    options = "".join(
        f'<option value="{i}">{word}</option>' for i, word in enumerate(WORDS[:8])
    )
    for j in range(0, len(TRAIN), 2):
        pair = " ".join(WORDS[k] for k in TRAIN[j, :2])
        inputs = []
        for i in (j, j + 1):
            op = WORDS[TRAIN[i, 2]]
            inputs.append(
                f'<span class="edit" style="--target:var(--y{i})">'
                f'<select aria-label="Answer for {pair} {op}" id="y{i}">'
                f'<option value="auto">Use preset</option>{options}</select></span>'
            )
        yield f'<div class="pair"><span>{pair}</span>{"".join(inputs)}</div>'


def results():
    for i in range(0, len(TEST), 2):
        pair = " ".join(WORDS[k] for k in TEST[i, :2])
        cells = "".join(
            f'<span class="test" style="--target:var(--guess{j});--key:var(--expected{j});--hit:var(--hit{j})"></span>'
            for j in (i, i + 1)
        )
        yield f'<div class="pair"><span>{pair}</span>{cells}</div>'


def weights():
    index = 0
    for (rows, cols), name in zip(
        SHAPES, ("Token", "Position", "Query", "Key", "Value", "Output"), strict=True
    ):
        cells = "".join(
            f'<i style="--weight:var(--w{k})"></i>'
            for k in range(index, index + rows * cols)
        )
        yield f'<div class="matrix" style="--cols:{cols}"><span>{cells}</span>{name}</div>'
        index += rows * cols


def build(path):
    start, end = css.frames()
    sections = {
        "MODEL": css.compile_css(),
        "START": start,
        "END": end,
        "SEED": choice("seed", "Initial weights", css.SEEDS, 11, tokens=False),
        "STEPS": "".join(
            f'<input type="radio" id="s{n}" name="steps" value="{n}"{" checked" if n == 0 else ""}>'
            f'<label for="s{n}">{n}</label>'
            for n in css.STEPS
        ),
        "QUERY": "".join(
            f'<span class="pick" style="--attention:var(--a{i})">'
            + choice(name, title, (8, 9) if i == 2 else range(8), active)
            + "</span>"
            for i, (name, title, active) in enumerate(
                (
                    ("first", "First name", 0),
                    ("second", "Second name", 3),
                    ("verb", "Made-up word", 8),
                )
            )
        ),
        "TARGETS": "".join(targets()),
        "TESTS": "".join(results()),
        "BARS": "<i></i>" * (css.STEPS[-1] + 1),
        "WEIGHTS": "".join(weights()),
        "OUTPUTS": "".join(f"<li><span>{word}</span><i></i></li>" for word in WORDS),
    }
    html = Path("learn/page.html.in").read_text()
    for key, value in sections.items():
        html = html.replace("{{" + key + "}}", value)
    path.write_text(html)
    print(f"Wrote {path} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("train.html"))
    build(parser.parse_args().out)
