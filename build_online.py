# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5", "fonttools==4.61.1"]
# ///
"""Build a standalone CSS online learning experiment."""

import argparse
from pathlib import Path

from learn import char_input, online_css
from learn.online_model import ALPHABET, WIDTH, D, padded

NAMES = (
    "Lily",
    "Max",
    "Mia",
    "Ben",
    "Ava",
    "Noah",
    "Sam",
    "Ivy",
    "Theo",
    "Zoe",
    "Kai",
    "Ada",
)
OBJECTS = (
    "kite",
    "ball",
    "apple",
    "moon",
    "sun",
    "book",
    "shell",
    "lamp",
    "hat",
    "star",
    "drum",
    "key",
)
FIELDS = {
    "cue": ("Name", NAMES),
    "target": ("Object", OBJECTS),
    "ask": ("Ask about", NAMES),
}
CAPACITIES = {name: WIDTH for name in FIELDS}


def menu(name, label, choices):
    options, rules = [], []
    for i, text in enumerate(choices):
        options.append(f'<option value="{i}">{text}</option>')
        ids = "".join(f"--{name}{j}:{v};" for j, v in enumerate(padded(text)))
        rules.append(
            f'form:has(#{name}Menu option[value="{i}"]:checked) .{name}-output{{--{name}Ready:1;{ids}}}'
        )
    return (
        f'<select class="menu" id="{name}Menu" aria-label="{label}">{"".join(options)}</select>',
        "\n".join(rules),
    )


def spell(name, letter):
    reset = " ".join(f"l{i} var(--{name}{letter}{i})" for i in range(WIDTH))
    # Safari can capitalize individual counters in the middle of a word.
    # Give only the first character of the name a capitalized alphabet.
    first = "initial-letter" if not letter else "letter"
    return (
        f".{name}{letter}::before{{counter-reset:{reset};content:counter(l0,{first}) "
        + " ".join(f"counter(l{i},letter)" for i in range(1, WIDTH))
        + "}"
    )


def render():
    network, markers = online_css.compile_css()
    assert ALPHABET == char_input.ALPHABET
    fields = {
        "MATH": network,
        "MARKERS": markers,
        "FONT": char_input.css(CAPACITIES, box="left:var(--left);width:var(--field);"),
        "SYMBOLS": " ".join(f'"{ch}"' for ch in ALPHABET),
        "CAPITALS": " ".join(f'"{ch}"' for ch in ALPHABET.upper()),
        "SPELL": "\n".join(
            [spell("cue", "Letter"), spell("ask", ""), spell("ask", "Letter")]
        ),
        "ACTIONS": "".join(
            f'<div class="teach-{key.lower()}"><input type="radio" name="step" id="teach{key}">'
            f'<label for="teach{key}"><span class="teach">Teach</span><span class="replace">Update</span>'
            '<span class="recorded">✓ Learned</span><span class="busy">Teaching…</span></label></div>'
            for key in ("A", "B")
        ),
        "GRID": "".join(
            f'<i style="--v:var(--w{k}_{j})"></i>'
            for k in range(WIDTH)
            for j in range(D)
        ),
        "COLS": str(D),
    }
    rules = []
    for name, (label, options) in FIELDS.items():
        start, end = char_input.field(
            name, WIDTH, options[0], label, capacities=CAPACITIES
        )
        picker, css = menu(name, label, options)
        rules.append(css)
        fields[name.upper()] = start
        fields[name.upper() + "_END"] = end
        fields[name.upper() + "_MENU"] = picker
    fields["MENUS"] = "\n".join(rules)
    doc = Path(__file__).with_name("learn").joinpath("online.html.in").read_text()
    for name, value in fields.items():
        key = "{{" + name + "}}"
        assert doc.count(key) == 1, key
        doc = doc.replace(key, value)
    assert "{{" not in doc and "<script" not in doc
    return doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("online.html"))
    path = parser.parse_args().out
    path.write_text(render())
    print(f"Wrote {path} ({path.stat().st_size:,} bytes)")
