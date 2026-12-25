# /// script
# requires-python = ">=3.12"
# dependencies = ["fonttools==4.61.1"]
# ///
"""Convert a trained network into a standalone page. No answer strings are emitted."""

import argparse
from base64 import b64encode
from pathlib import Path
from string import ascii_lowercase

import checkpoint
import typing_input
from network_css import network, packed_weights, stylesheet
from typefont import build_font

Q = checkpoint.read()
P = {name: entry["values"] for name, entry in Q.items()}
BANKS = sum(name.startswith("pair") for name in P)

T, V, H = len(P["pos"]), len(P["out"]), len(P["pos"][0])
STEPS = 12
TAPS = 8
ALPH = "." + ascii_lowercase
typed = {}
rules = []


def register(name, kind="number"):
    typed[name] = kind


def declare(name, expr, kind="number"):
    register(name, kind)
    return f"  --{name}: {expr};"


def input_rules():
    for h in range(H):
        rules.append(f"form:has(#head{h}:checked) {{ --on{h}: 1 }}")
    for i in range(TAPS):
        for j, ch in enumerate(ascii_lowercase, 1):
            rules.append(f".decode:has(#key{i}{ch}:checked) {{ --tap{i}: {j} }}")
    rules.append(".decode {")
    for block, name in enumerate(("typed", "typed2")):
        register(name, "integer")
        count = " + ".join(f"sign(max(0, var(--{name}) - {V**i - 1}))" for i in range(4))
        rules.append(declare(f"len{block + 1}", f"calc({count})", "integer"))
        for i in range(4):
            rules.append(
                declare(
                    f"letter{4 * block + i}",
                    f"mod(round(down, var(--{name}) / {V**i}, 1), 27)",
                    "integer",
                )
            )
    rules.append(declare("len", "calc(var(--len1) + var(--len2))", "integer"))
    taps = " + ".join(f"sign(var(--tap{i},0))" for i in range(TAPS))
    rules.append(declare("used", f"calc(var(--len) + {taps})", "integer"))
    # Keep two 4-digit base-27 words. An 8-digit number loses low bits in CSS.
    rules.append(declare("left", "calc(var(--typed) * pow(27, 4 - var(--len1)))", "integer"))
    rules.append(declare("shift", "pow(27, var(--len2))", "integer"))
    rules.append(
        declare("older0", "calc(mod(var(--left), var(--shift)) * 531441 / var(--shift))", "integer")
    )
    rules.append(
        declare(
            "newer0",
            "calc(round(down, var(--left) / var(--shift), 1) + var(--typed2) * 531441 / var(--shift))",
            "integer",
        )
    )
    for i in range(TAPS):
        for group, next_digit in (
            ("older", f"mod(var(--newer{i}),27)"),
            ("newer", f"var(--tap{i},0)"),
        ):
            prior = f"var(--{group}{i})"
            new = f"round(down, {prior} / 27, 1) + 19683 * {next_digit}"
            expr = f"calc({prior} + sign(var(--tap{i},0)) * ({new} - {prior}))"
            rules.append(declare(f"{group}{i + 1}", expr, "integer"))
    for t in range(T):
        word = "older" if t < 4 else "newer"
        rules.append(
            declare(
                f"c{t}", f"mod(round(down, var(--{word}{TAPS}) / {V ** (t % 4)}, 1), 27)", "integer"
            )
        )
    rules.append("}")
    carry = " ".join(f"--c{i}:var(--old{i + 1});" for i in range(T - 1))
    rules.append(".advance { " + carry + f" --c{T - 1}:var(--winner) }}")
    # Keep the container in the style tree. Reattaching a display:none subtree
    # can revive stale token lookups after a head toggle in Chromium 152.
    rules.append(
        "@container style(--winner: 0) { .advance { content-visibility:hidden;"
        " display:inline-block; width:0; height:0 } }"
    )


def pair_rules():
    # Only three rows out of 2,187 are selected at any step. Test the older
    # letter first, so the browser can skip whole groups of 27 inner tests.
    for i in range(BANKS):
        rows = P[f"pair{i}"]
        for earlier in range(V):
            rules.append(f"@container style(--c{T - i - 2}: {earlier}) {{")
            for later in range(V):
                declarations = packed_weights(i, rows[earlier * V + later])
                rules.append(
                    f" @container style(--c{T - i - 1}: {later}) {{ .step {{{declarations}}} }}"
                )
            rules.append("}")


def css():
    typed.clear()
    rules.clear()
    input_rules()
    pair_rules()
    network(Q, rules, declare)
    return stylesheet(typed, rules)


def keyboard():
    parts = []
    for t in range(TAPS):
        parts.append(
            f'<div class="keys k{t}"><input class="blank" type="radio" id="blank{t}" name="s{t}" checked hidden>'
        )
        for i, row in enumerate(["qwertyuiop", "asdfghjkl", "zxcvbnm"]):
            parts.append('<div class="row">')
            for c in row:
                parts.append(
                    f'<label class="key" style="--chance:var(--p{ALPH.index(c)})"><input name="s{t}" id="key{t}{c}" type="radio" value="{c}">{c}</label>'
                )
            if t > 0 and i == 2:
                parts.append(
                    f'<label class="key erase" for="blank{t - 1}" aria-label="Delete last tap">⌫</label>'
                )
            parts.append("</div>")
        parts.append("</div>")
    return "\n".join(parts)


def render(template, **values):
    source = Path(template).read_text()
    for name, value in values.items():
        source = source.replace("{{" + name + "}}", str(value))
    if "{{" in source:
        raise ValueError(f"Unfilled placeholder in {template}")
    return "\n".join(line.rstrip() for line in source.split("\n"))


def build(out_dir, steps):
    letters = " ".join(f'"{ch}"' for ch in ascii_lowercase)
    bars = "".join(
        f'<div class="bar" style="--prob:var(--p{i})"><b>{ch if i else "end"}</b><span></span><em></em></div>'
        for i, ch in enumerate(ALPH)
    )
    cols = "".join(f'<span class="col" style="--id:var(--c{t})"></span>' for t in range(T))
    heads = []
    for h in range(H):
        cells = "".join(f'<span class="cell" style="--a:var(--a{h}{t})"></span>' for t in range(T))
        heads.append(
            f'<label class="head"><span><input type="checkbox" id="head{h}" checked>Head {h + 1}</span>{cells}</label>'
        )
    out = '<span class="glyph"></span>'
    for _ in range(steps - 1):
        out = f'<span class="glyph"></span><span class="advance"><span class="step">{out}</span></span>'
    ids = [f"var(--letter{t})" for t in range(T)] + [f"var(--tap{i},0)" for i in range(TAPS)]
    reset = " ".join(f"l{i} {value}" for i, value in enumerate(ids))
    content = " ".join(f"counter(l{i},letter)" for i in range(len(ids)))
    prefix = f"counter-reset:{reset};content:{content}"
    model = css()

    def count(value):
        return sum(map(count, value)) if isinstance(value, list) else 1

    out_dir.mkdir(parents=True, exist_ok=True)
    for with_field in (True, False):
        instrument = render(
            "instrument.html.in",
            LABELS=typing_input.LABELS if with_field else "",
            TARGET='for="type" ' if with_field else "",
            SUFFIX=out,
            COMPLETE='<label class="complete"><input type="checkbox" id="complete" checked>Finish word</label>'
            if steps > 1
            else "<small>One step</small>",
            KEYS=keyboard(),
            BARS=bars,
            COLS=cols,
            HEADS="\n".join(heads),
        )
        style = render(
            "instrument.css.in",
            PREFIX=prefix,
            CURSOR="text" if with_field else "default",
            HEIGHT="clamp(96px,14vh,134px)" if with_field else "105px",
            HINT="Type up to four letters or tap the keys"
            if with_field
            else "Tap a letter to start a word",
        )
        fields = {"LETTERS": letters, "INSTRUMENT": instrument, "STYLE": style, "MODEL": model}
        if with_field:
            fields.update(
                OPEN=typing_input.OPEN,
                CLOSE=typing_input.CLOSE,
                INPUT_STYLE=typing_input.STYLE,
                FONT=b64encode(build_font()).decode("ascii"),
                GENERATION=f"and suggests up to {steps} more. Turn off <b>Finish word</b> for a single prediction."
                if steps > 1
                else "and predicts one next character.",
                COUNT=f"{sum(map(count, P.values())):,}",
            )
        name = "index.html" if with_field else "tap.html"
        template = "page.html.in" if with_field else "tap.html.in"
        dest = out_dir / name
        dest.write_text(render(template, **fields))
        print(f"Wrote {dest} ({dest.stat().st_size:,} bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("."))
    parser.add_argument(
        "--steps", type=int, default=STEPS, help="maximum generated tokens, including stop"
    )
    args = parser.parse_args()
    if not 1 <= args.steps <= 32:
        parser.error("Use 1 to 32 generation steps per page.")
    build(args.out_dir, args.steps)
