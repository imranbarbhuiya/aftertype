# /// script
# requires-python = ">=3.12"
# dependencies = ["fonttools==4.61.1"]
# ///
"""Convert a trained network into a standalone page. No answer strings are emitted."""

import argparse
from base64 import b64encode
from itertools import chain
from pathlib import Path
from string import ascii_lowercase

import checkpoint
import typing_input
from typefont import build_font

Q = checkpoint.read()
P = {name: entry["values"] for name, entry in Q.items()}
BANKS = sum(name.startswith("pair") for name in P)

T, V, H, D, F = len(P["pos"]), len(P["out"]), len(P["pos"][0]), len(P["q"][0][0]), len(P["bias"])
C = H * D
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


def prop(n):
    return f"var(--{n})"


def weighted(names, weights):
    return " + ".join(f"{prop(n)} * {w}" for n, w in zip(names, weights, strict=True))


def total(names):
    return " + ".join(map(prop, names))


def maximum(names):
    return "max(" + ", ".join(map(prop, names)) + ")"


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
                values = rows[earlier * V + later]
                # Pack three signed weights in each exactly representable 24-bit integer.
                packed = [
                    sum((v + 127) << (8 * k) for k, v in enumerate(values[start : start + 3]))
                    for start in range(0, F, 3)
                ]
                declarations = "".join(f"--{chr(65 + i)}{j}:{n};" for j, n in enumerate(packed))
                rules.append(
                    f" @container style(--c{T - i - 1}: {later}) {{ .step {{{declarations}}} }}"
                )
            rules.append("}")


def css():
    typed.clear()
    rules.clear()
    input_rules()
    pair_rules()
    rules.append("/* One-hot token projections. Only the newest token supplies the query. */")
    for t in range(T):
        for i in range(V):
            rules.append(f"@container style(--c{t}: {i}) {{ .step {{")
            for key in ("k", "v", "q") if t == T - 1 else ("k", "v"):
                flat = chain.from_iterable(P[key][i])
                prefix = key if key == "q" else f"{key}{t}_"
                rules.append("  " + " ".join(f"--{prefix}{j}:{v};" for j, v in enumerate(flat)))
            if t == T - 1:
                rules.append("  " + " ".join(f"--skip{j}:{v};" for j, v in enumerate(P["skip"][i])))
            rules.append("} }")
    rules.append("/* Each nested .step reuses this block. */\n.step {")
    rules.append("  " + " ".join(f"--old{i}:var(--c{i});" for i in range(1, T)))
    rules.append("  /* Softmax over positions, independently per head. */")
    qk = [
        a * b
        for a, b in zip(
            chain.from_iterable(Q["q"]["scale"]), chain.from_iterable(Q["k"]["scale"]), strict=True
        )
    ]
    for h in range(H):
        for t in range(T):
            dot = " + ".join(
                f"var(--q{j}) * var(--k{t}_{j}) * {qk[j]:.10g}" for j in range(h * D, (h + 1) * D)
            )
            rules.append(declare(f"s{h}{t}", f"calc(({dot}) / sqrt({D}) + {P['pos'][t][h]})"))
        rules.append(declare(f"peak{h}", maximum(f"s{h}{t}" for t in range(T))))
        for t in range(T):
            rules.append(declare(f"e{h}{t}", f"exp(var(--s{h}{t}) - var(--peak{h}))"))
        rules.append(declare(f"sum{h}", f"calc({total(f'e{h}{t}' for t in range(T))})"))
        for t in range(T):
            rules.append(declare(f"a{h}{t}", f"calc(var(--e{h}{t}) / var(--sum{h}))"))
    rules.append("  /* Concatenate attention outputs and add the most recent token embedding. */")
    for j in range(C):
        h = j // D
        expr = " + ".join(f"var(--a{h}{t}) * var(--v{t}_{j})" for t in range(T))
        rules.append(
            declare(
                f"x{j}",
                f"calc(var(--skip{j}) * {Q['skip']['scale'][j]:.10g} + var(--on{h},0) * {Q['v']['scale'][h][j % D]:.10g} * ({expr}))",
            )
        )
    rules.append("  /* ReLU feed-forward layer. */")
    x = [f"x{j}" for j in range(C)]
    for j, col in enumerate(zip(*P["up"])):
        local = " + ".join(
            f"(mod(round(down,var(--{chr(65 + i)}{j // 3}) / {256 ** (j % 3)},1),256) - 127) * {Q[f'pair{i}']['scale'][j]:.10g}"
            for i in range(BANKS)
        )
        rules.append(
            declare(
                f"h{j}",
                f"max(0, {P['bias'][j]} + {local} + ({weighted(x, col)}) * {Q['up']['scale'][j]:.10g})",
            )
        )
    rules.append("  /* Residual readout and deterministic argmax. Ties favor lower token IDs. */")
    for j, col in enumerate(zip(*P["down"])):
        terms = []
        for off in range(0, F, 32):
            name = f"part{j}_{off}"
            terms.append(name)
            dot = weighted([f"h{i}" for i in range(off, off + 32)], col[off : off + 32])
            rules.append(declare(name, f"calc({dot})"))
        skip = weighted(x, [row[j] for row in P["direct"]])
        rules.append(
            declare(
                f"z{j}",
                f"calc({P['out'][j]} + ({skip}) * {Q['direct']['scale'][j]:.10g} + ({total(terms)}) * {Q['down']['scale'][j]:.10g})",
            )
        )
    rules.append(declare("best", maximum(f"z{i}" for i in range(V))))
    penalty = ", ".join(f"{i} + 27 * sign(var(--best) - var(--z{i}))" for i in range(V))
    rules.append(declare("winner", f"min({penalty})", "integer"))
    rules.append(
        "}\n.first { /* Only the visible next-token distribution needs a final softmax. */"
    )
    for i in range(V):
        rules.append(declare(f"w{i}", f"exp(var(--z{i}) - var(--best))"))
    rules.append(declare("den", f"calc({total(f'w{i}' for i in range(V))})"))
    for i in range(V):
        rules.append(declare(f"p{i}", f"calc(var(--w{i}) / var(--den))"))
    rules.append("}")
    registers = [
        f'@property --{name} {{ syntax:"<{kind}>"; inherits:true; initial-value:0 }}'
        for name, kind in typed.items()
    ]
    return "\n".join(registers + rules)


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
