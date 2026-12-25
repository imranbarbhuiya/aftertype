# /// script
# requires-python = ">=3.12"
# dependencies = ["fonttools==4.61.1"]
# ///
"""Convert a trained network into a standalone page. No answer strings are emitted."""
from pathlib import Path
from string import ascii_lowercase
import json
from base64 import b64encode
from typefont import build_font

P = json.loads(Path("weights.json").read_text())
T, V, H, D, F = len(P["pos"]), len(P["out"]), len(P["pos"][0]), len(P["q"][0][0]), len(P["bias"])
C = H * D
STEPS = 8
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
    return " + ".join(f"{prop(n)} * {w}" for n,w in zip(names,weights,strict=True))


def total(names):
    return " + ".join(map(prop,names))


def maximum(names):
    return "max(" + ", ".join(map(prop,names)) + ")"


def css():
    for h in range(H):
        rules.append(f"form:has(#head{h}:checked) {{ --on{h}: 1 }}")
    for i in range(TAPS):
        for j,ch in enumerate(ascii_lowercase,1):
            rules.append(f".decode:has(#key{i}{ch}:checked) {{ --tap{i}: {j} }}")
    rules.append(".decode {")
    rules.append(declare("typed", "round(nearest, 100cqi / 4px, 1)", "integer"))
    count = " + ".join(f"sign(max(0, var(--typed) - {27**p-1}))" for p in range(T))
    rules.append(declare("len", f"calc({count})","integer"))
    taps = " + ".join(f"sign(var(--tap{i},0))" for i in range(TAPS))
    rules.append(declare("used",f"calc(var(--len) + {taps})","integer"))
    rules.append(declare("pack0","calc(var(--typed) * pow(27, 4 - var(--len)))","integer"))
    for t in range(T):
        rules.append(declare(f"letter{t}",f"mod(round(down, var(--typed) / {27**t}, 1), 27)","integer"))
    # Drop the oldest base-27 digit and shift in the new key. Keep all words
    # below 27**4, where individual integers are exactly representable.
    for i in range(TAPS):
        prior = f"var(--pack{i})"
        new = f"round(down, {prior} / 27, 1) + 19683 * var(--tap{i},0)"
        expr = f"calc({prior} + sign(var(--tap{i},0)) * ({new} - {prior}))"
        rules.append(declare(f"pack{i+1}",expr,"integer"))
    for t in range(T):
        rules.append(declare(f"c{t}",f"mod(round(down, var(--pack{TAPS}) / {27**t}, 1), 27)","integer"))
    rules.append("}")
    # A new context inherits the shifted IDs from the preceding model pass.
    rules.append(".advance { --c0: var(--old1); --c1: var(--old2); --c2: var(--old3); --c3: var(--winner) }")
    rules.append("@container style(--winner: 0) { .advance { display: none } }")
    rules.append("/* Four one-hot lookups. Only the newest token supplies the query. */")
    for t in range(T):
        for i in range(V):
            rules.append(f"@container style(--c{t}: {i}) {{ .step {{")
            for key in ("k","v","q") if t==T-1 else ("k","v"):
                flat = sum(P[key][i],[])
                prefix = key if key=="q" else f"{key}{t}_"
                rules.append("  " + " ".join(f"--{prefix}{j}:{v};" for j,v in enumerate(flat)))
            if t == T-1:
                rules.append("  " + " ".join(f"--skip{j}:{v};" for j,v in enumerate(P["skip"][i])))
            rules.append("} }")
    rules.append("""
/* The same declarations run on all eight nested .step elements. */
.step {
  --old1: var(--c1); --old2: var(--c2); --old3: var(--c3);
  /* Softmax over positions, independently per head. */""")
    for h in range(H):
        for t in range(T):
            dot = " + ".join(f"var(--q{j}) * var(--k{t}_{j})" for j in range(h*D,(h+1)*D))
            rules.append(declare(f"s{h}{t}",f"calc(({dot}) / sqrt({D}) + {P['pos'][t][h]})"))
        rules.append(declare(f"peak{h}",maximum(f"s{h}{t}" for t in range(T))))
        for t in range(T):
            rules.append(declare(f"e{h}{t}",f"exp(var(--s{h}{t}) - var(--peak{h}))"))
        rules.append(declare(f"sum{h}",f"calc({total(f'e{h}{t}' for t in range(T))})"))
        for t in range(T):
            rules.append(declare(f"a{h}{t}",f"calc(var(--e{h}{t}) / var(--sum{h}))"))
    rules.append("  /* Concatenate attention outputs and add the most recent token embedding. */")
    for j in range(C):
        h = j // D
        expr = " + ".join(f"var(--a{h}{t}) * var(--v{t}_{j})" for t in range(T))
        rules.append(declare(f"x{j}",f"calc(var(--skip{j}) + var(--on{h},0) * ({expr}))"))
    rules.append("  /* ReLU feed-forward layer. */")
    x = [f"x{j}" for j in range(C)]
    for j, col in enumerate(zip(*P['up'])):
        rules.append(declare(f"h{j}",f"max(0, {P['bias'][j]} + {weighted(x,col)})"))
    rules.append("  /* Residual readout and deterministic argmax. Ties favor lower token IDs. */")
    for j, col in enumerate(zip(*P['down'])):
        terms = []
        for off in range(0,F,32):
            name = f"part{j}_{off}"
            terms.append(name)
            dot = weighted([f"h{i}" for i in range(off,off+32)], col[off:off+32])
            rules.append(declare(name,f"calc({dot})"))
        skip = weighted(x,[row[j] for row in P["direct"]])
        rules.append(declare(f"z{j}",f"calc({P['out'][j]} + {skip} + {total(terms)})"))
    rules.append(declare("best",maximum(f"z{i}" for i in range(V))))
    penalty = ", ".join(f"{i} + 27 * sign(var(--best) - var(--z{i}))" for i in range(V))
    rules.append(declare("winner",f"min({penalty})","integer"))
    rules.append("}\n.first { /* Only the visible next-token distribution needs a final softmax. */")
    for i in range(V):
        rules.append(declare(f"w{i}",f"exp(var(--z{i}) - var(--best))"))
    rules.append(declare("den",f"calc({total(f'w{i}' for i in range(V))})"))
    for i in range(V):
        rules.append(declare(f"p{i}",f"calc(var(--w{i}) / var(--den))"))
    rules.append("}")
    registers = [f'@property --{name} {{ syntax:"<{kind}>"; inherits:true; initial-value:0 }}' for name,kind in typed.items()]
    return "\n".join(registers + rules)


def keyboard():
    parts = []
    for t in range(TAPS):
        parts.append(f'<div class="keys k{t}"><input class="blank" type="radio" id="blank{t}" name="s{t}" checked hidden>')
        for i, row in enumerate(["qwertyuiop","asdfghjkl","zxcvbnm"]):
            parts.append('<div class="row">')
            for c in row:
                parts.append(f'<label class="key" style="--chance:var(--p{ALPH.index(c)})"><input name="s{t}" id="key{t}{c}" type="radio" value="{c}">{c}</label>')
            if t>0 and i==2:
                parts.append(f'<label class="key erase" for="blank{t-1}" aria-label="Delete last tap">⌫</label>')
            parts.append('</div>')
        parts.append('</div>')
    return "\n".join(parts)


def build():
    letters = " ".join(f'"{ch}"' for ch in ascii_lowercase)
    bars = "".join(f'<div class="bar" style="--prob:var(--p{i})"><b>{ch if i else "end"}</b><span></span><em></em></div>' for i,ch in enumerate(ALPH))
    cols = "".join(f'<span class="col" style="--id:var(--c{t})"></span>' for t in range(T))
    heads = []
    for h in range(H):
        cells = "".join(f'<span class="cell" style="--a:var(--a{h}{t})"></span>' for t in range(T))
        heads.append(f'<label class="head"><span><input type="checkbox" id="head{h}" checked>Head {h+1}</span>{cells}</label>')
    out = '<span class="glyph"></span>'
    for _ in range(STEPS-1):
        out = f'<span class="glyph"></span><span class="advance"><span class="step">{out}</span></span>'
    ids = [f"var(--letter{t})" for t in range(T)] + [f"var(--tap{i},0)" for i in range(TAPS)]
    reset = " ".join(f"l{i} {value}" for i,value in enumerate(ids))
    content = " ".join(f"counter(l{i},letter)" for i in range(len(ids)))
    prefix = f"counter-reset:{reset};content:{content}"
    page = Path("page.html.in").read_text()
    fields = dict(FONT=b64encode(build_font()).decode("ascii"), MODEL=css(), LETTERS=letters,
                  KEYS=keyboard(), PREFIX=prefix, BARS=bars, COLS=cols, HEADS="\n".join(heads), SUFFIX=out)
    for key,value in fields.items():
        page = page.replace("{{"+key+"}}",value)
    Path("index.html").write_text(page)


if __name__ == "__main__":
    build()
