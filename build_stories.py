# /// script
# requires-python = ">=3.12"
# dependencies = ["fonttools==4.61.1"]
# ///
"""Compile eight-token input, attention and two-sentence decoding into one HTML page."""

import argparse
from base64 import b64encode
from pathlib import Path

import checkpoint
from build_sentences import PROPER, count_values, suffix_rules
from network_css import network, stylesheet
from story import (
    CONTEXT,
    LIMIT,
    MAX_CHARS,
    PAD,
    PERIOD,
    PROMPT,
    UNKNOWN,
    VOCAB,
    wordfont,
)


def reader():
    """Sequence four independent measurements, then restore the visible editor."""
    # Cascaded zero-duration transitions advance only after the previous pass
    # has run. A single keyframe animation could skip a pass on a busy frame.
    for i in range(1, 5):
        yield (
            f"@container style(--pass{i - 1}:1){{.pass{i}{{--pass{i}:1;"
            f"transition:--pass{i} 0s 32ms}}}}"
        )
    yield ".rail{--phase:calc(" + " + ".join(f"var(--pass{i})" for i in range(5)) + ")}"
    slots = [f"--slot{i}" for i in range(CONTEXT)]
    yield (
        ".capture{"
        + "".join(f"{s}:-1;" for s in slots)
        + "transition-property:"
        + ",".join(slots)
        + ";transition-delay:100000000s;"
        + "--ready:calc(sign(min("
        + ",".join(f"var({s})" for s in slots)
        + ") + 1) * max(0,var(--phase) - 4))}"
    )
    # A seven-digit registered property loses precision when substituted back
    # into math in Chrome. Split the expression before storing its two IDs.
    code = f"round(nearest,100cqi / 1ch * {wordfont.CALIBRATION},1)"
    for phase in range(1, 5):
        i = CONTEXT - 2 * phase
        delay = ",".join("0s" if k in (i, i + 1) else "100000000s" for k in range(CONTEXT))
        yield (
            f'@container style(--phase:{phase}){{#prompt{{font-feature-settings:"ccmp" 1,"ss0{phase}" 1}}'
            f".capture{{--slot{i}:round(down,{code} / {VOCAB},1);"
            f"--slot{i + 1}:mod({code},{VOCAB});transition-delay:{delay}}}}}"
        )
    for i in range(1, CONTEXT):
        yield (
            f"@container style(--c{i - 1}:0) or style(--c{i - 1}:1)"
            f"{{.seed:nth-child({i + 1})::before{{content:counter(seed,capital)}}}}"
        )
    yield ".decode{" + "".join(f"--c{i}:var(--slot{i});" for i in range(CONTEXT)) + "}"


def css(data):
    typed = {f"{prefix}{i}": "integer" for prefix in ("slot", "c") for i in range(CONTEXT)}
    typed.update({f"pass{i}": "integer" for i in range(5)})
    typed.update(
        id="integer",
        turn="integer",
        phase="integer",
        ready="integer",
        periods="integer",
        previous="integer",
    )

    def declare(name, expr, kind="number"):
        typed[name] = kind
        return f"  --{name}: {expr};"

    rules = [
        ".advance{"
        + "".join(f"--c{i}:var(--old{i + 1});" for i in range(CONTEXT - 1))
        + "--c7:var(--winner);--previous:var(--periods)}",
        f".step{{--periods:calc(var(--previous) + 1 - sign(abs(var(--winner) - {PERIOD})))}}",
        "@container style(--periods:2){.advance{content-visibility:hidden;display:inline-block;width:0;height:0}.truncated{display:none}}",
    ]
    for h in range(4):
        rules.append(f"main:has(#head{h}:checked){{--on{h}:1}}")
    rules.extend(suffix_rules(data["tables"], data["weights"], VOCAB))
    network(data["weights"], rules, declare, choices=3, exclude=(PAD, UNKNOWN))
    for i in (2, 3):
        rules.append(f"main:has(#rank{i}:checked) .first{{--winner:var(--top{i})}}")
    return stylesheet(typed, rules)


def build(dest, *, classic=False):
    data = checkpoint.read("story/model.json")
    words = data["words"]
    labels = ["·", ".", "?"] + [w.title() if w in PROPER else w for w in words[3:]]
    choices = "".join(
        f'<label style="--id:var(--top{i});--chance:var(--prob{i})">'
        f'<input type="radio" id="rank{i}" name="rank" aria-label="Choice {i}"'
        + (" checked" if i == 1 else "")
        + '><span class="choice"><b></b><i></i><em></em></span></label>'
        for i in range(1, 4)
    )
    columns = "".join(f'<span style="--id:var(--c{i})"></span>' for i in range(CONTEXT))
    heads = []
    for h in range(4):
        cells = "".join(
            f'<span class="cell" style="--a:var(--a{h}{i})"></span>' for i in range(CONTEXT)
        )
        heads.append(
            f'<label class="head"><span><input type="checkbox" id="head{h}" checked>Head {h + 1}</span>{cells}</label>'
        )
    suffix = '<span class="glyph"></span><span class="truncated" title="Generation limit reached">…</span>'
    for _ in range(LIMIT - 1):
        suffix = (
            '<span class="glyph"></span><span class="advance"><span class="reveal"><span class="step">'
            + suffix
            + "</span></span></span>"
        )
    count = sum(count_values(x["values"]) for x in data["weights"].values())
    fields = {
        "STORIES_LINK": '<a href="index.html">Stories</a><strong aria-current="page">Two sentences</strong>' if classic else '<strong aria-current="page">Stories</strong>',
        "MODEL": css(data),
        "READER": "\n".join(reader()),
        "LABELS": " ".join(f'"{w}"' for w in labels),
        "NEXT": " ".join(f'" {w}"' for w in labels[2:]),
        "CAPS": " ".join(f'" {w.title()}"' for w in labels[2:]),
        "PREFIX": "".join(
            f'<span class="seed" style="--id:var(--c{i})"></span>' for i in range(CONTEXT)
        ),
        "SUFFIX": suffix,
        "COLUMNS": columns,
        "HEADS": "".join(heads),
        "CHOICES": choices,
        "COUNT": f"{count:,}",
        "LIMIT": LIMIT,
        "FONT": b64encode(wordfont.build_font(words)).decode("ascii"),
        "PATTERN": PROMPT,
        "MAX_CHARS": MAX_CHARS,
        "WORDS": " · ".join(sorted(labels[3:], key=str.lower)),
    }
    page = Path("story/page.html.in").read_text()
    for key, value in fields.items():
        page = page.replace("{{" + key + "}}", str(value))
    if "{{" in page:
        raise ValueError("Missing template value")
    dest.write_text(page)
    print(f"Wrote {dest} ({dest.stat().st_size:,} bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Only build the current homepage at this path")
    args = parser.parse_args()
    build(args.out or Path("index.html"))
    if not args.out:
        build(Path("stories.html"), classic=True)
