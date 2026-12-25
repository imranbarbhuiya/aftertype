# /// script
# requires-python = ">=3.12"
# dependencies = ["fonttools==4.61.1"]
# ///
"""Compile the sentence checkpoint to a single offline HTML page."""

import argparse
from base64 import b64encode
from collections import defaultdict
from pathlib import Path

import checkpoint
from network_css import network, packed_weights, stylesheet
from sentence import CHOICES, CONTEXT, LIMIT, ORDERS, VOCAB, wordfont

STARTERS = ("The sun", "One day", "A big", "They", "I", "The cat")
PROPER = {
    "i",
    "tim",
    "lily",
    "tom",
    "max",
    "sue",
    "ben",
    "sam",
    "mia",
    "lucy",
    "bob",
    "amy",
    "anna",
    "sara",
}


def suffix_rules(tables, weights, vocab=VOCAB):
    # Group by the latest word, then check the older token IDs individually.
    by_word = defaultdict(list)
    defaults = []
    for i, (n, table) in enumerate(zip(ORDERS, tables, strict=True)):
        rows = weights[f"pair{i}"]["values"]
        defaults.append(packed_weights(i, rows[0]))
        for key, row in zip(table, rows[1:], strict=True):
            older, last = divmod(key, vocab)
            query = f"style(--c6:{older % vocab})"
            if n == 3:
                query += f" and style(--c5:{older // vocab})"
            by_word[last].append(f"@container {query}{{.step{{{packed_weights(i, row)}}}}}")
    # Each step must reset both tables, even if its parent found a match.
    yield ".step{" + "".join(defaults) + "}"
    for last, group in sorted(by_word.items()):
        yield f"@container style(--c7:{last}){{" + "".join(group) + "}"


def encode(words, text):
    ids = [words.index(word) + 1 for word in text.lower().split()]
    return ids[0] + (wordfont.BASE * ids[1] if len(ids) == 2 else 0)


def css(data):
    words = data["words"]
    typed = {f"c{i}": "integer" for i in range(CONTEXT)}
    typed.update(code="integer", firstID="integer", secondID="integer")

    def declare(name, expr, kind="number"):
        typed[name] = kind
        return f"  --{name}: {expr};"

    base = wordfont.BASE
    rules = [
        f"form:has(#seed{i}:checked) .decode{{--code:{encode(words, s)}}}"
        for i, s in enumerate(STARTERS)
    ]
    rules.extend(
        [
            f"form:has(#custom:checked) #prompt:valid:not(:placeholder-shown)+.measure>.decode{{--code:round(nearest,100cqi / 1ch * {wordfont.CALIBRATION},1)}}",
            (
                f".decode{{--firstID:mod(var(--code),{base});--secondID:round(down,var(--code) / {base},1);"
                "--c6:calc(var(--firstID) * sign(var(--secondID)));"
                "--c7:calc(var(--secondID) + var(--firstID) - var(--c6))}"
            ),
            ".advance{"
            + "".join(f"--c{i}:var(--old{i + 1});" for i in range(CONTEXT - 1))
            + "--c7:var(--winner)}",
            "@container style(--winner:0){.advance{content-visibility:hidden;display:inline-block;width:0;height:0}}",
        ]
    )
    for h in range(4):
        rules.append(f"form:has(#head{h}:checked){{--on{h}:1}}")
    rules.extend(suffix_rules(data["tables"], data["weights"]))
    network(data["weights"], rules, declare, choices=CHOICES)
    for i in range(2, CHOICES + 1):
        rules.append(f"form:has(#rank{i}:checked) .first{{--winner:var(--top{i})}}")
    return stylesheet(typed, rules)


def build(dest):
    data = checkpoint.read("sentence/model.json")
    words = data["words"]
    labels = [w.title() if w in PROPER else w for w in words]
    initial = " ".join(f'"{w.title()}"' for w in labels)
    first = " ".join(f'"{w}"' for w in labels)
    rest = " ".join(f'" {w}"' for w in labels)
    starters = "".join(
        f'<label><input type="radio" id="seed{i}" name="seed" value="{s}"'
        + (" checked" if i == 0 else "")
        + f"><span>{s}</span></label>"
        for i, s in enumerate(STARTERS)
    )
    choices = "".join(
        f'<label style="--id:var(--top{i});--chance:var(--prob{i})">'
        f'<input type="radio" id="rank{i}" name="rank" value="{i}"'
        + (" checked" if i == 1 else "")
        + '><span class="choice"><b></b><i></i><em></em></span></label>'
        for i in range(1, CHOICES + 1)
    )
    heads = []
    for h in range(4):
        pad = " + ".join(f"var(--a{h}{j})" for j in range(6))
        heads.append(
            f'<label class="head"><span><input type="checkbox" id="head{h}" checked>Head {h + 1}</span>'
            f'<span class="cell" style="--pad:calc({pad});--penultimate:var(--a{h}6)"></span>'
            f'<span class="cell" style="--a:var(--a{h}6)"></span>'
            f'<span class="cell" style="--a:var(--a{h}7)"></span></label>'
        )
    suffix = '<span class="glyph"></span><span class="truncated" title="Generation limit reached">…</span>'
    for _ in range(LIMIT - 1):
        suffix = (
            '<span class="glyph"></span><span class="advance"><span class="step">'
            + suffix
            + "</span></span>"
        )
    count = sum(count_values(x["values"]) for x in data["weights"].values())
    fields = {
        "MODEL": css(data),
        "FIRST": first,
        "INITIAL": initial,
        "REST": rest,
        "SUFFIX": suffix,
        "HEADS": "".join(heads),
        "STARTERS": starters,
        "CHOICES": choices,
        "COUNT": f"{count:,}",
        "FONT": b64encode(wordfont.build_font(words)).decode("ascii"),
        "PATTERN": wordfont.pattern(words),
        "LENGTH": 2 * max(map(len, words)) + 1,
        "WORDS": " · ".join(sorted(labels, key=str.lower)),
    }
    page = Path("sentence/page.html.in").read_text()
    for key, value in fields.items():
        page = page.replace("{{" + key + "}}", str(value))
    dest.write_text(page)
    print(f"Wrote {dest} ({dest.stat().st_size:,} bytes)")


def count_values(value):
    return sum(map(count_values, value)) if isinstance(value, list) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("sentences.html"))
    build(parser.parse_args().out)
