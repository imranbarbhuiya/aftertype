# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Check full CSS generation against the quantized Python model without scripts."""

from pathlib import Path

import numpy as np

import checkpoint
from sentences import MODEL, predict

CASES = (
    ("the sun", 1),
    ("one day", 3),
    ("a big", 3),
    ("the cat", 2),
    ("i", 1),
    ("then", 3),
)


def checks(trace, rank, context=None, *, head_values=None):
    expected = {f"p{i}": x for i, x in enumerate(trace[0][1])}
    expected.update(
        {f"top{i + 1}": x for i, x in enumerate(np.argsort(-trace[0][1], kind="stable")[:3])}
    )
    if context is not None:
        expected.update({f"c{i}": word for i, word in enumerate(context)})
    content = ""
    for i in reversed(range(len(trace))):
        winner, _, attention = trace[i]
        values = expected.copy() if i == 0 else {}
        values["winner"] = winner
        if head_values is None:
            for t, weights in enumerate(attention):
                values.update({f"a{h}{t}": x for h, x in enumerate(weights)})
        else:
            values.update(head_values[i])
        terms = [f"abs(var(--{k}) - {x:.10g})" for k, x in values.items()]
        errors = ",".join(
            "max(" + ",".join(terms[j : j + 128]) + ")" for j in range(0, len(terms), 128)
        )
        check = f"--ok:calc(1 - sign(max(0,max({errors}) - 0.00005)))"
        override = f"--winner:var(--top{rank});" if i == 0 and rank is not None else ""
        more = f'<span class="advance">{content}</span>' if content else ""
        content = (
            f'<span class="step{" first" if i == 0 else ""}" style="{override}{check}">'
            f"<b></b>{more}</span>"
        )
    return content


def generate(path=Path("check-sentences.html")):
    network = Path("sentences.html").read_text().split("<style>", 1)[1].split("</style>", 1)[0]
    data = checkpoint.read(MODEL)
    words = data["words"]
    tables = [np.array(t) for t in data["tables"]]
    params = checkpoint.decode(data["weights"])
    rows = []
    steps = 0
    for prompt, rank in CASES:
        trace = predict(params, tables, words, prompt, rank)
        steps += len(trace)
        ids = [words.index(w) + 1 for w in prompt.split()]
        first, last = ([0] + ids)[-2:]
        content = checks(trace, rank)
        rows.append(f'<p style="--c6:{first};--c7:{last}">{prompt} (rank {rank}) {content}</p>')
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; font-src data:">
<title>Aftertype · Sentence checks</title><style>
{network}
@property --ok {{syntax:"<integer>"; inherits:true; initial-value:0}}
body {{max-width:800px;margin:2rem auto;padding:0 1rem;font:16px/2 system-ui;--on0:1;--on1:1;--on2:1;--on3:1}}
b::before {{counter-reset:token var(--winner);content:" ✗ " counter(token,word);color:#b00}}
@container style(--ok:1) {{b::before {{content:" ✓ " counter(token,word);color:#086244}}}}
</style></head><body><h1>Sentence checks</h1>
<p>Expect {steps} green checks. Each prediction checks the token and 32 attention
values. The first step also checks all 256 probabilities and the top three IDs.
The absolute tolerance is 0.00005.</p>
{"".join(rows)}</body></html>"""
    path.write_text(page)
    print(f"Open {path} in Chrome. Expect {steps} green checks.")


if __name__ == "__main__":
    generate()
