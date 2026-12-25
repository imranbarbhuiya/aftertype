# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Generate a script-free conformance page using the CSS shipped in tap.html."""

from pathlib import Path
from string import ascii_lowercase

from checkpoint import load
from reference import predict
from train import T, tokenize

CASES = (
    "",
    "q",
    "qu",
    "sty",
    "worl",
    "appl",
    "tran",
    "comput",
    "compute",
    "computer",
    "css",
    "zzzzzzzz",
    "languag",
    "identity",
    "interact",
    "aabbccdd",
)


def generate():
    network = Path("tap.html").read_text().split("<style>", 1)[1].split("</style>", 1)[0]
    model = load()
    rows = []
    for word in CASES:
        result = predict(model, word)
        ids = ([0] * T + tokenize(word))[-T:]
        context = "".join(f"--c{i}:{token};" for i, token in enumerate(ids))
        expected = {f"p{i}": p for i, p in enumerate(result["p"][0])}
        for t, weights in enumerate(result["a"]):
            expected.update({f"a{h}{t}": a for h, a in enumerate(weights)})
        winner = ("." + ascii_lowercase).index(result["answer"][0])
        errors = [f"abs(var(--winner) - {winner})"]
        errors.extend(f"abs(var(--{name}) - {value:.10g})" for name, value in expected.items())
        check = f"--pass:calc(1 - sign(max(0,max({','.join(errors)}) - 0.00005)))"
        rows.append(
            f'<section style="{context}"><div class="step first" style="{check}">'
            f'<span>{word or "(empty)"}</span><span class="answer"></span>'
            f'<b class="result"></b></div></section>'
        )
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Aftertype · CSS checks</title><style>
{network}
@property --pass {{ syntax:"<integer>"; inherits:true; initial-value:0 }}
main {{max-width:600px;margin:2rem auto;padding:0 1rem;--on0:1;--on1:1;--on2:1;--on3:1}}
.step {{display:grid;grid-template-columns:2fr 1fr 1fr;padding:.5rem;border-top:1px solid #ccc}}
.answer::after {{counter-reset:choice var(--winner);content:counter(choice,letter)}}
@container style(--winner:0) {{ .answer::after {{content:"end"}} }}
.result::after {{content:"Fail";color:#b00}}
@container style(--pass:1) {{ .result::after {{content:"Pass";color:#086244}} }}
</style></head><body><main><h1>CSS inference check</h1>
<p>Each row compares the next token, 27 probabilities and 32 attention weights
with the Python reference. The absolute tolerance is 0.00005.</p>
<div class="step-header">Prefix · CSS prediction · Result</div>
{"".join(rows)}</main></body></html>"""
    Path("check.html").write_text(page)
    print(f"Open check.html in Chrome. Expect {len(rows)} passes.")


if __name__ == "__main__":
    generate()
