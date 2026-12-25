# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Run the real four-pass input and compare the CSS network with Python."""

import argparse
from pathlib import Path

import numpy as np

import checkpoint
from stories import MODEL, predict, tokenize
from story import CONTEXT, PAD
from verify_sentences import checks

CASES = (
    ("Tim saw a big", 1),
    ("Lily found a", 2),
    ("Once upon a time there was a little", 3),
    ("The cat,  Xyzzy. Tim saw a big", 1),
    ("noisy noisy noisy noisy noisy noisy noisy noisy", 1),
)


def generate(path):
    # Reuse the page's font, selectors, native input and measurement wrappers.
    # Match several fields with the same specificity as the original ID.
    page = Path("stories.html").read_text()
    head = page.split("</head>", 1)[0].replace("#prompt", ":is(.probe,#prompt)")
    start = page[page.index('<div class="workbench">') : page.index('<p class="help"')]
    start = start.replace('id="prompt"', 'class="probe" inert').replace(
        'aria-describedby="help"', ""
    )
    end = "</div>" * start.count("<div")
    data = checkpoint.read(MODEL)
    words = data["words"]
    tables = [np.array(t) for t in data["tables"]]
    params = checkpoint.decode(data["weights"])
    rows = []
    steps = 0
    for prompt, rank in CASES:
        trace = predict(params, tables, words, prompt, rank)
        steps += len(trace)
        ids = ([PAD] * CONTEXT + tokenize(words, prompt))[-CONTEXT:]
        content = checks(trace, rank, ids)
        row = start.replace('value="Tim saw a big"', f'value="{prompt}"')
        rows.append(f'{row}<div class="engine">Rank {rank} · {content}</div>{end}')
    html = f"""{head}
<style>
@property --ok {{syntax:"<integer>"; inherits:true; initial-value:0}}
main {{--on0:1;--on1:1;--on2:1;--on3:1}}
.workbench {{margin-top:1rem;padding-bottom:.4rem}}
.engine {{padding:8px 0;line-height:2}}
b::before {{counter-reset:token var(--winner);content:" ✗ " counter(token,word);color:#b00}}
@container style(--ok:1) {{b::before {{content:" ✓ " counter(token,word);color:#086244}}}}
</style></head><body><main><h1>Story checks</h1>
<p>Expect {steps} green checks. Each case tests the eight input positions, the
first 1,026 probabilities and the top three IDs. Each step tests the winner and
32 attention values. Absolute tolerance is 0.00005.</p>
{"".join(rows)}</main></body></html>"""
    path.write_text(html)
    print(f"Open {path} in Chrome. Expect {steps} green checks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("check-stories.html"))
    generate(parser.parse_args().out)
