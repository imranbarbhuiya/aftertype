# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5"]
# ///
"""Run the real four-pass input and compare the CSS network with Python."""

import argparse
import re
from pathlib import Path

import numpy as np

import checkpoint
from stories import MODEL, predict, tokenize
from story import CONTEXT, LIMIT, PAD, lookup
from story.sampling import LONG_LIMIT, PENALTY
from verify_sentences import checks

CASES = (
    ("Tim saw a big", 1),
    ("Lily found a", 2),
    ("Once upon a time there was a little", 3),
    ("The cat,  Xyzzy. Tim saw a big", 1),
    ("noisy noisy noisy noisy noisy noisy noisy noisy", 1),
)


SAMPLES = (
    ("Once upon a time there was a little", 12, 0.9, True, 4),
    ("The sun", 12, 0.6, False, 2),
    ("Lily found a", 42, 1.2, True, 2),
)


def generate(path, sample=False):
    # Reuse the page's font, selectors, native input and measurement wrappers.
    # Match several fields with the same specificity as the original ID.
    page = Path("index.html" if sample else "stories.html").read_text()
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
    cases = (
        [(s, None, seed, t, reduce, n) for s, seed, t, reduce, n in SAMPLES]
        if sample
        else [(s, rank, None, 0, False, 2) for s, rank in CASES]
    )
    for prompt, rank, seed, temp, reduce, n in cases:
        options = (
            {
                "seed": seed,
                "temperature": temp,
                "reduce": reduce,
                "sentences": n,
                "limit": LONG_LIMIT,
            }
            if sample
            else {"limit": LIMIT}
        )
        trace = predict(params, tables, words, prompt, rank, **options)
        steps += len(trace)
        ids = ([PAD] * CONTEXT + tokenize(words, prompt))[-CONTEXT:]
        content = checks(trace, rank, ids)
        if sample:
            content = lookup.prompt_layers() + content + "</div>" * (CONTEXT - 1)
        row = re.sub(r'value="[^"]+"', f'value="{prompt}"', start)
        settings = (
            f"--state:{seed};--temperature:{temp};--penalty:{PENALTY if reduce else 0}"
            if sample
            else ""
        )
        label = f"Seed {seed} · Temperature {temp}" if sample else f"Rank {rank}"
        rows.append(f'{row}<div class="engine" style="{settings}">{label} · {content}</div>{end}')
    enable = '<div hidden class="temps"><input type="radio" checked></div>' if sample else ""
    html = f"""{head}
<style>
@property --ok {{syntax:"<integer>"; inherits:true; initial-value:0}}
main {{--on0:1;--on1:1;--on2:1;--on3:1}}
.workbench {{margin-top:1rem;padding-bottom:.4rem}}
.engine {{padding:8px 0;line-height:2}}
b::before {{counter-reset:token var(--winner);content:" ✗ " counter(token,word);color:#b00}}
@container style(--ok:1) {{b::before {{content:" ✓ " counter(token,word);color:#086244}}}}
</style></head><body><main>{enable}<h1>Story checks</h1>
<p>Expect {steps} green checks. Each case tests the eight input positions, the
first 1,026 probabilities and the top three IDs. Each step tests the winner and
32 attention values. Absolute tolerance is 0.00005.</p>
{"".join(rows)}</main></body></html>"""
    path.write_text(html)
    print(f"Open {path} in Chrome. Expect {steps} green checks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", action="store_true", help="Check the latest homepage sampler")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    generate(
        args.out or Path("check-sampling.html" if args.sample else "check-stories.html"),
        args.sample,
    )
