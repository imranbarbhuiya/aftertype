# /// script
# requires-python = ">=3.13"
# dependencies = ["numpy==2.5.5"]
# ///
"""Cache six story contexts and compile the model's output layer to CSS."""

import argparse
from html import escape
from pathlib import Path
from string import ascii_letters, digits

import numpy as np

import checkpoint
import deep_stories
import expert_stories
from story import PAD, UNKNOWN
from story.depth import CONTEXT, NAMES, WIDTH
from story.memory import HISTORY
from story.object_ui import OPENING as KITE

EXAMPLES = (
    ("Gave", KITE),
    ("Showed", KITE.replace("Mia gave", "Mia showed")),
    ("Lost ball", "Lily had a blue ball. One day she went to the park and lost her"),
    ("Bedtime", "It was time for bed. Mom turned off the light and said good"),
    ("Sunshine", "The sky was dark. Then the sun came out and a beautiful"),
    ("Beach", "The children went to the beach to play in the"),
)

# CSS order rounds to an integer. Increase precision by scaling the features,
# bias and memory equally, leaving the learned int8 matrix and scales intact.
UNIT = 100_000
KEYS = [*ascii_letters, *digits, "_", "aa"]
assert len(KEYS) == WIDTH


def contexts(p, words):
    """Cache the expert output vector and the separate memory terms."""
    rows = []
    for _, prompt in EXAMPLES:
        tokens = expert_stories.tokenize(words, prompt)
        if UNKNOWN in tokens:
            raise ValueError(f"Unknown token in {prompt!r}")
        rows.append([PAD] * (HISTORY - len(tokens)) + tokens)
    x = np.array(rows)
    recent = x[:, -CONTEXT:]
    low, _ = deep_stories.block(p, p["embed"][recent], recent, 0)
    high, _ = deep_stories.block(p, low, recent, 1, last_only=True)
    output = deep_stories.summarize(p, high[:, 0], x)
    refined, _, _ = expert_stories.refine(p, output, low, recent)

    # Run the reference memory logic with the output projection zeroed.
    # Padding receives no memory boost, so taking log odds against it
    # cancels the softmax normalization and recovers the sparse adjustments.
    memory = dict(p, read=np.zeros_like(p["read"]), bias=np.zeros_like(p["bias"]))
    probs = deep_stories.readout(memory, output, x)
    adjustments = np.log(probs / probs[:, [PAD]])
    return np.rint(UNIT * refined).astype(int), np.rint(UNIT * adjustments).astype(int)


def generate():
    data = expert_stories.load()
    words, weights = data["words"], data["weights"]
    p = checkpoint.decode(weights)
    features, memory = contexts(p, words)
    matrix = np.array(weights["read"]["values"], dtype=int)
    scales = np.array([float(f"{s:.9g}") for s in weights["read"]["scale"]])
    biases = np.rint(UNIT * p["bias"]).astype(int)
    ids = np.array([i for i in range(len(words)) if i not in (PAD, UNKNOWN)])
    labels = [w.title() if w in NAMES or w == "i" else w for w in words]

    rules = []
    for n, (row, delta) in enumerate(zip(features, memory, strict=True)):
        inputs = "".join(f"--x{j}:{v};" for j, v in enumerate(row))
        extra = "".join(f"--m{i}:{delta[i]};" for i in np.flatnonzero(delta))
        selected = f"#preset{n}:checked~.sheet"
        rules.append(f"{selected} #prompt{n}{{display:block}}")
        rules.append(f"{selected} .scores{{{inputs}{extra}}}")

    # Share one dot product across the vocabulary. Each element supplies its
    # own weight column. Negation puts the largest scores first in grid order.
    dot = " + ".join(f"var(--x{j})*var(--{k})" for j, k in enumerate(KEYS))
    rules.append(
        ".scores .token{order:calc(0 - var(--bias) - var(--adj,0) - "
        f"var(--scale)*({dot}))}}"
    )
    items = []
    for i in ids:
        column = "".join(f"--{k}:{v};" for k, v in zip(KEYS, matrix[:, i], strict=True))
        constants = f"--bias:{biases[i]};--scale:{scales[i]:.9g}"
        if memory[:, i].any():
            constants += f";--adj:var(--m{i},0)"
        rules.append(f'.scores [data-id="{i}"]{{{column}{constants}}}')
        items.append(
            f'<span class="token" data-id="{i}"><span>{escape(labels[i])}</span></span>'
        )

    # Verify all three ranks against full inference. Expected answers are
    # for testing only and are never included in the page.
    orders = np.floor(0.5 - (features @ matrix * scales + biases + memory))
    winners = ids[np.argsort(orders[:, ids], kind="stable")[:, :3]]
    expected = []
    for (_, prompt), selected in zip(EXAMPLES, winners, strict=True):
        _, probs, _ = expert_stories.predict(p, words, prompt, limit=1)[0]
        target = ids[np.argsort(-probs[ids], kind="stable")[:3]]
        np.testing.assert_array_equal(selected, target, err_msg=prompt)
        expected.append([labels[i] for i in target])
    return "\n".join(rules), "".join(items), expected


def build(path):
    rules, scores, _ = generate()
    controls, prompts = [], []
    for n, (label, prompt) in enumerate(EXAMPLES):
        checked = " checked" if n == 0 else ""
        controls.append(
            f'<input type="radio" name="preset" id="preset{n}"{checked}>'
            f'<label for="preset{n}">{escape(label)}</label>'
        )
        text, last = escape(prompt).rsplit(" ", 1)
        if n < 2:
            verb = label.lower()
            text = text.replace(f"Mia {verb}", f"Mia <mark>{verb}</mark>")
        prompts.append(
            f'<p class="prompt" id="prompt{n}">{text} <span>{last}</span></p>'
        )

    html = Path("story/lite.html.in").read_text()
    html = html.replace("{{MODEL}}", rules).replace("{{SCORES}}", scores)
    html = html.replace("{{CONTROLS}}", "\n".join(controls))
    html = html.replace("{{PROMPTS}}", "\n".join(prompts))
    path.write_text(html)
    print(f"{path} · {len(html.encode()):,} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("lite.html"))
    build(parser.parse_args().out)
