# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5", "fonttools==4.61.1"]
# ///
"""Compile a character transformer that can keep learning in the same tab."""

import argparse
from pathlib import Path

from build_char_gpt import slots
from learn import char_input
from learn import continual_css as css
from learn.char_model import ALPHABET, CONTEXT
from learn.compiler import frames

CAPACITIES = {"corpus": css.LINE, "prompt": CONTEXT}
SAMPLES = ("The kite is red.", "My cat is gray.", "A star is gold.", "Fish can swim.")
PROMPTS = ("The", "My", "A", "Fish", "The kite", "My cat", "A star", "")
LEARN = Path(__file__).with_name("learn")


def preset(name, options, label):
    tags, rules = [], []
    for i, text in enumerate(options):
        tags.append(f'<option value="{i}">{text or "Empty"}</option>')
        rules.append(
            f"form:has(#{name}-menu option[value='{i}']:checked) .{name}-output"
            f"{{{slots(name, text, CAPACITIES[name])}}}"
        )
    return (
        f'<select class="menu" id="{name}-menu" aria-label="{label}">{"".join(tags)}</select>',
        "".join(rules),
    )


def spelling(name, indexes):
    reset = " ".join(f"c{i} var(--{name}{j})" for i, j in enumerate(indexes))
    content = " ".join(
        f"counter(c{i},{'letter' if i else 'capital'})" for i in range(len(indexes))
    )
    return f"counter-reset:{reset};content:{content}"


def weights():
    # One horizontal strip per row. Use actual signed weights, including
    # intermediate checkpoints during training, with no extra hidden cells.
    strip = []
    cols = css.char.PARAMETERS // 8
    for row in range(8):
        stops = []
        for i in range(cols):
            value = f"var(--w{row * cols + i})"
            color = f"rgb(calc(105 - 155*{value}) calc(106 - 8*{value}) calc(162 + 190*{value}) / clamp(.08,abs({value})*1.65,1))"
            stops.append(f"{color} {100 * i / cols:.4f}% {100 * (i + 1) / cols:.4f}%")
        strip.append(
            f'<i style="background:linear-gradient(to right,{",".join(stops)})"></i>'
        )
    return "".join(strip)


def input_mode(webkit):
    """Each standalone file uses one set of formulas and one input reader."""
    if webkit:
        return "", "", {
            "INPUT_CSS": ".control{--compact:1;--limit:16}",
            "PRESET_MOBILE": "",
            "TEST": "calc(sin(90deg)*sign(var(--on)))",
            "REQUIRES": "(field-sizing:content) and (opacity:calc(1px / 1px)) and ",
            "COMPAT": 'This trainer needs CSS field sizing, view timelines and math. '
            'Try a recent Safari or <a href="lite.html">predict a word in Lite</a>.',
            "INTRO": "Type an underscore (_) for each space. The model reads it as a space.",
            "STEPS": str(css.COMPACT_STEPS),
            "SECOND": SAMPLES[1].replace(" ", "_"),
            "THIRD": SAMPLES[2].replace(" ", "_"),
            "EDIT": "Use _ for spaces. You can also type . , ' and !",
            "ERROR": "Use 2–16 characters. Replace spaces with underscores (_).",
            "PROMPT_HINT": "Up to 8 characters. Use _ for spaces.",
            "WAITING": "Use _ for spaces and leave the field to generate.",
            "DETAILS": "<p>Safari measures words separately at spaces. The invisible font "
            "reads underscores as spaces and CSS saves each measurement before the field changes size. "
            "To limit rounding errors, CSS scales gradients by 10,000 during backpropagation "
            "and cancels that scale in the Adam update.</p>",
        }
    lines, presets = preset("corpus", SAMPLES, "New lesson")
    prefixes, choices = preset("prompt", PROMPTS, "Prompt")
    styles = (LEARN / "continual_presets.css").read_text()
    return lines, prefixes, {
        "INPUT_CSS": styles.strip().replace("{{MENUS}}", presets + choices),
        "PRESET_MOBILE": " @supports (-webkit-touch-callout:none) or (-webkit-nbsp-mode:space) "
        "or (not (field-sizing:content)){.reader-prompt{padding-top:0}}",
        "TEST": "if(style(--on:1):sin(90deg);else:0)",
        "REQUIRES": "",
        "COMPAT": 'Train the same GPT with 16 steps per lesson in a version built for Safari. '
        '<a href="webkit.html">Open the Safari trainer →</a>',
        "INTRO": 'Train on one sentence, then another. Can it still finish the first? '
        '<a class="custom-link" href="webkit.html">Type your own sentences →</a>',
        "STEPS": '<span class="typed">24</span><span class="only-menu">16</span>',
        "SECOND": SAMPLES[1],
        "THIRD": SAMPLES[2],
        "EDIT": "Use letters, spaces, commas, periods, apostrophes or !",
        "ERROR": "Enter 2–16 letters, spaces or . , ' !",
        "PROMPT_HINT": "Up to 8 characters. Press Tab to generate.",
        "WAITING": "Use letters and simple punctuation, then press Tab.",
        "DETAILS": '<p class="only-menu">To write your own lessons, open the '
        '<a href="webkit.html">Safari trainer</a>. Switching pages starts a new model.</p>',
    }


def render(*, webkit=False):
    model, markers = css.compile_css(webkit=webkit)
    lines, prefixes, mode = input_mode(webkit)
    corpus, end_corpus = char_input.field(
        "corpus", css.LINE, SAMPLES[0], "New lesson", minimum=2, capacities=CAPACITIES, webkit=webkit
    )
    prompt, end_prompt = char_input.field(
        "prompt", CONTEXT, PROMPTS[0], "Prompt", minimum=0, capacities=CAPACITIES, webkit=webkit
    )
    start, end = frames((0, css.STEPS))
    generation = (
        '<span class="glyph"><span class="advance">' * 16 + "</span></span>" * 16
    )
    result = '<span class="readout"><span class="echo"></span>' + generation + "</span>"
    rows = []
    refs = []
    for i in reversed(range(3)):
        spell = spelling("last", range(i * css.LINE, (i + 1) * css.LINE))
        refs.append(f".probe{i} .reference::before{{{spell}}}")
        rows.append(
            f'<div class="example probe{i}">'
            f'<div class="reference"></div><div>{result}</div></div>'
        )
    fields = {
        "MODEL": model,
        "FONT": char_input.css(CAPACITIES, webkit=webkit),
        **mode,
        "CORPUS": lines + corpus,
        "CORPUS_END": end_corpus,
        "PROMPT": prefixes + prompt,
        "PROMPT_END": end_prompt,
        "START": start,
        "END": end,
        "MARKERS": markers,
        "WEIGHTS": weights(),
        "REFERENCES": "".join(refs),
        "RECALL": "".join(rows),
        "RESULT": result,
        "ECHO": spelling("echo", range(CONTEXT)),
        "SYMBOLS": " ".join(f'"{ch}"' for ch in ALPHABET),
        "CAPITALS": " ".join(f'"{ch}"' for ch in ALPHABET.upper()),
    }
    doc = (LEARN / "continual.html.in").read_text()
    for name, value in fields.items():
        key = "{{" + name + "}}"
        assert doc.count(key) == (3 if name == "STEPS" else 1), key
        doc = doc.replace(key, value)
    assert "{{" not in doc and "<script" not in doc
    return doc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--webkit", action="store_true", help="Build the 16-step Safari trainer")
    args = parser.parse_args()
    path = args.out or Path("webkit.html" if args.webkit else "continual.html")
    path.write_text(render(webkit=args.webkit))
    print(f"Wrote {path} ({path.stat().st_size:,} bytes)")
