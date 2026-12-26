"""Use one independently measured word per field when shaping splits at spaces."""

import re
from html import escape
from pathlib import Path

from story import PERIOD, VOCAB, memory, object_ui

START = ("Once", "upon", "a", "time", "there", "was")
TOUCH = "(-webkit-touch-callout:none) or (-webkit-nbsp-mode:space)"


def presets(words, examples=None, *, long_input=False):
    """Only supply input IDs. The same network computes every continuation."""
    ids = {word: i for i, word in enumerate(words)}
    ids["."] = PERIOD
    first, second = examples[:2] if examples else (
        object_ui.OPENING, object_ui.OPENING.replace("Mia gave", "Mia showed")
    )
    tokens = re.findall(r"[a-z]+|\.", first.lower())
    other = re.findall(r"[a-z]+|\.", second.lower())
    start = memory.HISTORY - len(tokens)
    values = "".join(f"--slot{i}:{ids[w]};" for i, w in enumerate(tokens, start))
    edits = ";".join(
        f"--slot{i}:{ids[b]}"
        for i, (a, b) in enumerate(zip(tokens, other, strict=True), start)
        if a != b
    )
    preset = ":has(:is(#gave,#showed):checked)" if long_input else ":not(:has(#custom:checked))"
    return (
        f".story-app{preset} .capture{{{values}}}"
        f".story-app:has(#showed:checked) .capture{{{edits}}}"
    )


def fields():
    """A max-content input sizes its adjacent query container.

    Each nested field sees the previous word's width. Carry the last six
    nonempty words through the containers, leaving padding on the left.
    """
    controls, rules, props = [], [], []
    prior = ["0"] * len(START)
    for i, word in enumerate(START):
        controls.append(
            f'<div class="entry e{i}"><input type="text" aria-label="Word {i + 1}" placeholder="Word {i + 1}" '
            f'value="{escape(word)}" pattern="[A-Za-z]+|[.]" maxlength="32" spellcheck="false" '
            'autocomplete="off" autocorrect="off" autocapitalize="off"><div class="ruler">'
        )
        # Measure on a child of each ruler. Register to resolve the width
        # before crossing into the next size container.
        props.append(f'@property --entry{i}{{syntax:"<integer>";inherits:true;initial-value:0}}')
        target = f".e{i}>.ruler>*"
        rules.append(
            f".story-app:has(#run:checked) .e{i}:has(>input:not(:placeholder-shown))>.ruler>*"
            f"{{--entry{i}:round(nearest,100cqi / var(--unit) * {VOCAB},1)}}"
        )
        names = [f"--row{i}-{j}" for j in range(len(START))]
        for empty, row in [(False, [*prior[1:], f"var(--entry{i})"]), (True, prior)]:
            selector = f".e{i}:has(>input:placeholder-shown)>.ruler>*" if empty else target
            rules.append(
                selector + "{" + "".join(f"{k}:{v};" for k, v in zip(names, row, strict=True)) + "}"
            )
        prior = [f"var({name})" for name in names]
    start = memory.HISTORY - len(START)
    rules.append(
        ".story-app:has(#custom:checked) .capture{"
        + "".join(f"--slot{i}:{v};" for i, v in enumerate(prior, start))
        + "}"
    )
    return "".join(controls), "</div>" * (2 * len(START)), props, rules


def long_editor(page):
    """The desktop pattern accepts spaces. Give WebKit a separate validity state."""
    field = (
        '<input id="comma" type="text" required pattern="[a-zA-Z.,]*[a-zA-Z.][a-zA-Z.,]*" '
        f'maxlength="{memory.MAX_CHARS}" value="Lily,had,a,blue,ball.,One,day,she,went,to,the,park,and,lost,her" '
        'spellcheck="false" autocomplete="off" autocorrect="off" autocapitalize="off" '
        'placeholder="Once,upon,a,time" aria-label="Long prompt" aria-describedby="help">'
    )
    return (
        page.replace('#prompt,.reading{', '#comma,#prompt,.reading{')
        .replace('#prompt{z-index:', '#comma,#prompt{z-index:')
        .replace('#prompt:focus{', '#comma:focus,#prompt:focus{')
        .replace('<input id="prompt"', field + '<input id="prompt"')
        .replace('<div class="measure">', '<div class="measure"><div class="pair">')
        .replace('        </div></div></div>\n      </div>', '        </div></div></div></div>\n      </div>')
    )


def install(page, words, examples=None, *, long_input=False):
    inputs, close, props, rules = fields()
    css, _, extra = Path("story/alternate.css").read_text().partition("/* Long prompts */")
    if long_input:
        page = long_editor(page)
        css = css.replace(".story-app .capture{", ".story-app:not(:has(#paragraph:checked)) .capture{")
        css += extra
    reset = "".join(f"--slot{i}:initial;" for i in range(memory.HISTORY))
    css = css.replace("/* fields */", "\n".join(props)).replace("/* webkit */", TOUCH)
    css = css.replace("/* slots */", reset).replace(
        "/* prompts */", presets(words, examples, long_input=long_input)
    )
    css = css.replace("/* widths */", "\n".join(rules))
    # Keep the same checked radio on load. Its label and limit match the
    # platform default. The other lengths remain available on both paths.
    one = '<span><b>1</b> token</span>'
    two = '<span><b>2</b> sentences</span>'
    default = '<input type="radio" id="story" name="mode" checked>'
    if default + two not in page:
        raise ValueError("Missing default story length")
    page = page.replace(
        default + two,
        default + two + one + '</label><label class="two"><input type="radio" id="two" name="mode">' + two,
    )
    # Both labels for the checked default share its selected and focus styles.
    page = page.replace(".modes input:checked+span", ".modes input:checked~span")
    page = page.replace(".modes input:focus-visible+span", ".modes input:focus-visible~span")
    before = Path("story/alternate.html.in").read_text() + inputs
    if long_input:
        before = before.replace(
            "<span>Custom</span></label>",
            '<span>Custom</span></label>\n    <label><input type="radio" name="opening" '
            'id="paragraph" aria-label="Long prompt"><span>Long</span></label>',
        )
    if examples:
        _, _, a, b, hint = examples
        before = before.replace(">Gave<", f">{a}<").replace(">Showed<", f">{b}<")
        before = re.sub(r'(<p class="hint">).*?(</p>)', rf"\g<1>{hint}\g<2>", before)
    after = close + "</div></div>\n"
    long_help = (
        "Long reads the last 128 tokens in one field. Type commas instead of spaces. "
        "Each word or period counts as a token. "
        if long_input
        else ""
    )
    return (
        page.replace("</head>", f"<style>\n{css}</style>\n</head>")
        .replace(
            "<p>Type up to",
            '<p class="single-help">The preset buttons supply the opening words directly. '
            'Custom uses the same blank font to measure one word per box. '
            f'{long_help}A question mark stands for an unfamiliar word. '
            'Desktop Chrome also accepts a single typed prompt of up to 128 tokens.</p>\n'
            '    <p class="line-help">Type up to',
        )
        .replace('<div class="workbench">', before + '<div class="workbench">')
        .replace('<div class="about">', after + '<div class="about">')
        .replace(
            '<div class="wait" role="status"></div>',
            '<div class="wait" role="status"><span>Still waiting? '
            '<a href="lite.html">Try the lightweight demo</a></span></div>',
        )
    )
