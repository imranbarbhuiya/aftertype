"""Read native text fields as sequences of base-32 IDs without scripts."""

from base64 import b64encode
from html import escape
from io import BytesIO
from string import ascii_lowercase

from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen

ALPHABET = ascii_lowercase + " .,'!"
CAPACITIES = {"corpus": 48, "prompt": 8}
GROUP = 3
HALF = 24  # Keep each OpenType lookbehind under the shaper's context limit.
UNIT = 32**2


def _font(*, webkit=False):
    """ss01 measures characters 0..2, ss02 measures 3..5, etc., from the left."""
    widths = {".notdef": 0, "unit": UNIT}
    cmap = {ord("0"): "unit"}
    rules = []
    ids = range(1, 32)
    for prefix, scale in (("raw", 0), ("late", 0), ("lo", 1), ("mid", 32), ("hi", 0)):
        names = [f"{prefix}{i}" for i in ids]
        widths.update({name: i * scale for i, name in enumerate(names, 1)})
        rules.append(f"@{prefix} = [{' '.join(names)}];")
    for i, char in enumerate(ALPHABET, 1):
        cmap[ord(char)] = cmap[ord(char.upper())] = f"raw{i}"
    if webkit:
        # WebKit shapes each side of an ordinary space independently.
        # An underscore keeps the run intact but encodes the same token.
        cmap[ord("_")] = cmap[ord(" ")]

    # Each scan selects one triple. Mark the second half first to bound the
    # lookbehind. Include already substituted glyphs in the prefix checks.
    rules += [
        "@all = [@raw @late];",
        "@earlySeen = [@raw @lo];",
        "@lateSeen = [@late @lo];",
        f"lookup Split {{ sub {'@all ' * HALF}@raw' by @late; }} Split;",
    ]
    phases = range(1, max(CAPACITIES.values()) // GROUP + 1)
    for phase in phases:
        half, skip = divmod((phase - 1) * GROUP, HALF)
        seen, active = ("@lateSeen ", "@late") if half else ("@earlySeen ", "@raw")
        rules.append(
            f"lookup First{phase} {{ ignore sub {seen * (skip + 1)}{active}'; "
            f"sub {seen * skip}{active}' by @lo; }} First{phase};"
        )
    rules += [
        "lookup Second { sub @lo @raw' by @mid; sub @lo @late' by @mid; } Second;",
        "lookup Third { sub @mid @raw' by @hi; sub @mid @late' by @hi; } Third;",
        # Expand the high digit into copies of the '0' calibration glyph.
        "lookup Expand {",
        *(f"sub hi{i} by {'unit ' * i};" for i in ids),
        "} Expand;",
    ]
    for phase in phases:
        tag = f"ss{phase:02d}"
        rules.append(
            f"feature {tag} {{ lookup Split; lookup First{phase}; "
            f"lookup Second; lookup Third; lookup Expand; }} {tag};"
        )

    builder = FontBuilder(16, isTTF=True)
    builder.setupGlyphOrder(list(widths))
    builder.setupCharacterMap(cmap)
    builder.setupGlyf({name: TTGlyphPen(None).glyph() for name in widths})
    builder.setupHorizontalMetrics({name: (width, 0) for name, width in widths.items()})
    builder.setupHorizontalHeader(ascent=12, descent=-4)
    builder.setupNameTable({"familyName": "Char Meter", "styleName": "Regular"})
    builder.setupOS2(
        sTypoAscender=12, sTypoDescender=-4, usWinAscent=12, usWinDescent=4
    )
    builder.setupPost(keepGlyphNames=False)
    addOpenTypeFeaturesFromString(builder.font, "\n".join(rules))
    builder.font.recalcTimestamp = False
    builder.font["head"].created = builder.font["head"].modified = 3_800_000_000
    stream = BytesIO()
    builder.font.save(stream)
    return b64encode(stream.getvalue()).decode("ascii")


def _phases(capacity):
    return range(1, (capacity + GROUP - 1) // GROUP + 1)


def field(
    name, capacity, default, label, minimum=1, *, capacities=CAPACITIES, webkit=False
):
    """Wrap downstream markup in a reader.

    A completed corpus exposes --corpusReady:1, --corpusLength and the
    left-aligned IDs --corpus0 through --corpus47. The prompt has its own
    set of properties. Unused positions on the right are zero.
    """
    if capacities.get(name) != capacity or not 0 <= minimum <= capacity <= max(
        CAPACITIES.values()
    ):
        raise ValueError("Invalid text reader name, capacity or minimum")
    allowed = ALPHABET + ascii_lowercase.upper()
    if not minimum <= len(default) <= capacity or any(
        c not in allowed for c in default
    ):
        raise ValueError("Invalid initial text")
    passes = "".join(f'<div class="{name}-pass{i}">' for i in _phases(capacity))
    required = " required" if minimum else ""
    space = "_" if webkit else " "
    hint = ' enterkeyhint="done"' if webkit else ""
    default = default.replace(" ", space)
    layers = ["measure", "capture", "output"]
    if webkit:
        layers.insert(1, "reading")
    start = (
        f'<div class="char-reader reader-{name}">{passes}<div class="{name}-rail">'
        f'<input id="{name}" type="text"{hint}{required} maxlength="{capacity}" '
        f'pattern="[a-zA-Z{space}.,!\']{{{minimum},{capacity}}}" value="{escape(default)}" '
        f'aria-label="{escape(label)}" autocomplete="off" autocapitalize="off" '
        'autocorrect="off" spellcheck="false" placeholder="">'
        + "".join(f'<div class="{name}-{layer}">' for layer in layers)
    )
    return start, "</div>" * (2 + len(layers) + len(_phases(capacity)))


def _rules(name, capacity, *, webkit=False):
    phases = _phases(capacity)
    slots = [f"--{name}{i}" for i in range(capacity)]
    passes = [f"--{name}Pass{i}" for i in range(len(phases) + 1)]
    phase, ready, length, width = (
        f"--{name}{suffix}" for suffix in ("Phase", "Ready", "Length", "Width")
    )
    original, edited = f"--{name}Original", f"--{name}Edited"
    for prop in [*slots, *passes, phase, ready, length, original, edited]:
        yield f'@property {prop}{{syntax:"<integer>";inherits:true;initial-value:0}}'
    yield f'@property {width}{{syntax:"<length>";inherits:true;initial-value:0px}}'
    # A form reset can replace valid text without focusing the field. It also
    # clears :user-valid. Delay the rising edge only, so switching between the
    # original and edited states always clears the previous scan first.
    yield f".reader-{name}{{{passes[0]}:max(var({original}),var({edited}))}}"
    for prop, state in ((original, ":not(:user-valid)"), (edited, ":user-valid")):
        start = f".reader-{name}:has(#{name}:valid:not(:focus){state})"
        yield f"{start}{{{prop}:sign(max(0,1ch / 1px - 500));transition:{prop} 0s 16ms}}"
        yield f"@starting-style{{{start}{{{prop}:0}}}}"
    # Each transition must finish before the next one starts. Keyframes
    # could skip a group completely if a rendering frame was missed.
    for i in phases:
        yield (
            f"@container style({passes[i - 1]}:1){{.{name}-pass{i}{{"
            f"{passes[i]}:1;transition:{passes[i]} 0s 1ms}}}}"
        )
    progress = " + ".join(f"var({p})" for p in passes)
    yield f".{name}-rail{{width:max-content;min-width:1px;{phase}:calc({progress});{width}:100cqi}}"
    yield f".{name}-measure{{container-type:inline-size;width:100%}}"
    # At small zoom the empty field's minimum width can round to ID 1.
    yield f"#{name}:placeholder-shown + .{name}-measure{{width:0}}"
    active = " or ".join(f"style({phase}:{i})" for i in phases)
    yield (
        f"@container {active}{{.reader-{name} #{name}{{position:static;min-width:0;max-width:none;"
        "width:auto;field-sizing:content;border:none;padding:0;height:1px;margin:0 0 -1px;"
        f"font:{_meter(webkit)};opacity:0;pointer-events:none;letter-spacing:0;word-spacing:0}}}}"
    )
    capture = f".{name}-capture"
    yield (
        f"{capture}{{width:var({width});"
        + "".join(f"{s}:-1;" for s in slots)
        + "transition-property:"
        + ",".join(slots)
        + ";transition-delay:100000000s;"
        + f"{ready}:calc(sign(min("
        + ",".join(f"var({s})" for s in slots)
        + f") + 1) * max(0,var({phase}) - {len(phases)}));"
        + f"{length}:calc("
        + " + ".join(f"sign(max(0,var({s})))" for s in slots)
        + ")}"
    )
    # The container is as wide as the measured text. The digit 0 has an
    # advance of UNIT font units, so dividing by 1ch cancels the font scale.
    # Delay changes to all other slots, holding each completed group in place.
    code = f"round(nearest,100cqi / 1ch * {UNIT},1)"
    if webkit:
        # A resize can invalidate a delayed transition that depends on cqi.
        # Resolve the width on a parent so the capture sees only an integer.
        group = f"--{name}Group"
        yield f'@property {group}{{syntax:"<integer>";inherits:true;initial-value:0}}'
        yield f".{name}-reading{{{group}:{code}}}"
        code = f"var({group})"
    for i in phases:
        first = (i - 1) * GROUP
        targets = slots[first : first + GROUP]
        delay = ",".join("0s" if s in targets else "100000000s" for s in slots)
        digits = "".join(
            f"{s}:mod(round(down,{code} / {32**j},1),32);"
            for j, s in enumerate(targets)
        )
        yield (
            f'@container style({phase}:{i}){{.reader-{name} #{name}{{font-feature-settings:"ss{i:02d}" 1}}'
            f"{capture}{{{digits}transition-delay:{delay}}}}}"
        )
    selectors = ",".join(f".{name}-pass{i}" for i in phases)
    reset = ";".join(f"{p}:0" for p in passes[1:])
    # A reset may also interrupt an in-flight pass while both texts are
    # valid. Cancel all pending transitions as soon as the start flag drops.
    yield f"@container style({passes[0]}:0){{:is({selectors}){{transition:none;{reset}}}}}"
    yield f"@container style({phase}:0){{{capture}{{transition:none}}}}"


def _meter(webkit):
    # WebKit can reserve 2px for an empty group. At 96px a font unit is
    # 6px, so the reserved width rounds down to zero instead of letter a.
    return "96px/1 CharMeter" if webkit else "64px/1 CharMeter"


def css(capacities=CAPACITIES, *, box="left:0;width:100%;", webkit=False):
    fields = ",".join(f"#{name}" for name in capacities)
    outputs = ",".join(f".{name}-output" for name in capacities)
    return "\n".join(
        [
            f'@font-face{{font-family:CharMeter;src:url(data:font/ttf;base64,{_font(webkit=webkit)}) format("truetype")}}',
            (
                ".char-reader{position:relative;container-type:inline-size;overflow-x:clip;"
                f"padding-top:var(--editor-height,48px);font:{_meter(webkit)};letter-spacing:0;word-spacing:0}}"
            ),
            (
                '.char-reader::before{content:"0";position:absolute;top:0;left:0;width:1px;height:1px;'
                "overflow:hidden;opacity:0;pointer-events:none}"
            ),
            (
                f".char-reader :is({fields}){{position:absolute;top:0;{box}"
                "box-sizing:border-box;height:var(--editor-height,48px);margin:0;display:block;"
                "appearance:none;cursor:text;white-space:pre;font:16px/1.4 Arial,sans-serif}"
            ),
            f'{outputs}{{font:16px/1.4 "Helvetica Neue",Arial,sans-serif}}',
            *(
                rule
                for name, capacity in capacities.items()
                for rule in _rules(name, capacity, webkit=webkit)
            ),
        ]
    )
