"""Encode one or two vocabulary words in the advance of a text input."""

from io import BytesIO
from string import ascii_lowercase

from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen

BASE = 257  # 0 is the missing word, 1..256 are vocabulary IDs.
CALIBRATION = 512  # Advance of "0", measured in the browser as 1ch.


def _validate(words):
    if not 1 <= len(words) < BASE or len(set(words)) != len(words):
        raise ValueError("Expected 1 to 256 distinct words")
    if not all(w.isascii() and w.isalpha() and w.islower() for w in words):
        raise ValueError("Words must contain only lowercase ASCII letters")


def pattern(words: list[str]) -> str:
    """HTML pattern for one or two whole words. Gate decoding with :valid."""
    _validate(words)
    choices = ["".join(f"[{c}{c.upper()}]" for c in w) for w in words]
    word = "(?:" + "|".join(choices) + ")"
    return f"{word}(?: {word})?"


def build_font(words: list[str]) -> bytes:
    """A valid field measures (first_id + BASE * second_id) / CALIBRATION ch."""
    _validate(words)
    widths = {".notdef": 0, "space": 0, "tick": 256, "unit": CALIBRATION, "block": 0}
    widths.update({c: 0 for c in ascii_lowercase})
    cmap = {ord(c): c.lower() for c in ascii_lowercase + ascii_lowercase.upper()}
    cmap.update({ord(" "): "space", ord("0"): "unit"})

    tokens = []
    second = []
    expand = []
    for i, word in enumerate(words, 1):
        glyph = word if len(word) == 1 else f"w{i}"
        widths[glyph] = i
        widths[f"pair{i}"] = 0
        if len(word) > 1:
            tokens.append(f"sub {' '.join(word)} by {glyph};")
        second.append(f"sub space {glyph} by pair{i};")

        # Factor 257*i as i + 256*i. A second lookup splits blocks to keep
        # the font small without exceeding browser limits on glyph advances.
        blocks, rest = divmod(i, 32)
        units, ticks = divmod(rest, 2)
        parts = [glyph] + ["block"] * blocks + ["unit"] * units + ["tick"] * ticks
        expand.append(f"sub pair{i} by {' '.join(parts)};")

    rules = ["feature ccmp {"]
    if tokens:
        # FontTools orders the ligatures longest first for shared prefixes.
        rules.extend(["lookup Words {", *tokens, "} Words;"])
    rules.extend(["lookup Second {", *second, "} Second;"])
    rules.extend(["lookup Expand {", *expand, "} Expand;"])
    rules.append("lookup Split { sub block by " + "unit " * 16 + "; } Split; } ccmp;")

    builder = FontBuilder(16, isTTF=True)
    builder.setupGlyphOrder(list(widths))
    builder.setupCharacterMap(cmap)
    builder.setupGlyf({name: TTGlyphPen(None).glyph() for name in widths})
    builder.setupHorizontalMetrics({name: (width, 0) for name, width in widths.items()})
    builder.setupHorizontalHeader(ascent=12, descent=-4)
    builder.setupNameTable({"familyName": "Word Meter", "styleName": "Regular"})
    builder.setupOS2(
        sTypoAscender=12, sTypoDescender=-4, usWinAscent=12, usWinDescent=4
    )
    builder.setupPost(keepGlyphNames=False)
    addOpenTypeFeaturesFromString(builder.font, "\n".join(rules))
    builder.font.recalcTimestamp = False
    builder.font["head"].created = builder.font["head"].modified = 3_800_000_000
    stream = BytesIO()
    builder.font.save(stream)
    return stream.getvalue()
