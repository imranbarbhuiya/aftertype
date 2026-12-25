# /// script
# requires-python = ">=3.11"
# dependencies = ["fonttools==4.61.1"]
# ///
"""Print an inline TTF for a four-letter HTML field. Run with uv run typefont.py."""

import base64
from io import BytesIO
from string import ascii_lowercase

from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen


def build_font():
    # All input is decoded relative to the advance of zero, in the same font.
    builder = FontBuilder(16, isTTF=True)
    glyphs = [[f"p{p}{ch}" for ch in ascii_lowercase] for p in range(4)]
    widths = {".notdef": 0, "unit729": 729, "unit6561": 0}
    rules = []
    for p, row in enumerate(glyphs):
        rules.append(f"@p{p} = [{' '.join(row)}];")
        for code, glyph in enumerate(row, 1):
            widths[glyph] = code * 27**p if p < 2 else 0

    # Replace from the right so each lookup still sees the original prefix.
    rules.append("feature ccmp {")
    for p in (3, 2, 1):
        rules.append(f"lookup Pos{p} {{ sub {'@p0 ' * p}@p0' by @p{p}; }} Pos{p};")
    # Keep each advance small enough for font metrics and browser text layout.
    rules.append("lookup Expand {")
    for p in (2, 3):
        for code, glyph in enumerate(glyphs[p], 1):
            n, r = divmod(code * 27**p, 6561)
            sequence = ["unit6561"] * n + ["unit729"] * (r // 729)
            rules.append(f"sub {glyph} by {' '.join(sequence)};")
    rules.append("} Expand;")
    # 6,561-unit advances can hit the renderer's per-glyph limit when zoomed.
    # Split a group of nine here to avoid repeating it in every substitution.
    rules.append("lookup Split { sub unit6561 by " + "unit729 " * 9 + "; } Split; } ccmp;")

    builder.setupGlyphOrder(list(widths))
    cmap = {
        ord(char): glyph
        for ch, glyph in zip(ascii_lowercase, glyphs[0])
        for char in (ch, ch.upper())
    }
    cmap[ord("0")] = "unit729"  # 1ch measures exactly 729 input units.
    builder.setupCharacterMap(cmap)
    builder.setupGlyf({name: TTGlyphPen(None).glyph() for name in widths})
    builder.setupHorizontalMetrics({name: (width, 0) for name, width in widths.items()})
    builder.setupHorizontalHeader(ascent=12, descent=-4)
    builder.setupNameTable({"familyName": "Letter Meter", "styleName": "Regular"})
    builder.setupOS2(sTypoAscender=12, sTypoDescender=-4, usWinAscent=12, usWinDescent=4)
    builder.setupPost(keepGlyphNames=False)
    addOpenTypeFeaturesFromString(builder.font, "\n".join(rules))
    builder.font.recalcTimestamp = False
    builder.font["head"].created = builder.font["head"].modified = 3_800_000_000
    stream = BytesIO()
    builder.font.save(stream)
    return stream.getvalue()


if __name__ == "__main__":
    print(base64.b64encode(build_font()).decode("ascii"))
