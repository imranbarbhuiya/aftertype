"""Measure pairs of tokens in one native input using OpenType features."""

from io import BytesIO
from string import ascii_lowercase

from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen

from story import VOCAB as BASE

CALIBRATION = BASE
TRIM = 30  # Limit each lookup's lookahead, even for the oldest pair.


def passes(context):
    """Read two token IDs per pass."""
    if context < 2 or context > 128 or context % 2:
        raise ValueError("Expected an even token count from 2 to 128")
    return range(1, context // 2 + 1)


def feature(phase):
    """Continue past the twenty stylistic sets with character variants."""
    return f"ss{phase:02d}" if phase <= 20 else f"cv{phase - 20:02d}"


def build_font(tokens: list[str], context=8) -> bytes:
    """Measure (previous * BASE + current) / BASE ch, after skipping trailing tokens.

    Each successive feature skips two more trailing tokens, starting at
    zero for ss01. Spaces and commas separate words. Periods count as one
    token. Each missing token reads as zero.
    """
    offsets = [2 * (i - 1) for i in passes(context)]
    words = tokens[3:]
    if len(tokens) != BASE or len(set(words)) != len(words):
        raise ValueError("Expected 1023 distinct vocabulary words after the special IDs")
    if not all(w.isascii() and w.isalpha() and w.islower() for w in words):
        raise ValueError("Words must contain only lowercase ASCII letters")

    widths = {
        ".notdef": 0,
        "space": 0,
        "discard": 0,
        "unit": CALIBRATION,
        "b16": 0,
        "b256": 0,
    }
    widths.update({c: 0 for c in ascii_lowercase})
    cmap = {ord(c): c.lower() for c in ascii_lowercase + ascii_lowercase.upper()}
    cmap.update({ord(" "): "space", ord(","): "space", ord("."): "t1", ord("0"): "unit"})
    ligatures = []
    singles = []
    expand = []
    for i in range(1, BASE):
        widths[f"t{i}"] = i
        widths[f"p{i}"] = 0
        if i >= 3 and len(tokens[i]) > 1:
            ligatures.append(f"sub {' '.join(tokens[i])} by t{i};")
        # Write the high digit in hexadecimal to limit each substitution's
        # length. Expand the two powers of sixteen in shared lookups below.
        blocks, rest = divmod(i, 256)
        groups, units = divmod(rest, 16)
        parts = ["b256"] * blocks + ["b16"] * groups + ["unit"] * units
        expand.append(f"sub p{i} by {' '.join(parts)};")
    for c in ascii_lowercase:
        i = tokens.index(c, 3) if c in words else 2
        singles.append(f"sub {c} by t{i};")

    def group(name, prefix, start):
        return f"@{name} = [" + " ".join(f"{prefix}{i}" for i in range(start, BASE)) + "];"

    rules = [
        group("word", "t", 2),
        group("token", "t", 1),
        group("prev", "p", 1),
        "feature ccmp {",
        "lookup Words {",
        *ligatures,
        "} Words;",
        "lookup Letters {",
        *singles,
        "} Letters;",
        # A word split into multiple glyphs is unknown, even if it contains
        # vocabulary words. Preserve just its last glyph and mark it unknown.
        "lookup Fragments { sub @word' @word by discard; } Fragments;",
        "lookup Unknown { sub discard @word' by t2; } Unknown;",
        "lookup Join { sub space by NULL; sub discard by NULL; } Join;",
        "} ccmp;",
    ]
    # Scan left to right. Keep a token only when enough tokens follow it.
    # Compose long skips from distinct lookups. Reusing a lookup twice in
    # one feature can cause the shaper to apply it only once.
    for skip in offsets[1:]:
        if skip > TRIM and skip % TRIM:
            continue
        later = " @token" * min(skip, TRIM)
        rules.append(
            f"lookup Trim{skip} {{ ignore sub @token'{later}; "
            f"sub @token' by discard; }} Trim{skip};"
        )
    rules.extend(
        [
            "lookup Older { sub @token' @token @token by discard; } Older;",
            "lookup Previous { sub @token' @token by @prev; } Previous;",
            "lookup Expand {",
            *expand,
            "} Expand;",
            "lookup Blocks { sub b256 by " + "b16 " * 16 + "; } Blocks;",
            "lookup Units { sub b16 by " + "unit " * 16 + "; } Units;",
        ]
    )
    for i, skip in enumerate(offsets, 1):
        tag = feature(i)
        chunks = list(range(TRIM, skip + 1, TRIM))
        if skip % TRIM:
            chunks.append(skip % TRIM)
        trim = " ".join(f"lookup Trim{chunk};" for chunk in chunks)
        rules.append(
            f"feature {tag} {{ {trim} lookup Older; lookup Previous; "
            f"lookup Expand; lookup Blocks; lookup Units; }} {tag};"
        )
    builder = FontBuilder(16, isTTF=True)
    builder.setupGlyphOrder(list(widths))
    builder.setupCharacterMap(cmap)
    builder.setupGlyf({name: TTGlyphPen(None).glyph() for name in widths})
    builder.setupHorizontalMetrics({name: (width, 0) for name, width in widths.items()})
    builder.setupHorizontalHeader(ascent=12, descent=-4)
    builder.setupNameTable({"familyName": "Story Meter", "styleName": "Regular"})
    builder.setupOS2(sTypoAscender=12, sTypoDescender=-4, usWinAscent=12, usWinDescent=4)
    builder.setupPost(keepGlyphNames=False)
    addOpenTypeFeaturesFromString(builder.font, "\n".join(rules))
    builder.font.recalcTimestamp = False
    builder.font["head"].created = builder.font["head"].modified = 3_800_000_000
    stream = BytesIO()
    builder.font.save(stream)
    return stream.getvalue()
