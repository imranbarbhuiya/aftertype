"""Attention inspector for the two-block story model."""

from pathlib import Path

from story.depth import DEFAULT_SEED


def local_map():
    """Show all nine inputs to the newest token in the first block."""
    slots = range(23, 32)
    columns = "".join(f'<span style="--id:var(--c{i})"></span>' for i in slots)
    rows = []
    for head in range(4):
        cells = "".join(
            f'<span class="cell" style="--a:var(--lo{head}_{i})"></span>' for i in slots
        )
        rows.append(f'<div class="head"><span>Head {head + 1}</span>{cells}</div>')
    return (
        '<div class="local-map">'
        "<p>Block 1 reads the newest token and up to eight before it. Dots mark empty slots.</p>"
        f'<div class="columns"><b></b>{columns}</div>{"".join(rows)}</div>'
    )


def customize(fields):
    """Keep the long reader and sampler. Switch views without changing inference."""
    groups = "".join(
        f'<label><input type="radio" id="from{start}" name="positions"'
        + (" checked" if start == 24 else "")
        + f"><span>{start + 1}–{start + 8}</span></label>"
        for start in (8, 16, 24)
    )
    fields.update(
        TITLE="Two blocks",
        DEFAULT_SEED=DEFAULT_SEED,
        STORIES_LINK='<strong aria-current="page">Stories</strong>',
        HEAD_LABEL="2 blocks · 4 heads each",
        HELP="The last 32 words and periods count. Lower temperatures favor more likely words.",
        TRAINING="This model was trained from scratch on passages",
        CONTEXT_INFO=(
            "</p><p>Block 1 looks back up to eight tokens at each position. "
            "Block 2 reads the latest 24 results, so the two blocks together can use 32 tokens. "
            "Choose a block to inspect its attention for the first prediction. "
            "The checkboxes switch off individual heads in Block 2 only.</p>"
            "<p>After the first draw, Reduce repeats also discourages repeating the same three tokens. "
            "Fewer new names lowers the odds of adding another name once a character is present. "
            "It recognizes 38 names and allows introductions after friend, named or called. "
            "It cannot prevent changes of subject."
        ),
        NAME_CONTROL='<label class="reduce names"><input id="names" type="checkbox" checked>Fewer new names</label>',
        WINDOW_SWITCH="",
        EXTRA_CONTROLS=" + 512 * var(--fewer,0)",
        ATTENTION=(
            '<div class="attention-title"><h2>Attention</h2>'
            '<div class="window" role="radiogroup" aria-label="Inspect attention by block">'
            '<label><input type="radio" id="block1" name="block"><span>Block 1</span></label>'
            '<label><input type="radio" id="block2" name="block" checked><span>Block 2</span></label>'
            '</div><div class="positions" role="radiogroup" aria-label="Block 2 positions">'
            + groups
            + '</div><span class="local-range">Positions 24–32</span></div>'
            + local_map()
            + '<p class="upper-help">Position 32 is the newest token. Toggle a Block 2 head to see its effect.</p>'
        ),
    )
    fields["SAMPLING_CSS"] += "\n" + Path("story/depth.css").read_text()
