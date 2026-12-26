"""Show the active expert, including the routing decision for each generated word."""

from pathlib import Path

from story.experts import COUNT


def customize(fields):
    # The second and third passes use the same 24 keys. Show the new
    # weights in the same eight-column view without adding another set of inputs.
    third = []
    for head in range(4):
        cells = "".join(
            f'<span class="cell" style="--a:var(--cross{head}_{i})"></span>' for i in range(32)
        )
        third.append(f'<div class="head"><span>Head {head + 1}</span>{cells}</div>')
    attention = (
        fields["ATTENTION"]
        .replace(
            '</span></label></div><div class="positions"',
            '</span></label><label><input type="radio" id="block3" name="block">'
            '<span>Block 3</span></label></div><div class="positions"',
        )
        .replace('aria-label="Block 2 positions"', 'aria-label="Attention positions"')
    )
    attention += (
        '<p class="cross-help">Block 3 looks at the same positions again, this time using the story memory.</p>'
        '<div class="matrix cross-map"><div class="columns"><b></b>'
        + fields["COLUMNS"]
        + "</div>"
        + "".join(third)
        + "</div>"
    )
    picker = (
        '<div class="routing"><label class="reduce"><input id="experts" type="checkbox" checked>'
        'Experts</label><span class="selected-expert">First prediction </span>'
        '<span class="bank-view" aria-hidden="true">'
        + "".join(f'<i style="--index:{i}"></i>' for i in range(COUNT))
        + '</span><span class="baseline">Object memory</span></div>'
    )
    fields.update(
        TITLE="Mixture of experts",
        HEAD_LABEL=f"3 attention passes · {COUNT} experts",
        HELP="Turn off Experts to compare with Object memory. Hover over a blue word to see its expert.",
        SETTINGS=fields["SETTINGS"].replace(
            '<div class="ownership">', '<div class="ownership">' + picker
        ),
        ATTENTION=attention,
        EXTRA_CONTROLS=fields["EXTRA_CONTROLS"] + " + 8192 * var(--routed,0)",
        CONTEXT_INFO=(
            "</p><p>After two attention blocks, a third pass asks a new question using the same keys and values as Block 2. "
            f"A decision tree uses the story so far to select one of {COUNT} feed-forward networks for each prediction. "
            "The strip marks the expert for the first prediction. Its number identifies a network, not a confidence score. "
            "Turn off Experts to skip both the third pass and the selected network.</p><p>"
            + fields["CONTEXT_INFO"]
        ),
        TRAINING="The new attention pass and experts learned to predict words in passages",
    )
    fields["SAMPLING_CSS"] += Path("story/experts.css").read_text()
