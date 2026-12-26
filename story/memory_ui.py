"""Let readers change the word history while holding attention and sampling fixed."""

from pathlib import Path

from story import memory_css
from story.memory import HISTORY, MAX_CHARS

OPENING = (
    "Lily had a blue ball. She went to the park to play. It was a sunny day and "
    "the birds were singing. She ran and jumped in the grass. "
    "When it was time to go home, Lily could not find her blue"
)


LIMITATION = "The older summary loses word order, so the model can still mix up who owns what."


def customize(fields, detail=LIMITATION):
    fields.update(
        TITLE="Story memory",
        CONTEXT=HISTORY,
        WINDOW=str(HISTORY),
        PASS_COUNT=str(HISTORY // 2),
        MAX_CHARS=MAX_CHARS,
        OPENING=OPENING,
        STORIES_LINK='<strong aria-current="page">Stories</strong>',
        SOURCE_LINK=(
            '<a class="source" href="https://github.com/imranbarbhuiya/aftertype" '
            'aria-label="Source code on GitHub">Source'
            '<svg width="14" height="14" viewBox="0 0 16 16" fill="none" aria-hidden="true">'
            '<path d="M3.5 12.5 12 4M4.5 4H12v7.5" stroke="currentColor" '
            'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg></a>'
        ),
        HEAD_LABEL="2 blocks · 32-token attention",
        HELP="Set temperature to Off, change ball to kite and compare 32 with 128.",
        TRAINING="This model was fine-tuned on passages from",
        WINDOW_SWITCH=(
            '<div class="window history" role="radiogroup" aria-label="Memory length in tokens">'
            '<b>Memory</b><label><input id="short" type="radio" name="window" aria-label="32 tokens">'
            '<span>32</span></label><label><input id="full" type="radio" name="window" '
            'aria-label="128 tokens" checked><span>128</span></label></div>'
        ),
        EXTRA_CONTROLS=fields["EXTRA_CONTROLS"] + " + 1024 * var(--short,0)",
        PREFIX="".join(
            f'<span class="seed" style="--id:var(--slot{i})"></span>' for i in range(HISTORY)
        ),
    )
    fields["CONTEXT_INFO"] = (
        "Memory tracks when each word last appeared and adds a learned 24-number summary of the "
        "last 128 tokens. Switching to 32 shortens both memories. Faded words are outside that window. "
        f"The attention panel always numbers the newest 32 positions. {detail} "
        + fields["CONTEXT_INFO"]
    )
    fields["CONTEXT_INFO"] = fields["CONTEXT_INFO"].replace(
        "the same three tokens.",
        "the same three tokens. It checks the last occurrence of a word in the opening and its last two occurrences in the continuation.",
    )
    start, end = memory_css.layers()
    fields["PROJECTIONS"] = start + fields["PROJECTIONS"]
    fields["END_PROJECTIONS"] += end
    fields["SAMPLING_CSS"] += Path("story/memory.css").read_text()
