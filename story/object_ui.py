"""Show the last three ownership updates beside the opening story."""

from pathlib import Path

from story import association_ui
from story.objects import FRAME, ITEMS, PEOPLE

OPENING = (
    "Lily had a kite. Lily gave the kite to Mia. Mia gave the kite to Ben. "
    "It was a sunny day. They ran through the grass and played together in the park. "
    "After a while they sat down under a tree to eat their lunch. "
    "The kite was now with"
)


def customize(fields):
    association_ui.customize(fields)
    fields.update(
        TITLE="Object memory",
        OPENING=OPENING,
        HELP="Change the second “gave” to “showed” and press Tab. Who has the kite now?",
        SETTINGS=(
            '<div class="ownership"><label class="reduce"><input id="updates" type="checkbox" checked>Track owners</label>'
            '<div class="trail" aria-label="Recent owners in the opening"><b></b>'
            '<span class="oldest"></span><span class="middle"></span><strong></strong></div>'
            '<span class="empty">No owner found for this prediction</span>'
            '<span class="disabled">Owner memory is off</span></div>'
        )
        + fields["SETTINGS"],
        EXTRA_CONTROLS=fields["EXTRA_CONTROLS"] + " + 4096 * var(--updating,0)",
        TRAINING="The memory layers learned from randomized examples and story passages. The base model learned from passages",
        CONTEXT_INFO=(
            f"</p><p>Track owners uses a learned filter over {FRAME} tokens to decide when to save a person "
            f"and an object together. It recognizes {len(PEOPLE)} names and family words and {len(ITEMS)} objects. "
            "The row shows up to three guesses for the opening, oldest first. The model uses only the latest owner. "
            "A second filter decides when to raise a name or object’s score. It can miss a handoff or mistake a mention for one. "
            "Two objects with the same word share one entry.</p><p>"
        )
        + fields["CONTEXT_INFO"],
    )
    fields["SAMPLING_CSS"] += "\n" + Path("story/objects.css").read_text()
