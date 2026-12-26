"""Display the four latest changes for the object in the opening question."""

from pathlib import Path

from story.events import CAPACITY, SPAN

OPENING = "Jerry kicked the ball. Timmy caught it. He gave it to Lily. Lily gave it back. The ball was now with"
OTHER = OPENING.replace("Timmy", "Ben")
PRESETS = (
    OPENING,
    OTHER,
    "Timmy",
    "Ben",
    "Switch the catcher. Who gets the ball back from Lily?",
)


def customize(fields):
    trail = "".join(f'<span class="stop s{i}"></span>' for i in reversed(range(4)))
    control = (
        '<div class="event-log"><label class="reduce"><input type="checkbox" id="events" checked>Events</label>'
        '<div class="journey" aria-label="Recent holders in order"><b></b>'
        + trail
        + "</div>"
        '<span class="no-event">No holder history</span><span class="event-off">Event memory is off</span></div>'
    )
    fields.update(
        TITLE="Story events",
        OPENING=OPENING,
        HELP="Change Timmy to Ben and press Tab. Who gets the ball back from Lily?",
        SETTINGS=fields["SETTINGS"].replace(
            '<div class="ownership">', '<div class="ownership">' + control
        ),
        EXTRA_CONTROLS=fields["EXTRA_CONTROLS"] + " + 32768 * var(--usingEvents,0)",
        CONTEXT_INFO=(
            f"</p><p>Events reads short clauses of up to {SPAN} tokens. A trained network decides which actions to save "
            f"and how to read the last {CAPACITY} events. CSS follows who held each object, so “it” can refer to a "
            "previous object and “back” can return it to an earlier holder. The arrows show up to four changes for the "
            "opening question. They can differ from the prediction if you ask about an earlier action. "
            "An event answer replaces the name boosts from Roles and Track owners. It can be wrong, especially "
            "when people share objects or a pronoun could mean more than one thing.</p><p>"
            + fields["CONTEXT_INFO"]
        ),
        TRAINING="The event reader learned from randomized examples and passages",
    )
    fields["SAMPLING_CSS"] += Path("story/events.css").read_text()
