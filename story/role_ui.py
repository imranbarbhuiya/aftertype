"""Show the source word chosen by the alignment head for the first prediction."""

from pathlib import Path

from story.memory import HISTORY

OPENING = "Mia painted a star. Lily painted a fish. The girl who painted the star was"
OTHER = OPENING.replace("the star", "the fish")
PRESETS = (
    OPENING,
    OTHER,
    "Star",
    "Fish",
    "Switch the painting to see who made it. Turn off Roles to compare.",
)


def customize(fields):
    control = (
        '<div class="role-read"><label class="reduce"><input id="roles" type="checkbox" checked>Roles</label>'
        '<span class="evidence"><b></b></span><span class="no-link">No role suggestion</span>'
        '<span class="no-roles">Role memory is off</span></div>'
    )
    fields.update(
        TITLE="Story roles",
        OPENING=OPENING,
        HELP="Change the last “star” to “fish” and press Tab. Turn off Roles to compare.",
        SETTINGS=fields["SETTINGS"].replace(
            '<div class="ownership">', '<div class="ownership">' + control
        ),
        EXTRA_CONTROLS=fields["EXTRA_CONTROLS"] + " + 16384 * var(--usingRoles,0)",
        CONTEXT_INFO=(
            "</p><p>The role reader looks for a word in the last clause that also appeared in an earlier clause. "
            "Some forms of a verb share a key. A small trained network scores nearby people and places "
            "using word classes and distances. It can pass, or raise one word’s score before sampling. "
            "The underline marks its source. If Track owners backs a different person, its choice takes priority. The model can still choose another word. "
            "A repeated word can mislead the reader, and the lists of names and places are limited.</p><p>"
            + fields["CONTEXT_INFO"]
        ),
        TRAINING="The role reader learned from randomized examples and passages",
    )
    fields["SETTINGS"] = fields["SETTINGS"].replace(
        '<span class="baseline">Object memory</span>',
        '<span class="baseline">Experts are off</span>',
    )
    fields["SAMPLING_CSS"] += Path("story/roles.css").read_text()
    fields["SAMPLING_CSS"] += "".join(
        f"@container style(--roleAge:{age}) and (not style(--roleCredit:0)){{.line>.seed:nth-child({HISTORY + 1 - age})::before"
        "{text-decoration:underline 2px #268276;text-underline-offset:.12em}}"
        for age in range(1, HISTORY + 1)
    )
