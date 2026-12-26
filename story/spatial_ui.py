"""Show the location path used for the opening prediction."""

from pathlib import Path

from story.spatial import CAPACITY, HOPS

OPENING = (
    "The key was in a box. The box was in a bag. Mia took the bag. "
    "Ben ran to the park. Mia ran to the beach. The key was now at the"
)
OTHER = OPENING.replace("Mia took", "Ben took")
PRESETS = (
    OPENING,
    OTHER,
    "Mia",
    "Ben",
    "Switch who took the bag. Where did the key end up?",
)


def customize(fields):
    route = []
    rules = []
    for i in range(HOPS + 1):
        route.append(f'<span class="hop h{i}"></span>')
        rules.append(
            f".h{i}{{--place:var(--spatialPath{i})}}"
            f"@container style(--spatialPath{i}:0){{.h{i}{{display:none}}}}"
            f"@container style(--spatialPath{i}:var(--spatialAnswer)){{.h{i}::after{{"
            "color:#116554;background:#d9f1eb;padding:3px 9px;border-radius:6px;font-weight:600}}"
        )
    control = (
        '<div class="spatial"><label class="reduce"><input type="checkbox" id="spatial" checked>Spatial</label>'
        '<div class="route" aria-label="Location path for the first prediction">'
        + "".join(route)
        + '</div><span class="no-route">No location prediction</span>'
        '<span class="route-off">Location memory is off</span></div>'
    )
    fields.update(
        TITLE="Spatial memory",
        OPENING=OPENING,
        HELP="Change “Mia took” to “Ben took” and press Tab. Where did the key end up?",
        SETTINGS=fields["SETTINGS"].replace(
            '<div class="ownership">', '<div class="ownership">' + control
        ),
        EXTRA_CONTROLS=fields["EXTRA_CONTROLS"] + " + 65536 * var(--usingSpace,0)",
        CONTEXT_INFO=(
            f"</p><p>Spatial keeps up to {CAPACITY} location updates. A trained network reads each short clause. "
            "CSS links an object to its container or carrier and a person to a place. Moving a bag moves its contents. "
            "Dropping the bag keeps it at the carrier’s last known location. "
            f"The arrows follow up to {HOPS} links for the first prediction. Try ending with “The key was still inside the” "
            "to follow just one link. A location answer takes priority over the other readers. "
            "The model can confuse pronouns or two objects with the same name.</p><p>"
            + fields["CONTEXT_INFO"]
        ),
        TRAINING="The location reader learned from randomized examples and passages",
    )
    fields["SAMPLING_CSS"] += Path("story/spatial.css").read_text() + "".join(rules)
