"""Vocabulary features for a short alignment between two clauses."""

from hashlib import sha256
from pathlib import Path

import checkpoint
from story import experts
from story.objects import PEOPLE

MODEL = Path("story/roles.json")
QUERY = 9
RADIUS = 7
HIDDEN = 24
STRIDE = 2048
SCALE = 8
MAX_GAIN = 12
MAX_LEAD = 2
OFFSETS = tuple(range(-RADIUS, 0)) + tuple(range(1, RADIUS + 1))

# Token classes supply grammatical cues, never a particular story's answer.
# fmt: off
PLACES = {
    "backyard", "bag", "barn", "basket", "beach", "bed", "bench", "blanket", "boat", "bottle",
    "bowl", "box", "branch", "bucket", "building", "bus", "bush", "cage", "car", "castle", "cave",
    "chair", "closet", "cup", "desk", "dirt", "door", "farm", "fence", "field", "floor",
    "flowers", "forest", "garden", "gate", "grass", "ground", "hill", "hole", "home", "house",
    "jar", "kitchen", "ladder", "lake", "leaves", "mud", "nest", "net", "oven", "park", "path",
    "pillow", "plane", "plate", "playground", "pocket", "pond", "pool", "pot", "river", "road",
    "rock", "room", "sand", "school", "sea", "seat", "shelf", "ship", "sky", "slide", "snow",
    "store", "street", "swing", "table", "tent", "tower", "town", "train", "tree", "trees",
    "truck", "wall", "water", "window", "woods", "yard",
}
# fmt: on
# Share a key across common inflections. Unlisted content words match exactly.
FAMILIES = """
run ran runs running
walk walks walked walking
sing sang singing sings
cry cried crying
laugh laughed laughing
smile smiles smiled smiling
fall fell falling
fly flies flew flying
catch caught catching
see saw sees seen seeing
find found finding
make made makes making
eat eats ate eating
hide hid hiding hidden
give gave gives giving
take took takes taking
do did doing
sit sat sitting
stand stood standing
sleep slept sleeping
lose lost losing
win won winning
swim swam swimming
drink drank drinking
write wrote writing
buy bought buying
think thought thinking
wear wore wearing
break broke broken breaking
come came comes coming
tell told tells telling
draw drew drawing
hold held holding
throw threw throwing
ride rode riding
hear heard hears
go went going goes
grow grew growing
try tried tries trying
build built building
dance danced dancing
move moved moving
say said says
want wanted wants
have had has
get got getting
leave left leaving
put puts putting
hop hopped hopping
dig dug digging
blow blew blowing
feel felt feels feeling
bring brought
keep kept
shake shook
teach taught
"""
# fmt: off
EXTRA_VERBS = {
    "ask", "call", "carry", "chase", "clap", "climb", "close", "cook", "count", "cut", "fix",
    "follow", "help", "hit", "hug", "hurt", "join", "jump", "kick", "learn", "like", "listen",
    "live", "look", "love", "need", "open", "paint", "pick", "play", "pull", "push", "race",
    "reach", "read", "rest", "roll", "save", "scare", "share", "shout", "show", "smile", "splash",
    "start", "stay", "stop", "talk", "thank", "touch", "turn", "use", "wait", "want", "watch",
    "wave", "wish", "work",
}
# fmt: on
# Zero is left padding. Clauses limit alignments on the source and query sides.
CUT, PERSON, PLACE = 1, 2, 3
GROUPS = (
    {".", "and", "but", "then", "or", "because", "when", "so"},
    PEOPLE,
    PLACES,
    {"who"},
    {"was", "is", "were", "are", "be", "became"},
    {"a", "an", "the", "some"},
    {"that", "which"},
    {"name", "called", "named"},
    {"one", "boy", "girl", "man", "lady", "kid", "child", "friend", "person"},
    {"he", "she", "they", "it", "them", "we", "him", "her", "i", "you", "his", "their"},
    {"of"},
    {"with", "for", "from"},
    {"in", "inside", "into"},
    {"on", "over"},
    {"under", "behind", "by", "near", "at", "through", "around"},
    {"to"},
    {"not", "no", "never"},
    {"did", "does", "could", "can", "would", "will", "had", "has"},
    {"very", "little", "big", "nice", "small", "new", "more", "good", "happy", "sad"},
    {
        "still",
        "now",
        "just",
        "there",
        "also",
        "only",
        "always",
        "again",
        "too",
        "first",
    },
    {
        "got",
        "put",
        "went",
        "found",
        "saw",
        "sat",
        "lived",
        "left",
        "hid",
        "looked",
        "stayed",
    },
)
NEGATIVE = 17
VERB, OTHER = len(GROUPS) + 1, len(GROUPS) + 2
TAGS = OTHER + 1
READABLE = {PERSON, PLACE, len(GROUPS), VERB, OTHER}


def codes(words):
    """Pack grammatical class and shared word ID in one exact integer."""
    groups = {w: j for j, group in enumerate(GROUPS, 1) for w in group}
    families = [s.split() for s in FAMILIES.strip().splitlines()]
    for v in sorted(EXTRA_VERBS):
        families.append([v, v + "ed", v + "d", v + "ing", v + "s"])
    forms = {}
    for family in families:
        root = next((words.index(w) for w in family if w in words), None)
        if root is not None:
            for w in family:
                forms.setdefault(w, root)
    result = []
    for i, w in enumerate(words):
        group = groups.get(
            w, VERB if w in forms or w.endswith(("ed", "ing")) else OTHER
        )
        if i in (0, 2):
            group = 0 if not i else OTHER
        key = forms.get(w, i) if i > 2 and group in READABLE else 0
        result.append(group * STRIDE + key)
    return result


def load(path=MODEL):
    data = experts.load()
    extra = checkpoint.read(path)
    if extra["base"] != sha256(experts.MODEL.read_bytes()).hexdigest():
        raise ValueError("Role retrieval needs its matching experts checkpoint")
    data["weights"].update(extra["weights"])
    return data
