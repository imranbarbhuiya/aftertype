"""Vocabulary and checkpoint for an event-based ownership memory."""

from hashlib import sha256
from pathlib import Path

import checkpoint
from story import association
from story.depth import NAMES

MODEL = Path("story/objects.json")
FRAME = 10
HIDDEN = 16
PEOPLE = NAMES | {"mom", "dad", "mommy", "daddy", "grandma"}
# The vocabulary supplies possible keys and values, not the relation between them.
# fmt: off
ITEMS = {
    "apple", "bag", "ball", "balloon", "basket", "bell", "bike", "blanket", "boat", "book",
    "bowl", "box", "car", "coat", "cookie", "cup", "doll", "dress", "drum", "flower", "gift",
    "hat", "key", "kite", "map", "picture", "plane", "ring", "robot", "rope", "scarf", "shell",
    "shirt", "spoon", "stick", "stone", "teddy", "train", "truck", "watch", "blocks", "star",
    "sandwich", "cheese", "cake", "bone", "coin", "rock", "treasure", "puzzle", "bird", "bunny",
    "duck", "pet", "dog", "cat", "mouse", "rabbit", "frog", "bear", "lion", "puppy", "kitten",
    "leaf", "butterfly", "carrot", "letter", "phone", "candy", "shoes", "lamp", "net", "money",
    "pillow", "flowers", "jar", "bucket", "ship", "fish", "egg", "vase", "pot", "bread",
}
# Shared features let rare names, objects and verbs use the same weights.
# 0 is padding and 1 is a word outside these groups.
GROUPS = (
    {"."}, PEOPLE, ITEMS,
    {"had","has","have"}, {"got","get","took","found","bought","picked","made"},
    {"held","holding","wore","kept","keep"}, {"gave","give","gives","brought"},
    {"showed","show","shared","asked","told"}, {"looked","saw","watched","see","liked","loved"},
    {"want","wants","wanted","decided","could","would","will","can"},
    {"not","never","no"}, {"to"}, {"for"}, {"with"}, {"from"}, {"was","is","became"},
    {"owner"}, {"of"}, {"a","an","the"}, {"he","she"}, {"her","his","their"},
    {"it","them"}, {"now","still","then","later","finally","again","back"},
    {"new","own","only"}, {"hand","hands"}, {"in","on","by","at","up","into"},
    {"and","but"}, {"went","ran","walked","came"}, {"lost","left"}, {"play","played"},
    {"put","use","used","take","carry","pick"}, {"toy","little","big","nice","pretty"},
    set(association.COLORS),
)
# fmt: on
PERSON, ITEM = 3, 4
TAGS = len(GROUPS) + 2


def tags(words):
    groups = {w: i for i, group in enumerate(GROUPS, 2) for w in group}
    assert len(groups) == sum(map(len, GROUPS))
    assert set(groups).difference(words) <= {"."}
    return [0, 2] + [groups.get(w, 1) for w in words[2:]]


def load():
    data = association.load()
    extra = checkpoint.read(MODEL)
    if extra["base"] != sha256(association.MODEL.read_bytes()).hexdigest():
        raise ValueError("The ownership layer requires the matching association checkpoint")
    data["weights"].update(extra["weights"])
    return data
