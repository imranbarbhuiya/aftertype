"""Vocabulary and dimensions for the bounded event log."""

from hashlib import sha256
from pathlib import Path

import checkpoint
from story import roles
from story.objects import ITEMS, PEOPLE

MODEL = Path("story/events.json")
CAPACITY = 10
HIDDEN = 32
SPAN = 16
SCALE = 8
MAX_GAIN = 14
MAX_LEAD = 2
# Class zero is the null operation for either task.
(
    SKIP,
    TAKE,
    PASS,
    SHOW,
    CURRENT,
    INITIAL,
    PREVIOUS,
    ACTOR,
    RECEIVER,
    RETURN,
    FIRST_ACTOR,
) = range(11)
WRITE = (SKIP, TAKE, PASS, SHOW, RETURN)
READ = (SKIP, CURRENT, INITIAL, PREVIOUS, ACTOR, RECEIVER, FIRST_ACTOR)
# Group inflections for the action key. The classifier learns which actions
# update custody, including when the same action is negated or only planned.
# fmt: off
ACTIONS = (
    {"had","has","have"}, {"held","hold","holding"}, {"found","find"},
    {"caught","catch"}, {"gave","give","gives"}, {"showed","show"},
    {"got","get"}, {"took","take","takes"}, {"picked","pick"},
    {"threw","throw"}, {"kicked","kick"}, {"brought"}, {"kept","keep"},
    {"rolled","roll"}, {"put","puts"}, {"pushed","push"}, {"shared","share"},
    {"bought","buy"}, {"made","make","makes"}, {"carry"},
    {"dropped"}, {"lost"}, {"saw","see","sees"},
    {"wanted","want","wants"}, {"liked","like","likes"}, {"looked","look"},
    {"asked","ask"}, {"went","go","goes"}, {"played","play"},
    {"pulled","pull"}, {"hit"}, {"hid","hide"}, {"wore","wear"},
    {"grabbed"}, {"opened","open"}, {"loved","love","loves"}, {"used","use"},
)
CUTS = {".","and","but","then","because","when","so","while","as","or"}
OTHER, PERSON, ITEM, IT = 1, 2, 3, 4
GROUPS = (
    PEOPLE, ITEMS | {"toy"}, {"it"}, {"he","she","they"}, {"his","her","my","their"}, {"him","them"},
    {"was","is","were","are","be"}, {"still","now","finally","last","end","later"},
    {"first","once"}, {"before","earlier"}, {"after"}, {"owner"}, {"with"},
    {"to"}, {"from"}, {"for"}, {"in","inside"}, {"hands","hand"}, {"of"},
    {"who","that"}, {"one","boy","girl","friend","man","lady","kid","child"},
    {"did","does"}, {"not","no","never","cannot"}, {"could","would","will","tried","might","decided","wished","pretended"},
    {"named","called","name"}, {"at","on","by","under","near"}, {"a","the","an"}, {"new"},
    {"back"}, {"other","another"}, {"little","big","small","nice","old","happy"}, {"time","day"},
)
# fmt: on
VERB = len(GROUPS) + 2
TAGS = VERB + len(ACTIONS)


def tags(words):
    by_word = {w: j for j, group in enumerate(GROUPS + ACTIONS, 2) for w in group}
    assert len(by_word) == sum(map(len, GROUPS + ACTIONS))
    return [
        0 if not i or w in CUTS else by_word.get(w, OTHER) for i, w in enumerate(words)
    ]


def load(path=MODEL):
    data = roles.load()
    extra = checkpoint.read(path)
    if extra["base"] != sha256(roles.MODEL.read_bytes()).hexdigest():
        raise ValueError("Events needs the matching role reader")
    data["weights"].update(extra["weights"])
    return data


def action(word):
    return VERB + next(i for i, group in enumerate(ACTIONS) if word in group)


GIVE = action("gave")
OBTAIN = (action("got"), action("took"))
