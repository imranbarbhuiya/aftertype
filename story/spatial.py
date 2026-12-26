"""Word classes, operations and limits of the location graph."""

from hashlib import sha256
from pathlib import Path

import checkpoint
from story import events
from story.objects import ITEMS, PEOPLE
from story.roles import PLACES

MODEL = Path("story/spatial.json")
CAPACITY = 12
HOPS = 6
HIDDEN = 32
# People can be intermediate links, but cannot be returned as place names.
PERSON_OFFSET = 2048
SKIP, MOVE, PUT, TAKE, GIVE, DROP, CARRY, BACK, WHERE, INSIDE = range(10)
WRITE = (SKIP, MOVE, PUT, TAKE, GIVE, DROP, CARRY, BACK)
READ = (SKIP, WHERE, INSIDE)

# Distinguish a naming class from the token ID used as the graph key.
# fmt: off
CONTAINERS = {"bag","basket","box","bowl","bottle","bucket","cup","jar","pot","pocket","net","cage","sack","vase","car","truck","boat","ship","train","plane","bus"}
THINGS = (ITEMS | {"toy","toys","books","apples","stone","puzzle","paper","clothes","food","bread","button","seed","juice","milk","water","watch","treat","plate","doll","teddy","baby"}) - CONTAINERS
SITES = (PLACES | {"shop","outside","world","side","party","yard"}) - THINGS - CONTAINERS - {"desk","playground"}
PERSON, PRONOUN, THING, CONTAINER, SITE, IT = range(2,8)
GROUPS = (
    PEOPLE, {"he","she","they"}, THINGS, CONTAINERS, SITES, {"it","them"},
    {"the","a","an"}, {"her","his","their","my"}, {"in"}, {"inside"}, {"at"}, {"on","under","behind","near","by"},
    {"into","to"}, {"from"}, {"now","finally","today","later","end"}, {"still"}, {"with"}, {"of"}, {"where","place","spot"},
    {"not","no","never","cannot","without"}, {"will","would","could","might","can","should","wanted","decided","pretended","tried","want","wants","plan","hoped","asked","if"},
    {"back"}, {"down"}, {"up"}, {"out"}, {"who","one"}, {"did","does"}, {"there"}, {"before","first","once"},
    {"new","red","blue","big","little","small","green","yellow","old","nice","pretty","happy","good"}, {"other","another"},
    {"way","trip"}, {"time","day"}, {"through","towards","away","around"}, {"him","me"}, {"also","too","just","quickly","again"},
)
VERBS = (
    {"is","was","were","are","been","be"}, {"put","puts","hid","hide","hidden"},
    {"move","moved","brought","carry","drive","drove","pushed","pulled"},
    {"walked","went","go","walk","ran","run","came","flew","goes","jumped","hopped","got","arrived","stepped"},
    {"left","leave","dropped","forgot"}, {"took","take","takes"}, {"gave","give","gives"},
    {"picked","pick","grabbed","bought","found","get"}, {"had","has","have","held","hold","kept","keep","holding","wore"},
    {"saw","watched","looked","see","liked","showed","show","loved","opened","closed","played","used","thought","look","lost","needed","told"},
    {"stayed","sat","stood","lived","lay","landed","reached","stopped","fell","waited","stay","sleep","playing","sitting"},
)
# fmt: on
VERB = len(GROUPS) + 2
TAGS = VERB + len(VERBS)


def tags(words):
    by_word = {w: j for j, group in enumerate(GROUPS + VERBS, 2) for w in group}
    assert len(by_word) == sum(map(len, GROUPS + VERBS))
    return [
        0 if not i or w in events.CUTS else by_word.get(w, 1)
        for i, w in enumerate(words)
    ]


def load(path=MODEL):
    data = events.load()
    extra = checkpoint.read(path)
    if extra["base"] != sha256(events.MODEL.read_bytes()).hexdigest():
        raise ValueError("Spatial needs the matching Events checkpoint")
    data["weights"].update(extra["weights"])
    return data
