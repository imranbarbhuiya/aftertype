"""Architecture of the two-block model. Offsets count backwards from the newest token."""

from pathlib import Path

import checkpoint

DEFAULT_SEED = 27164
LIMIT = 128
WIDTH = 64
HEADS = 4
DEPTH = 12
HIDDEN = 128
WINDOWS = (9, 24)
CONTEXT = 1 + sum(n - 1 for n in WINDOWS)
EPS = 1e-5
NAME_COST = 2.5
TRIPLE_COST = 3.5
INTRODUCTIONS = {"friend", "named", "called"}
MODEL = Path("story/deep.json")

# Fixed across checkpoints. Avoid ambiguous common nouns such as "spot" and "rose".
# fmt: off
NAMES = {
    "amy", "ann", "anna", "bella", "ben", "billy", "bob", "bobo", "emma", "fred", "jack",
    "jane", "jen", "jerry", "jill", "joe", "john", "leo", "lila", "lily", "lisa", "lucy",
    "luna", "max", "mia", "mimi", "momo", "ollie", "remy", "sally", "sam", "sara", "sarah",
    "sue", "tim", "timmy", "tom", "tommy",
}
# fmt: on


def load():
    return checkpoint.read(MODEL)
