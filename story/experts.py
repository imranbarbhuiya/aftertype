"""A third attention pass and one context-selected feed-forward network."""

from hashlib import sha256
from pathlib import Path

import checkpoint
from story import objects

MODEL = Path("story/experts.json")
LEVELS = 5
COUNT = 1 << LEVELS
UNITS = 256


def load(path=MODEL):
    data = objects.load()
    extra = checkpoint.read(path)
    if extra["base"] != sha256(objects.MODEL.read_bytes()).hexdigest():
        raise ValueError("The experts require the matching object memory checkpoint")
    data["weights"].update(extra["weights"])
    return data
