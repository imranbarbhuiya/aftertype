"""Parameters shared by the association reader, trainer and CSS generator."""

from hashlib import sha256
from pathlib import Path

import checkpoint
from story import memory
from story.depth import NAMES

QUERY = 12
BRIDGE = 4
RADIUS = 5
MIN_AGE = QUERY + RADIUS + 1
UNITS = 24
KINDS = 3
COLORS = [
    "red",
    "blue",
    "green",
    "yellow",
    "pink",
    "purple",
    "white",
    "black",
    "brown",
    "gray",
    "orange",
]
DECAY = 0.9
LOW, HIGH = -2, 15
MODEL = Path("story/associations.json")


def cues(data):
    """Use the frozen model's learned preference for reusing a word as a cue."""
    return [0.0] * 3 + [
        round(max(0.0, min(1.0, (value - 0.55) / 0.75)), 6)
        for value in data["weights"]["distant"]["values"]
    ]


def types(data):
    """Consider content words and names as values. Ignore weak recall and punctuation."""
    return [
        1 if word in NAMES else 2 if word in COLORS else 0 if strength >= 0.3 else -1
        for word, strength in zip(data["words"], cues(data), strict=True)
    ]


def load():
    data = memory.load()
    extra = checkpoint.read(MODEL)
    if extra["base"] != sha256(memory.MODEL.read_bytes()).hexdigest():
        raise ValueError("The retrieval head requires the matching story memory checkpoint")
    data["weights"].update(extra["weights"])
    return data
