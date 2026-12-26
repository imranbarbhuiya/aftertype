"""A bounded word history and a learned summary alongside 32-token attention."""

from pathlib import Path

import checkpoint
from story.depth import CONTEXT

HISTORY = 128
EARLIER = HISTORY - CONTEXT
CHANNELS = 24
MAX_CHARS = 1920
MODEL = Path("story/memory.json")


def load():
    return checkpoint.read(MODEL)
