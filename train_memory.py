# /// script
# requires-python = ">=3.12"
# dependencies = ["mlx==0.33.0", "numpy==2.5.5"]
# ///
"""Fine-tune the two-block checkpoint with causal word and topic memories."""

import argparse
from pathlib import Path

import mlx.core as mx

import checkpoint
from sentence.data import corpus
from story import VOCAB, depth
from story.memory import CHANNELS, MODEL
from train_depth import tokens, train


def initialize():
    weights = checkpoint.decode(depth.load()["weights"])
    p = {k: mx.array(v, dtype=mx.float32) for k, v in weights.items()}
    p["topic"] = 0.04 * mx.random.normal((VOCAB, CHANNELS))
    p["project"] = mx.zeros((CHANNELS, depth.WIDTH))
    p["distant"] = 0.65 * p["recall"]
    return p


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus")
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--out", type=Path, default=MODEL)
    args = parser.parse_args()
    words = depth.load()["words"]
    head, _ = corpus(args.corpus)
    train(
        tokens(head, words),
        args.steps,
        words,
        args.out,
        initialize=initialize,
        length=192,
        batch_size=12,
        peak=0.0018,
    )
