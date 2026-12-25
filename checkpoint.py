"""Per-channel signed int8 storage shared by the trainer, reference and CSS compiler."""

import json
from pathlib import Path


def encode(params):
    import numpy as np

    tensors = {}
    for name, values in params.items():
        # One scale per projection output. Keep small parameters in floating point.
        if values.ndim == 1 or values.size < 256:
            tensors[name] = {"values": values.astype(float).round(8).tolist()}
            continue
        scale = np.abs(values).max(axis=0).astype(float) / 127
        scale = np.where(scale > 0, scale, 1.0)
        tensors[name] = {
            "scale": scale.tolist(),
            "values": np.rint(values / scale).astype("int8").tolist(),
        }
    return tensors


def save(params, path):
    Path(path).write_text(json.dumps(encode(params), separators=(",", ":")) + "\n")


def read(path="weights.json"):
    return json.loads(Path(path).read_text())


def load(path="weights.json"):
    return decode(read(path))


def decode(tensors):
    import numpy as np

    return {
        name: np.array(entry["values"], dtype=float) * entry.get("scale", 1)
        for name, entry in tensors.items()
    }
