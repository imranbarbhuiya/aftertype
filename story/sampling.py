"""Sampling constants and CSS generation. Keep this module independent of NumPy."""

import math

from story import PERIOD, UNKNOWN, VOCAB

LONG_LIMIT = 48
MODULUS = 65521
MULTIPLIER = 251
MIN_P = 0.10
PENALTY = 2.5
TEMPERATURES = (0, 0.6, 0.9, 1.2)
DEFAULT_SEED = 12
EMIT = [PERIOD, *range(UNKNOWN + 1, VOCAB)]


def adjust(i):
    """Penalize a word if its most recent generated occurrence had this predecessor."""
    if i <= UNKNOWN:
        return ""
    return f" - var(--penalty,0) * max(0,1 - abs(var(--before{i},-1) - var(--c7)))"


def sampler(rules, declare):
    # The input window rolls over after eight tokens, but each word can retain
    # the previous token from its last use for the full run.
    rules.append(f"main:has(#reduce:checked){{--penalty:{PENALTY}}}")
    for i in EMIT[1:]:
        rules.append(f"@container style(--winner:{i}){{.advance{{--before{i}:var(--old7)}}}}")
    for i, temp in enumerate(TEMPERATURES[1:], 1):
        rules.append(f"main:has(#temp{i}:checked){{--temperature:{temp};--level:{i}}}")
    for i in (1, 2, 3):
        rules.append(f"main:has(#rank{i}:checked){{--locked:{i}}}")
    rules.append(".entropy{" + declare("state", "var(--seed)", "integer") + "}")
    rules.append(".advance{--state:var(--draw)}")
    rules.append(".step{")
    rules.append(declare("draw", f"mod(var(--state) * {MULTIPLIER},{MODULUS})", "integer"))
    rules.append("}")
    # Build a cumulative distribution in small blocks to bound the length
    # of var() dependency chains. Ignore candidates below min-p before scaling.
    rules.append("main:has(:where(.temps input:checked:not(#temp0))) .step{")
    ends = []
    picks = []
    for block, start in enumerate(range(0, len(EMIT), 32)):
        group = EMIT[start : start + 32]
        base = f"base{block}"
        rules.append(declare(base, "calc(" + " + ".join(ends) + ")" if ends else "0"))
        prev = "0"
        choices = []
        for i in group:
            delta = f"(var(--z{i}) - var(--best))"
            weight = f"max(0,sign({delta} + {-math.log(MIN_P):.10g})) * exp({delta} / var(--temperature))"
            rules.append(declare(f"run{i}", f"calc({prev} + {weight})"))
            prev = f"var(--run{i})"
            remaining = f"var(--{base}) + {prev} - var(--target)"
            choices.append(f"{i} + {VOCAB} * (1 - sign(max(0,{remaining})))")
        ends.append(prev)
        rules.append(declare(f"pick{block}", "min(" + ",".join(choices) + ")", "integer"))
        picks.append(f"var(--pick{block})")
    mass = " + ".join(ends)
    rules.append(declare("target", f"calc(({mass}) * var(--draw) / {MODULUS})"))
    rules.append("  --winner:min(" + ",".join(picks) + ");\n}")
