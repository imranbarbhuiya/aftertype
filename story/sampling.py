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


def adjust(i, last):
    """Penalize a word if its most recent generated occurrence had this predecessor."""
    if i <= UNKNOWN:
        return ""
    return f" - var(--penalty,0) * max(0,1 - abs(var(--before{i},-1) - var(--c{last})))"


def bounds(rules, declare, units):
    # The best score in the first block is a lower bound on the global
    # maximum. Leave an extra 0.02 logit margin for CSS number serialization.
    rules.append(".step:not(.first){--later:1;")
    rules.append(declare("floor", f"calc(var(--bestBlock0) - {0.02 - math.log(MIN_P):.10g})"))
    mass = " + ".join(f"var(--h{i})" for i in range(units))
    rules.append(declare("mass", f"calc(({mass}) * 1.0001)"))
    rules.append("}")


def bounded_score(rules, i, direct, hidden, ceiling, last):
    # ReLU outputs are nonnegative, so the largest positive coefficient
    # times their sum bounds the whole hidden contribution. Repeat penalties
    # only decrease it. Always compute the full distribution on the first step.
    rules.append(f"  --d{i}:{direct};")
    upper = f"calc(var(--d{i}) + var(--mass) * {ceiling:.10g})"
    exact = f"calc(var(--d{i}) + {hidden}{adjust(i, last)})"
    return f"if(style(--later:1) and style(--floor > {upper}):var(--floor);else:{exact})"


def sampler(rules, declare, last):
    # Even after a word leaves the input window, it can retain
    # the previous token from its last use for the full run.
    rules.append(f"main:has(#reduce:checked){{--penalty:{PENALTY}}}")
    # Reparse the calculated ID before querying large integer values.
    rules.append(".step{" + declare("remember", "var(--winner)", "integer") + "}")
    for i in EMIT[1:]:
        rules.append(
            f"@container style(--remember:{i}){{.advance{{--before{i}:var(--old{last})}}}}"
        )
    for i, temp in enumerate(TEMPERATURES[1:], 1):
        rules.append(f"main:has(#temp{i}:checked){{--temperature:{temp};--level:{i}}}")
    for i in (1, 2, 3):
        rules.append(f"main:has(#rank{i}:checked){{--locked:{i}}}")
    rules.append(".entropy{" + declare("state", "var(--seed)", "integer") + "}")
    # Resolve settings once. Matching :has() on every .step can cause a
    # length change to invalidate even the already computed first token.
    rules.append("main:has(:where(.temps input:checked:not(#temp0))){--sampling:1}")
    rules.append(".advance{--state:var(--draw);--skipTop:var(--sampling,0)}")
    rules.append(".step{")
    rules.append(declare("draw", f"mod(var(--state) * {MULTIPLIER},{MODULUS})", "integer"))
    rules.append("}")
    # Build a cumulative distribution in small blocks to bound the length
    # of var() dependency chains. Ignore candidates below min-p before scaling.
    rules.append("@container style(--sampling:1){.step{")
    ends = []
    picks = []
    for block, start in enumerate(range(0, len(EMIT), 32)):
        group = EMIT[start : start + 32]
        base = f"base{block}"
        rules.append(declare(base, "calc(" + " + ".join(ends) + ")" if ends else "0"))
        # Most blocks have no eligible words. Skip their exponentials and
        # cumulative search, preserving the original order within active ones.
        active = f"use{block}"
        scores = ",".join(f"var(--z{i})" for i in group)
        eligible = f"sign(max(0,max({scores}) - var(--best) + {-math.log(MIN_P):.10g}))"
        rules.append(declare(active, eligible, "integer"))
        prev = "0"
        choices = []
        for i in group:
            delta = f"(var(--z{i}) - var(--best))"
            weight = f"max(0,sign({delta} + {-math.log(MIN_P):.10g})) * exp({delta} / var(--temperature))"
            rules.append(
                declare(f"run{i}", f"if(style(--{active}:1):calc({prev} + {weight});else:0)")
            )
            prev = f"var(--run{i})"
            remaining = f"var(--{base}) + {prev} - var(--target)"
            choices.append(f"{i} + {VOCAB} * (1 - sign(max(0,{remaining})))")
        ends.append(prev)
        pick = f"if(style(--{active}:1):min({','.join(choices)});else:{2 * VOCAB})"
        rules.append(declare(f"pick{block}", pick, "integer"))
        picks.append(f"var(--pick{block})")
    mass = " + ".join(ends)
    rules.append(declare("target", f"calc(({mass}) * var(--draw) / {MODULUS})"))
    rules.append("  --winner:min(" + ",".join(picks) + ");\n}}")
