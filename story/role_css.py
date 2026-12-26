"""Compile the learned edge scorer and a bounded, clause-local pointer in CSS."""

from network_css import weighted
from story.depth import CONTEXT
from story.memory import HISTORY
from story.roles import (
    CUT,
    HIDDEN,
    MAX_GAIN,
    MAX_LEAD,
    NEGATIVE,
    OFFSETS,
    PERSON,
    PLACE,
    QUERY,
    SCALE,
    STRIDE,
    TAGS,
    codes,
)


def cache(words, rules, typed, local):
    """Shift one class and lexical key per position, including sampled tokens."""
    rules.append("main:has(#roles:checked){--usingRoles:1}")
    typed["markNow"] = "integer"
    local.add("markNow")
    marks = codes(words)
    for token, mark in enumerate(marks):
        if mark:
            rules.append(
                f"@container style(--token:{token}){{.memo,.project,.step{{--markNow:{mark}}}}}"
            )
    for a, b, selector in (
        ("A", "B", ".memo.odd,.project,.step"),
        ("B", "A", ".memo.even"),
    ):
        typed.update({f"mark{a}{i}": "integer" for i in range(1, HISTORY + 1)})
        shift = "".join(
            f"--mark{a}{i}:var(--mark{b}{i - 1});" for i in range(2, HISTORY + 1)
        )
        rules.append(f"{selector}{{--mark{a}1:var(--markNow);{shift}}}")
    copy = "".join(f"--markB{i}:var(--markA{i});" for i in range(1, HISTORY))
    rules.append(".load:not(.input0),.advance{" + copy + "}")
    return {i for i, mark in enumerate(marks) if mark // STRIDE in (PERSON, PLACE)}


def query(weights, var):
    """A 24-unit ReLU sees only grammatical classes from the current clause."""
    for lag in range(QUERY):
        var(f"rq{lag}", f"calc(var(--rt{lag + 1}) * (1 - var(--oldClause{lag + 1})))")
    inp = weights["roleInput"]
    for j, scale in enumerate(inp["scale"]):
        terms = []
        for lag in range(QUERY):
            start = lag * TAGS
            vals = [row[j] for row in inp["values"][start : start + TAGS]]
            cases = "".join(
                f"style(--rq{lag}:{i}):{x};" for i, x in enumerate(vals) if i
            )
            terms.append(f"if({cases}else:{vals[0]})")
        bias = weights["roleBias"]["values"][j]
        var(f"rh{j}", f"max(0,{bias} + {scale:.12g} * ({' + '.join(terms)}))")
    out = weights["roleOut"]
    for j, col in enumerate(zip(*out["values"])):
        dot = weighted([f"rh{a}" for a in range(HIDDEN)], col)
        bias, scale = weights["roleBase"]["values"][j], out["scale"][j]
        var(f"rs{j}", f"round(nearest,({bias} + {scale:.12g} * ({dot})) * {SCALE},1)")


def retrieve(weights, var, *, priority=None):
    """Max over query words, then over signed offsets, then over answer positions."""
    for age in range(1, HISTORY + 1):
        mark = f"var(--markA{age})"
        if age > CONTEXT:
            mark = f"({mark} * var(--wide))"
        var(f"rt{age}", f"round(down,{mark} / {STRIDE},1)")
        var(f"rk{age}", f"mod({mark},{STRIDE})")
        # Count boundaries from the end. A negation only blocks the source edge.
        ends = f"style(--rt{age}:{CUT})"
        var(f"oldClause{age}", f"if({ends}:1;else:var(--oldClause{age - 1},0))")
        cut = f"if({ends} or style(--rt{age}:{NEGATIVE}):1;else:0)"
        var(f"seg{age}", f"calc(var(--seg{age - 1},0) + {cut})")
    query(weights, var)
    width = QUERY + len(OFFSETS)
    # Upper bounds allow the common abstention case to skip the alignments.
    for k in range(2):
        start = k * width
        lag = ",".join(f"var(--rs{start + i})" for i in range(QUERY))
        band = ",".join(f"var(--rs{start + i})" for i in range(QUERY, width))
        var(f"possible{k}", f"sign(max(0,max({lag}) + max({band})))")
    var("armed", "calc(var(--usingRoles,0) * max(var(--possible0),var(--possible1)))")
    for age in range(1, HISTORY + 1):
        for k in range(2):
            hits = []
            for lag in range(QUERY):
                same = f"style(--rk{age}:var(--rk{lag + 1})) and style(--oldClause{lag + 1}:0)"
                hits.append(f"if({same}:var(--rs{k * width + lag});else:-10000)")
            enabled = f"style(--oldClause{age}:1) and style(--possible{k}:1) and (not style(--rk{age}:0))"
            var(f"match{k}_{age}", f"if({enabled}:max({','.join(hits)});else:-10000)")
    targets = []
    for age in range(1, HISTORY + 1):
        cases = []
        for k, kind in enumerate((PERSON, PLACE)):
            terms = []
            for band, offset in enumerate(OFFSETS):
                source = age + offset
                if 1 <= source <= HISTORY:
                    valid = f"style(--seg{age}:var(--seg{source})) and (not style(--rk{age}:var(--rk{source})))"
                    score = f"var(--match{k}_{source}) + var(--rs{k * width + QUERY + band})"
                    terms.append(f"if({valid}:calc({score});else:-10000)")
            cases.append(f"style(--rt{age}:{kind}):max({','.join(terms)});")
        # Low byte breaks exact ties by preferring the most recent answer.
        var(f"edge{age}", f"calc(256 * if({''.join(cases)}else:-10000) + {256 - age})")
        targets.append(f"var(--edge{age})")
    blocks = []
    for start in range(0, HISTORY, 32):
        var(f"bestEdge{start}", f"max(0,{','.join(targets[start : start + 32])})")
        blocks.append(f"var(--bestEdge{start})")
    var("bestEdge", f"if(style(--armed:1):max({','.join(blocks)});else:0)")
    var("roleGain", f"min({MAX_GAIN},round(down,var(--bestEdge) / 256,1) / {SCALE})")
    var(
        "roleAge",
        "if(style(--roleGain:0):0;else:calc(256 - mod(var(--bestEdge),256)))",
        shared=True,
    )
    pick = []
    kind_at = []
    for age in range(1, HISTORY + 1):
        token = f"c{CONTEXT - age}" if age <= CONTEXT else f"queue{HISTORY - age}"
        pick.append(f"style(--roleAge:{age}):var(--{token});")
        kind_at.append(f"style(--roleAge:{age}):var(--rt{age});")
    var("roleAnswer", f"if({''.join(pick)}else:0)", shared=True)
    var("roleKind", f"if({''.join(kind_at)}else:0)")
    precedence = f"not style(--{priority}:0):0;" if priority else ""
    var(
        "roleCredit",
        f"if({precedence}style(--activeOwner:0) or style(--lift0:0) or style(--roleKind:{PLACE}):var(--roleGain);"
        "style(--roleAnswer:var(--activeOwner)):max(0,var(--roleGain) - var(--lift0));else:0)",
        shared=True,
    )


def ceiling(size, var):
    # Bound the change relative to the unmodified network, before sampling costs.
    blocks = []
    for start in range(0, size, 128):
        parts = ",".join(f"var(--raw{i})" for i in range(start, min(start + 128, size)))
        var(f"rawBlock{start}", f"max({parts})")
        blocks.append(f"var(--rawBlock{start})")
    var("roleLimit", f"calc(max({','.join(blocks)}) + {MAX_LEAD})")


def adjust(i):
    return f" + if(style(--roleAnswer:{i}):min(var(--roleCredit),var(--roleLimit) - var(--raw{i}));else:0)"
