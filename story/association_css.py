"""Compile associative retrieval into the existing CSS token loop."""

from network_css import weighted
from story.association import (
    BRIDGE,
    DECAY,
    HIGH,
    KINDS,
    LOW,
    MIN_AGE,
    QUERY,
    RADIUS,
    UNITS,
    cues,
)
from story.depth import CONTEXT, WIDTH
from story.memory import HISTORY


def cache(weights, rules, typed):
    """Stream recent lexical vectors alongside the attention cache."""
    rules.append("main:has(#associations:checked){--linked:1}")
    for i, (row, strength) in enumerate(
        zip(weights["linkLex"]["values"], cues({"weights": weights}), strict=True)
    ):
        if i:
            strength *= weights["linkKey"]["values"][i]
            vector = "".join(f"--lex0_{j}:{x};" for j, x in enumerate(row))
            rules.append(
                f"@container style(--token:{i}){{.project,.step{{--cue0:{strength};{vector}}}}}"
            )
    copy, shift = [], []
    for t in range(QUERY):
        for k in ("cue", "lex"):
            for j in range(1 if k == "cue" else UNITS):
                suffix = "" if k == "cue" else f"_{j}"
                name = f"{k}{t}{suffix}"
                typed[name] = "number" if k == "cue" else "integer"
                if t:
                    copy.append(f"--saved{name}:var(--{k}{t - 1}{suffix});")
                    shift.append(f"--{name}:var(--saved{name});")
    rules.append(".load,.advance{" + "".join(copy) + "}")
    rules.append(".project,.step{" + "".join(shift) + "}")
    # One indirect read per previously seen content word. A typed function
    # argument evaluates the clock difference before the style() comparison.
    for kind in range(KINDS):
        cases = "".join(
            f"style(--age:{age}):var(--link{kind}_{age});" for age in range(MIN_AGE, HISTORY + 1)
        )
        rules.append(f"@function --recall{kind}(--age <integer>){{result:if({cases}else:0)}}")


def retrieve(weights, var, linear):
    """Share query matches across all candidates before the vocabulary readout."""
    taps = weights["linkTap"]["values"]
    for t in range(QUERY):
        # Stop at the current sentence unless it has only 1–4 words.
        cost = 1 if 0 < t <= BRIDGE else 2
        period = f"(1 - sign(abs(var(--c{CONTEXT - 1 - t}) - 1)))"
        before = f"var(--cuts{t - 1}) + " if t else ""
        var(f"cuts{t}", f"calc({before}{cost} * {period})")
        var(f"valid{t}", f"clamp(0,2 - var(--cuts{t}),1)")
        var(f"key{t}", f"calc(var(--valid{t}) * var(--cue{t}) * {taps[t]})")

    linear("linkHidden", "final", WIDTH, "intent")
    for j, scale in enumerate(weights["linkLex"]["scale"]):
        incoming = " + ".join(
            f"var(--valid{t}) * var(--lex{t}_{j}) * {DECAY**t:.10g}" for t in range(QUERY)
        )
        bias = weights["linkBias"]["values"][j]
        var(f"route{j}", f"max(0,var(--intent{j}) + {bias} + ({incoming}) * {scale:.10g})")
    for j, col in enumerate(zip(*weights["linkOut"]["values"])):
        dot = weighted([f"route{i}" for i in range(UNITS)], col)
        var(f"gain{j}", f"calc({weights['linkBase']['values'][j]} + {dot})")

    for age in range(QUERY + 1, HISTORY + 1):
        source = (
            f"var(--c{CONTEXT - age})"
            if age <= CONTEXT
            else f"calc(var(--wide) * var(--queue{HISTORY - age}))"
        )
        var(f"past{age}", source)
        var(f"open{age}", f"sign(max(0,var(--past{age}) - 1))")
        matches = " + ".join(
            f"var(--key{t}) * (1 - sign(abs(var(--past{age}) - var(--c{CONTEXT - 1 - t}))))"
            for t in range(QUERY)
        )
        var(f"hit{age}", f"calc({matches})")

    # Fold inward so a period (or padding) cuts off every more distant term.
    bands = weights["linkBand"]["values"]
    for age in range(MIN_AGE, HISTORY + 1):
        for side, direction in enumerate((1, -1)):
            terms = "0"
            for offset in range(RADIUS, 0, -1):
                k = age + direction * offset
                if k <= HISTORY:
                    w = bands[side * RADIUS + offset - 1]
                    terms = f"var(--open{k}) * ({w} * var(--hit{k}) + {terms})"
            var(f"side{side}_{age}", f"calc({terms})")
        for kind in range(KINDS):
            adjustment = " + ".join(
                f"var(--gain{2 * kind + j}) * var(--side{j}_{age})" for j in range(2)
            )
            # A timestamp survives eviction. At 32 tokens a now-expired
            # candidate can still have a visible neighbor on its right.
            change = f"clamp({LOW},{adjustment},{HIGH})"
            if age > CONTEXT:
                change = f"calc(var(--wide) * {change})"
            var(f"link{kind}_{age}", change)


def recall(i, kind, age):
    return f" + if(style(--linked:1) and style(--seen{i}):--recall{kind}(calc({age} + 1));else:0)"


def explain(kinds, rules, typed):
    """Show the source position only when the top logit was actually raised."""
    typed.update(answerID="integer", recalled="integer")
    rules.append(".first{--answerID:var(--top1);")
    terms = []
    for kind in range(KINDS):
        cases = "".join(
            f"style(--answerID:{i}):calc(var(--clock) - var(--seen{i},-128) + 1);"
            for i, k in enumerate(kinds)
            if k == kind
        )
        typed[f"from{kind}"] = "integer"
        rules.append(f"--from{kind}:if({cases}else:0);")
        age = f"var(--from{kind})"
        terms.append(f"{age} * sign(max(0,--recall{kind}({age})))")
    rules.append("--recalled:calc(var(--linked,0) * (" + " + ".join(terms) + "))}")
    for age in range(MIN_AGE, HISTORY + 1):
        rules.append(
            f"@container style(--recalled:{age}){{.line>.seed:nth-child({HISTORY + 1 - age})::before"
            "{text-decoration:underline 2px #268276;text-underline-offset:.12em}}"
        )
    rules.append(
        "@container not style(--recalled:0){.choices::after{counter-reset:answer var(--top1) ago var(--recalled);"
        'content:"Matched “" counter(answer,word) "” " counter(ago) " tokens back";'
        "grid-column:1 / -1;color:#17695e;font-size:14px;line-height:1.35;margin:3px 2px 0}}"
    )
