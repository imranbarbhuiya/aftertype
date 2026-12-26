"""Compile a learned write filter, per-object registers and two-way readout to CSS."""

from network_css import weighted
from story.depth import CONTEXT, WIDTH
from story.memory import EARLIER
from story.objects import FRAME, HIDDEN, ITEM, PERSON, TAGS, tags


def indirect(keys, key, field):
    cases = "".join(f"style(--{key}:{i}):var(--{field}{i},0);" for i in keys)
    return f"if({cases}else:0)"


def stream(weights, words, rules, typed, local):
    roles = tags(words)
    keys = [i for i, k in enumerate(roles) if k == ITEM]
    rules.append("main:has(#updates:checked){--updating:1}")
    rules.append(f".engine{{--span:calc({CONTEXT - FRAME} + {EARLIER} * var(--wide))}}")
    typed.update(itemNow="integer", personNow="integer", span="integer")
    local.update(("itemNow", "personNow"))
    for i, role in enumerate(roles):
        if role in (PERSON, ITEM):
            dest = "person" if role == PERSON else "item"
            rules.append(
                f"@container style(--token:{i}){{.memo,.project,.step{{--{dest}Now:{i}}}}}"
            )

    # An incoming class contributes to this output and nine future ones.
    # Sum the int8 taps before applying the common per-output scale.
    def taps(role):
        for prefix in ("write", "ask"):
            kernel = weights[prefix + "Filter"]["values"]
            for k in range(FRAME):
                for j, value in enumerate(kernel[(FRAME - 1 - k) * TAGS + role]):
                    yield f"--tap{prefix}{k}_{j}:{value};"

    for role in range(1, TAGS):
        if role not in roles:
            continue
        match = " or ".join(f"style(--token:{i})" for i, k in enumerate(roles) if k == role)
        rules.append(f"@container {match}{{.memo,.project,.step{{{''.join(taps(role))}}}}}")

    # The 96 older tokens alternate A/B in one element each. Recent tokens
    # already have a second cache element, so copy A to B between those.
    shift = []
    for a, b, selector, destination in (
        ("A", "B", ".memo.odd,.project,.step", ".memo.even,.load:not(.input0),.advance"),
        ("B", "A", ".memo.even", ".memo.odd,.input0"),
    ):
        fields = []

        def assign(name, value, copy=False, *, a=a, fields=fields):
            typed[name + a] = "integer"
            fields.append(f"--{name}{a}:{value};")
            if copy and a == "A":
                shift.append(f"--{name}B:var(--{name}A);")

        for name in ("item", "person"):
            assign(
                name + "Age", f"if(style(--{name}Now:0):calc(var(--{name}Age{b}) + 1);else:0)", True
            )
            assign(name, f"if(style(--{name}Now:0):var(--{name}{b});else:var(--{name}Now))", True)
        for prefix in ("write", "ask"):
            for k in range(FRAME):
                for j in range(HIDDEN):
                    value = f"var(--tap{prefix}{k}_{j},0)"
                    if k < FRAME - 1:
                        value = f"calc({value} + var(--sum{prefix}{k + 1}_{j}{b}))"
                    assign(f"sum{prefix}{k}_{j}", value, k > 0)
        values = []
        for j, scale in enumerate(weights["writeFilter"]["scale"]):
            bias = weights["writeBias"]["values"][j]
            gain = weights["writeOut"]["values"][j]
            values.append(f"max(0,{bias} + {scale:.12g} * var(--sumwrite0_{j}{a})) * {gain}")
        score = f"{weights['writeBase']['values'][0]} + " + " + ".join(values)
        pair = f"min(sign(var(--person{a})),sign(var(--item{a})),{FRAME} - max(var(--personAge{a}),var(--itemAge{a})))"
        # A register changes only on a new entity at the end of a positive frame.
        assign(
            "writeID",
            f"calc(var(--item{a}) * sign(max(0,min({pair},var(--itemNow) + var(--personNow),{score}))))",
        )
        assign("publish", f"var(--writeID{a})")
        for dest, source in (
            ("prior", "holder"),
            ("priorTime", "changed"),
            ("earlier", "beforeOwner"),
            ("earlierTime", "beforeTime"),
        ):
            assign(dest, indirect(keys, "publish" + a, source))
        rules.append(selector + "{" + "".join(fields) + "}")
        # A write arrives at the next token, so the current frame can read the
        # previous value before replacing it. Each key has its own timestamp.
        for i in keys:
            patch = (
                f"--holder{i}:var(--person{a});--changed{i}:var(--instant{a});"
                f"--beforeOwner{i}:var(--prior{a});--beforeTime{i}:var(--priorTime{a});"
                f"--firstOwner{i}:var(--earlier{a});--firstTime{i}:var(--earlierTime{a});"
            )
            rules.append(f"@container style(--publish{a}:{i}){{{destination}{{{patch}}}}}")
    rules.append(
        ".memo.odd{--instantA:var(--stamp)}.memo.even{--instantB:var(--stamp)}"
        ".project,.step{--instantA:var(--clock)}"
    )
    rules.append(".load:not(.input0),.advance{" + "".join(shift) + "}")
    return roles


def read(weights, roles, var, linear):
    keys = [i for i, k in enumerate(roles) if k == ITEM]
    linear("askProject", "final", WIDTH, "question")
    for j, scale in enumerate(weights["askFilter"]["scale"]):
        bias = weights["askBias"]["values"][j]
        var(
            f"respond{j}",
            f"max(0,{bias} + var(--question{j}) + var(--sumask0_{j}A) * {scale:.12g})",
        )
    for j, col in enumerate(zip(*weights["askOut"]["values"])):
        dot = weighted([f"respond{i}" for i in range(HIDDEN)], col)
        bias = weights["askBase"]["values"][j]
        age = "item" if j == 0 else "person"
        var(
            f"lift{j}",
            f"calc(var(--updating,0) * clamp(0,{FRAME} - var(--{age}AgeA),1) * clamp(0,{bias} + {dot},24))",
        )
    var("stored", indirect(keys, "itemA", "holder"))
    var("written", indirect(keys, "itemA", "changed"))
    var(
        "activeOwner",
        "calc(var(--stored) * clamp(0,var(--written) + var(--span) + 1 - var(--clock),1))",
    )


def adjust(i, role):
    if role == PERSON:
        return f" + var(--lift0) * (1 - sign(abs(var(--activeOwner) - {i})))"
    if role == ITEM:
        return (
            f" + var(--lift1) * (1 - sign(abs(var(--holder{i},-1) - var(--personA))))"
            f" * clamp(0,var(--changed{i},-128) + var(--span) + 1 - var(--clock),1)"
        )
    return ""


def trail(roles, rules, typed):
    """Expose up to three unexpired writes for one object in the opening."""
    keys = [i for i, k in enumerate(roles) if k == ITEM]
    rules.append(".first{")
    # Show the named item, or the predicted object on an inverse read.
    typed.update(
        shownItem="integer", latestHolder="integer", middleHolder="integer", oldestHolder="integer"
    )
    typed["askingItem"] = "integer"
    rules.append(
        f"--askingItem:clamp(0,{FRAME} - var(--itemAgeA),1);"
        "--shownItem:if(style(--askingItem:1):var(--itemA);else:var(--answerID));"
    )
    for dest, pointer, when in (
        ("latestHolder", "holder", "changed"),
        ("middleHolder", "beforeOwner", "beforeTime"),
        ("oldestHolder", "firstOwner", "firstTime"),
    ):
        person = indirect(keys, "shownItem", pointer)
        stamp = indirect(keys, "shownItem", when)
        rules.append(
            f"--{dest}:calc(({person}) * clamp(0,({stamp}) + var(--span) + 1 - var(--clock),1));"
        )
    rules.append("}")
