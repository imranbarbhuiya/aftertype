"""Compile the event encoder, rolling log and chronological replay to CSS."""

from network_css import weighted
from story import events
from story.depth import CONTEXT
from story.events import (
    ACTOR,
    CAPACITY,
    CURRENT,
    FIRST_ACTOR,
    GIVE,
    HIDDEN,
    INITIAL,
    IT,
    ITEM,
    MAX_GAIN,
    OBTAIN,
    PASS,
    PREVIOUS,
    RECEIVER,
    RETURN,
    SCALE,
    SHOW,
    SPAN,
    TAGS,
    TAKE,
    VERB,
    tags,
)
from story.memory import EARLIER


def select(cases, default=0):
    return "if(" + "".join(f"{cond}:{v};" for cond, v in cases) + f"else:{default})"


def score(weights, names, write, put, *, spec=events, key="event", stem="ev", scope=""):
    """Shared ReLU layer. A delimiter chooses writes, an unfinished phrase chooses reads."""
    inp = weights[key + "In"]
    prefix = scope + ("put" if write else "get")
    for j, scale in enumerate(inp["scale"]):
        bias = weights[key + "Bias"]["values"][j]
        end = inp["values"][spec.TAGS][j] if write else f"var(--{stem}End{j})"
        extra = inp["values"][-1][j]
        terms = f"var(--{stem}Sum{j}{names}) + {end} + {extra} * sign(var(--{stem}Actor{names}))"
        put(f"{prefix}H{j}", f"max(0,{bias} + {scale:.12g} * ({terms}))", "number")
    out = weights[key + "Out"]
    allowed = spec.WRITE if write else spec.READ
    for k in allowed:
        bias, scale = weights[key + "Base"]["values"][k], out["scale"][k]
        dot = weighted(
            [f"{prefix}H{j}" for j in range(spec.HIDDEN)],
            [row[k] for row in out["values"]],
        )
        margin = SCALE if not k and not write else 0
        put(
            f"{prefix}S{k}",
            f"calc(round(nearest,({bias} + {scale:.12g} * ({dot})) * {SCALE},1) + {margin})",
            "integer",
        )
    values = ",".join(f"var(--{prefix}S{k})" for k in allowed)
    put(f"{prefix}Best", f"max({values})", "integer")
    return select([(f"style(--{prefix}Best:var(--{prefix}S{k}))", k) for k in allowed])


def stream(weights, words, rules, typed, local):
    """Each delimiter may push one fact. Keep raw references until prediction."""
    rules.append("main:has(#events:checked){--usingEvents:1}")
    mapping = tags(words)
    encoder = weights["eventIn"]["values"]
    for tag in sorted(set(mapping)):
        group = " or ".join(
            f"style(--token:{i})" for i, t in enumerate(mapping) if t == tag
        )
        if not tag:
            boundary = group
            continue
        taps = "".join(f"--evTap{j}:{v};" for j, v in enumerate(encoder[tag]))
        end = "".join(f"--evEnd{j}:{v};" for j, v in enumerate(encoder[TAGS + tag]))
        rules.append(
            f"@container {group}{{.memo,.project,.step{{--evTag:{tag};--evVerb:{tag if tag >= VERB else 0};{taps}}}.step{{{end}}}}}"
        )
    # These IDs extend the older ownership reader's noun vocabulary.
    for i, tag in enumerate(mapping):
        if tag == ITEM:
            rules.append(
                f"@container style(--token:{i}){{.memo,.project,.step{{--evNoun:{i}}}}}"
            )
    for name in ["evNoun", "evTag", "evVerb", "evWrite"] + [
        f"ev{kind}{i}" for kind in ("Tap", "End") for i in range(HIDDEN)
    ]:
        typed[name] = "integer"
        local.add(name)
    copies = []
    for a, b, selector in (
        ("A", "B", ".memo.odd,.project,.step"),
        ("B", "A", ".memo.even"),
    ):
        fields = []

        def push(name, expr, *, fields=fields, a=a):
            typed[name + a] = "integer"
            fields.append(f"--{name}{a}:{expr};")
            if a == "A":
                copies.append(f"--{name}B:var(--{name}A);")

        def put(name, expr, kind, *, fields=fields):
            typed[name] = kind
            local.add(name)
            fields.append(f"--{name}:{expr};")

        decision = score(weights, b, True, put)
        ready = f"style(--evItem{b}:0) or style(--tooLong{b}:1)"
        fields.append(f"--evWrite:if({ready}:0;else:{decision});")
        rules.append(f"@container {boundary}{{{selector}{{{''.join(fields)}}}}}")
        fields.clear()
        push("evTick", f"calc(var(--evTick{b}) + 1)")
        push("evLength", f"if(style(--evTag:0):0;else:calc(var(--evLength{b}) + 1))")
        push("tooLong", f"sign(max(0,var(--evLength{a}) - {SPAN}))")
        for j in range(HIDDEN):
            push(
                f"evSum{j}",
                f"if(style(--evTag:0):0;else:calc(var(--evSum{j}{b}) + var(--evTap{j})))",
            )
        # The last name before the action and the last one after it fill
        # different slots. Keep 'it' as a reference, distinct from every ID.
        for name, condition, value in (
            (
                "Actor",
                f"style(--evAction{b}:0) and (not style(--personNow:0))",
                "personNow",
            ),
            (
                "Other",
                f"(not style(--evAction{b}:0)) and (not style(--personNow:0))",
                "personNow",
            ),
            ("Action", "not style(--evVerb:0)", "evVerb"),
            ("Item", "not style(--evNoun:0)", "evNoun"),
        ):
            cases = [("style(--evTag:0)", 0)]
            if name == "Item":
                cases.append((f"style(--evTag:{IT})", 1))
            cases.append((condition, f"var(--{value})"))
            push("ev" + name, select(cases, f"var(--ev{name}{b})"))
        for key, first in (
            ("Kind", "var(--evWrite)"),
            ("Start", f"calc(var(--evTick{b}) - var(--evLength{b}))"),
            *((k, f"var(--ev{k}{b})") for k in ("Actor", "Other", "Action", "Item")),
        ):
            for i in range(CAPACITY):
                value = f"var(--log{key}{i - 1}{b})" if i else first
                push(
                    f"log{key}{i}",
                    f"if(style(--evWrite:0):var(--log{key}{i}{b});else:{value})",
                )
        rules.append(selector + "{" + "".join(fields) + "}")
    rules.append(".load:not(.input0),.advance{" + "".join(copies) + "}")


def replay(var):
    """Follow references oldest first, dropping expired or superseded holders."""
    var("evCutoff", f"calc(var(--evTickA) - {CONTEXT} - {EARLIER} * var(--wide))")
    for i in reversed(range(CAPACITY)):
        prior = range(i + 1, CAPACITY)
        # The giver's most recent still-owned object beats the last noun.
        inventory = []
        for j in prior:
            valid = [f"style(--logActor{i}A:var(--evHeld{j}))"]
            valid.extend(
                f"(not style(--evKey{j}:var(--evKey{k})))" for k in range(i + 1, j)
            )
            inventory.append((" and ".join(valid), f"var(--evKey{j})"))
        focus = f"var(--evFocus{i + 1},0)"
        ref = select(inventory, focus) if inventory else focus
        from_actor = f"(style(--logKind{i}A:{PASS}) or style(--logKind{i}A:{SHOW}) or style(--logKind{i}A:{RETURN})) and (not style(--logActor{i}A:0))"
        var(f"evRef{i}", f"if({from_actor}:{ref};else:{focus})")
        var(f"evLive{i}", f"sign(max(0,var(--logStart{i}A) - var(--evCutoff)))")
        var(
            f"evCandidate{i}",
            f"if(style(--evLive{i}:0):0;style(--logItem{i}A:1):var(--evRef{i});else:var(--logItem{i}A))",
        )

        # Each entry stores the top of its object's return stack and a
        # pointer to the entry containing the rest. Zero is the empty stack.
        def lookup(condition, field, prior=prior):
            options = [(condition.format(j=j), f"var(--{field}{j})") for j in prior]
            return select(options) if options else "0"

        same = f"style(--evCandidate{i}:var(--evKey{{j}}))"
        pop = f"style(--evRest{i}:{{j}})"
        for dest, src in (("Prior", "Held"), ("Back", "Origin"), ("Rest", "Next")):
            var(f"ev{dest}{i}", lookup(same, "ev" + src))
        var(
            f"evBy{i}",
            f"if(style(--logActor{i}A:0):var(--evPrior{i});else:var(--logActor{i}A))",
        )
        take = f"if(style(--logActor{i}A:0) and (not style(--logOther{i}A:0)):var(--logOther{i}A);else:var(--evBy{i}))"
        returning = f"style(--logKind{i}A:{RETURN}) and (not style(--evBack{i}:0))"
        var(
            f"evHeld{i}",
            select(
                [
                    (f"style(--evCandidate{i}:0)", 0),
                    (f"style(--logKind{i}A:{TAKE})", take),
                    (
                        f"style(--logKind{i}A:{PASS}) and (not style(--logOther{i}A:0))",
                        f"var(--logOther{i}A)",
                    ),
                    (returning, f"var(--evBack{i})"),
                ],
                f"var(--evPrior{i})",
            ),
        )
        got = " or ".join(f"style(--logAction{i}A:{v})" for v in OBTAIN)
        reverse = f"style(--logKind{i}A:{TAKE}) and ({got}) and (not style(--logActor{i}A:0)) and (not style(--logOther{i}A:0))"
        var(
            f"evSender{i}",
            f"if({reverse}:var(--logOther{i}A);style(--logKind{i}A:{TAKE}):var(--evHeld{i});else:var(--evBy{i}))",
        )
        var(
            f"evTo{i}",
            f"if({reverse}:var(--logActor{i}A);{returning}:var(--evBack{i});else:var(--logOther{i}A))",
        )
        var(
            f"evKey{i}",
            f"if(style(--evHeld{i}:0) and style(--evSender{i}:0):0;else:var(--evCandidate{i}))",
        )
        var(f"evFocus{i}", f"if(style(--evKey{i}:0):{focus};else:var(--evKey{i}))")
        var(
            f"evSource{i}",
            f"if(style(--evSender{i}:var(--evHeld{i})):var(--evPrior{i});else:var(--evSender{i}))",
        )
        keep = f"style(--evHeld{i}:0) or style(--evHeld{i}:var(--evPrior{i})) or style(--evSource{i}:0)"
        parent = select([(same.format(j=j), j) for j in prior]) if prior else "0"
        for key, carry, value in (
            ("Origin", "Back", f"var(--evSource{i})"),
            ("Next", "Rest", parent),
        ):
            var(
                f"ev{key}{i}",
                select(
                    [
                        (returning, lookup(pop, "ev" + key)),
                        (keep, f"var(--ev{carry}{i})"),
                    ],
                    value,
                ),
            )


def retrieve(weights, var):
    def put(name, expr, kind):
        var(name, expr)

    read = score(weights, "A", False, put)
    var(
        "eventMode",
        f"if(style(--usingEvents:1) and style(--tooLongA:0) and (not style(--evItemA:0)):{read};else:0)",
        shared=True,
    )
    replay(var)
    var(
        "eventItem",
        "if(style(--eventMode:0):0;style(--evItemA:1):var(--evFocus0);else:var(--evItemA))",
        shared=True,
    )
    var("evWho", "if(style(--evOtherA:0):var(--evActorA);else:var(--evOtherA))")
    # Always keep four distinct consecutive holders for the visible trace.
    # The first holder and event matches can refer further back.
    changed, previous, actor, receiver = [], [], [], []

    def transfer(key):
        return " or ".join(f"style(--{key}:{v})" for v in (*OBTAIN, GIVE))

    for i in range(CAPACITY):
        match = f"style(--eventItem:var(--evKey{i})) and (not style(--evKey{i}:0))"
        fresh = f"{match} and (not style(--evHeld{i}:0)) and (not style(--evHeld{i}:var(--evPrior{i})))"
        changed.append((fresh, f"var(--evHeld{i})"))
        previous.append(
            (
                f"{fresh} and (not style(--evPrior{i}:0)) and (style(--evWho:0) or style(--evWho:var(--evHeld{i})))",
                f"var(--evPrior{i})",
            )
        )
        verb = f"style(--evActionA:var(--logAction{i}A)) or (({transfer('evActionA')}) and ({transfer(f'logAction{i}A')}))"
        action = f"{match} and ({verb})"
        actor.append(
            (
                f"{action} and (style(--evWho:0) or style(--evWho:var(--evTo{i})))",
                f"var(--evSender{i})",
            )
        )
        receiver.append(
            (
                f"{action} and (style(--evWho:0) or style(--evWho:var(--evSender{i})))",
                f"var(--evTo{i})",
            )
        )
        prior = f"var(--evCount{i - 1},0)" if i else "0"
        var(f"evCount{i}", f"calc({prior} + if({fresh}:1;else:0))")
    for j in range(4):
        matches = [
            (f"style(--evCount{i}:{j + 1}) and ({cond})", value)
            for i, (cond, value) in enumerate(changed)
        ]
        var(f"eventTrail{j}", select(matches), shared=True)
    cases = [
        (CURRENT, "var(--eventTrail0)"),
        (INITIAL, select(changed[::-1])),
        (PREVIOUS, select(previous)),
        (ACTOR, select(actor)),
        (FIRST_ACTOR, select(actor[::-1])),
        (RECEIVER, select(receiver)),
    ]
    var(
        "eventAnswer",
        select([(f"style(--eventMode:{k})", v) for k, v in cases]),
        shared=True,
    )


def adjust(i, answer="eventAnswer"):
    return f" + if(style(--{answer}:{i}):min({MAX_GAIN},var(--roleLimit) - var(--raw{i}));else:0)"
