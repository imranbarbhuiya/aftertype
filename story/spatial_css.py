"""Compile the location reader and graph into bounded CSS lookups."""

from story import spatial as s
from story.event_css import score, select


def classifier(weights, bank, write, put):
    return score(weights, bank, write, put, spec=s, key="space", stem="sp", scope="sp")


def stream(weights, words, rules, typed, local):
    """Accumulate one clause per bank and record only positive writes.

    Reuse the Events clock and cuts. Keep references unresolved until the
    window is known, so a cropped earlier fact cannot leak through a pronoun.
    """
    rules.append("main:has(#spatial:checked){--usingSpace:1}")
    mapping = s.tags(words)
    encoder = weights["spaceIn"]["values"]
    locations = set()
    for tag in sorted(set(mapping)):
        group = " or ".join(
            f"style(--token:{i})" for i, t in enumerate(mapping) if t == tag
        )
        if not tag:
            boundary = group
            continue
        taps = "".join(f"--spTap{j}:{v};" for j, v in enumerate(encoder[tag]))
        end = "".join(f"--spEnd{j}:{v};" for j, v in enumerate(encoder[s.TAGS + tag]))
        rules.append(
            f"@container {group}{{.memo,.project,.step{{--spTag:{tag};--spVerbNow:{int(tag >= s.VERB)};{taps}}}.step{{{end}}}}}"
        )
    for i, tag in enumerate(mapping):
        if tag in (s.THING, s.SITE, s.CONTAINER):
            locations.add(i)
            rules.append(
                f"@container style(--token:{i}){{.memo,.project,.step{{--spNoun:{i}}}}}"
            )
    for name in ["spTag", "spVerbNow", "spNoun", "spWrite"] + [
        f"sp{k}{j}" for k in ("Tap", "End") for j in range(s.HIDDEN)
    ]:
        typed[name] = "integer"
        local.add(name)
    copies = []
    for a, b, selector in (
        ("A", "B", ".memo.odd,.project,.step"),
        ("B", "A", ".memo.even"),
    ):
        fields = []

        def put(name, expr, kind, *, fields=fields):
            typed[name] = kind
            local.add(name)
            fields.append(f"--{name}:{expr};")

        decision = classifier(weights, b, True, put)
        fields.append(
            f"--spWrite:if(style(--spTarget{b}:0) or style(--tooLong{b}:1):0;else:{decision});"
        )
        rules.append(f"@container {boundary}{{{selector}{{{''.join(fields)}}}}}")
        fields.clear()

        def push(name, expr, *, bank=a, fields=fields):
            typed[name + bank] = "integer"
            fields.append(f"--{name}{bank}:{expr};")
            if bank == "A":
                copies.append(f"--{name}B:var(--{name}A);")

        def update(name, cond, value, *, bank=b, push=push):
            push(
                "sp" + name,
                f"if(style(--spTag:0):0;{cond}:{value};else:var(--sp{name}{bank}))",
            )

        for j in range(s.HIDDEN):
            push(
                f"spSum{j}",
                f"if(style(--spTag:0):0;else:calc(var(--spSum{j}{b}) + var(--spTap{j})))",
            )
        update("Verb", "not style(--spVerbNow:0)", 1)
        update(
            "Seen",
            " or ".join(f"style(--spTag:{k})" for k in range(s.PERSON, s.IT + 1)),
            1,
        )
        who = f"calc({s.PERSON_OFFSET} + var(--personNow))"
        update("Actor", f"style(--spVerb{b}:0) and (not style(--personNow:0))", who)
        update(
            "Other", f"(not style(--spVerb{b}:0)) and (not style(--personNow:0))", who
        )
        thing = " or ".join(f"style(--spTag:{k})" for k in (s.THING, s.CONTAINER, s.IT))
        noun = f"if(style(--spTag:{s.IT}):1;else:var(--spNoun))"
        update("Item", f"style(--spItem{b}:0) and ({thing})", noun)
        update("Target", f"style(--spTag:{s.IT}) or (not style(--spNoun:0))", noun)
        update("Site", f"style(--spTag:{s.SITE})", "var(--spNoun)")
        for name, first in (
            ("Op", "var(--spWrite)"),
            ("Start", f"calc(var(--evTick{b}) - var(--evLength{b}))"),
            *(
                (k, f"var(--sp{k}{b})")
                for k in ("Actor", "Other", "Item", "Target", "Site")
            ),
        ):
            for i in range(s.CAPACITY):
                slot = f"loc{name}{i}"
                new = f"var(--loc{name}{i - 1}{b})" if i else first
                push(slot, f"if(style(--spWrite:0):var(--{slot}{b});else:{new})")
        rules.append(selector + "{" + "".join(fields) + "}")
    rules.append(".load:not(.input0),.advance{" + "".join(copies) + "}")
    return locations


def replay(var):
    """Each live entry can link a person to a site and an object to a parent."""
    for i in reversed(range(s.CAPACITY)):
        prior = range(i + 1, s.CAPACITY)

        def op(kind, *, i=i):
            return f"style(--locKind{i}:{kind})"

        def previous(field, *, i=i):
            return f"var(--loc{field}{i + 1},0)"

        var(f"locLive{i}", f"sign(max(0,var(--locStart{i}A) - var(--evCutoff)))")
        var(f"locKind{i}", f"calc(var(--locLive{i}) * var(--locOp{i}A))")
        var(
            f"locBy{i}",
            f"if({op(0)} or style(--locActor{i}A:0):{previous('Person')};else:var(--locActor{i}A))",
        )
        var(f"locMover{i}", f"if({op(s.MOVE)} or {op(s.CARRY)}:var(--locBy{i});else:0)")
        var(
            f"locAt{i}",
            f"if(not style(--locSite{i}A:0):var(--locSite{i}A);"
            f"style(--locTarget{i}A:1):0;else:var(--locTarget{i}A))",
        )
        var(
            f"locKey{i}",
            f"if({op(0)} or {op(s.MOVE)}:0;style(--locItem{i}A:1):{previous('Focus')};else:var(--locItem{i}A))",
        )
        var(
            f"locFocus{i}",
            f"if(style(--locKey{i}:0):{previous('Focus')};else:var(--locKey{i}))",
        )
        var(f"locSender{i}", f"if({op(s.GIVE)}:var(--locBy{i});else:0)")
        # Dropping an item freezes the carrier's location at that time.
        drop = (
            select(
                [
                    (f"style(--locBy{i}:var(--locMover{j}))", f"var(--locAt{j})")
                    for j in prior
                ]
            )
            if prior
            else "0"
        )
        back = (
            select(
                [
                    (f"style(--locKey{i}:var(--locKey{j}))", f"var(--locSender{j})")
                    for j in prior
                ]
            )
            if prior
            else "0"
        )
        same = f"style(--locTarget{i}A:var(--locKey{i})) or style(--locTarget{i}A:1)"
        var(
            f"locParent{i}",
            select(
                [
                    (f"style(--locKey{i}:0)", 0),
                    (op(s.PUT), f"if({same}:0;else:var(--locTarget{i}A))"),
                    (op(s.GIVE), f"var(--locOther{i}A)"),
                    (op(s.BACK), back),
                    (op(s.DROP), f"if(style(--locBy{i}:0):0;else:{drop})"),
                ],
                f"var(--locBy{i})",
            ),
        )
        var(
            f"locPerson{i}",
            f"if(({op(s.GIVE)} or {op(s.BACK)}) and (not style(--locParent{i}:0)):var(--locParent{i});else:var(--locBy{i}))",
        )


def retrieve(weights, var):
    """Newest edge wins. A missing edge ends a path, a cleared edge invalidates it."""
    decision = classifier(weights, "A", False, lambda k, e, _: var(k, e))
    var(
        "spatialMode",
        f"if(style(--usingSpace:1) and style(--tooLongA:0) and style(--spSeenA:1):{decision};else:0)",
        shared=True,
    )
    replay(var)
    var(
        "locNode0",
        select(
            [
                ("style(--spatialMode:0)", 0),
                ("style(--spItemA:1)", "var(--locFocus0)"),
                *(
                    (f"not style(--sp{k}A:0)", f"var(--sp{k}A)")
                    for k in ("Item", "Actor", "Other", "Site")
                ),
            ]
        ),
    )
    leaves = []
    # One extra lookup distinguishes a terminal from a cycle or a longer route.
    for hop in range(s.HOPS + 1):
        node = f"locNode{hop}"
        cases = [(f"style(--{node}:0) or style(--{node}:-1)", 0)]
        if hop:
            cases.append((f"style(--spatialMode:{s.INSIDE})", -1))
        for i in range(s.CAPACITY):
            cases.extend(
                [
                    (f"style(--{node}:var(--locKey{i}))", f"var(--locParent{i})"),
                    (f"style(--{node}:var(--locMover{i}))", f"var(--locAt{i})"),
                ]
            )
        var(f"locNode{hop + 1}", select(cases, -1))
        if hop:
            leaves.append((f"style(--locNode{hop + 1}:-1)", f"var(--{node})"))
    var("locLeaf", select(leaves))
    var(
        "spatialAnswer",
        f"calc(var(--locLeaf) * clamp(0,{s.PERSON_OFFSET} - var(--locLeaf),1))",
        shared=True,
    )
    var(
        "spatialChoice",
        "if(style(--spatialAnswer:0):var(--eventAnswer);else:var(--spatialAnswer))",
    )
    for j in range(s.HOPS + 1):
        var(
            f"spatialPath{j}",
            f"if(style(--spatialAnswer:0):0;else:mod(max(0,var(--locNode{j})),{s.PERSON_OFFSET}))",
            shared=True,
        )
