"""Compile a two-block incremental causal transformer into ordinary CSS rules."""

import math

from network_css import maximum, readout, total, weighted
from story import (
    PAD,
    UNKNOWN,
    VOCAB,
    association,
    association_css,
    event_css,
    expert_css,
    memory_css,
    object_css,
    role_css,
    sampling,
    spatial_css,
)
from story.depth import (
    CONTEXT,
    DEPTH,
    EPS,
    HEADS,
    HIDDEN,
    INTRODUCTIONS,
    NAME_COST,
    NAMES,
    TRIPLE_COST,
    WIDTH,
    WINDOWS,
)


def layers():
    """Prime the two caches once in input order, then hand off to .step."""
    start = "".join(f'<div class="load input{i}"><div class="project">' for i in range(CONTEXT - 1))
    return start + f'<div class="load input{CONTEXT - 1}">', "</div>" * (2 * CONTEXT - 1)


def inputs(weights, words):
    """Fold the three token-only linear maps into the embedding lookup.

    The first attention scores, both value mixtures and all subsequent
    projections still depend on the actual prefix and run in the stylesheet.
    """

    def decode(name):
        w = weights[name]
        return [
            [x * scale for x, scale in zip(row, w["scale"], strict=True)] for row in w["values"]
        ]

    maps = {k: list(zip(*decode(k))) for k in ("q0", "k0", "v0")}
    for i, row in enumerate(decode("embed")):
        if i == PAD:
            continue
        norm = math.sqrt(math.fsum(x * x for x in row) / WIDTH + EPS)
        fields = [f"--emb{j}:{v:.10g};" for j, v in enumerate(row)]
        if "gate" in weights and i >= 3:
            stamp = "clock" if "topic" in weights else "length"
            fields.append(f"--seen{i}:var(--{stamp});")
        if words[i] in NAMES:
            fields.append("--hasName:1;")
        fields.append(f"--intro:{int(words[i] in INTRODUCTIONS)};")
        for name, cols in maps.items():
            prefix = name + ("_0_" if name != "q0" else "_")
            for j, col in enumerate(cols):
                val = math.sumprod(row, col) / norm
                fields.append(f"--{prefix}{j}:{val:.10g};")
        yield f"@container style(--token:{i}){{.project,.step{{{''.join(fields)}}}}}"


def cache(rules, typed):
    """Read one new token and shift the already contextualized keys and values."""
    typed.update(token="integer", length="integer")
    for t in range(CONTEXT):
        rules.append(f".input{t}{{--token:var(--c{t})}}")
    rules.append(".advance{--token:var(--winner)}")
    copy, shift = [], []
    for layer, span in enumerate(WINDOWS):
        for age in range(1, span):
            for kind in ("k", "v"):
                for j in range(HEADS * DEPTH):
                    old = f"{kind}{layer}_{age - 1}_{j}"
                    new = f"{kind}{layer}_{age}_{j}"
                    copy.append(f"--saved{new}:var(--{old},0);")
                    shift.append(f"--{new}:var(--saved{new});")
    rules.append(".load,.advance{--priorLength:var(--length);" + "".join(copy) + "}")
    rules.append(
        "@container not style(--token:0){.project,.step{--length:calc(var(--priorLength) + 1);"
        + "".join(shift)
        + "}}"
    )


def network(weights, words, rules, declare, typed, local):
    """Use the same code for prompt priming and the autoregressive loop."""
    cache(rules, typed)
    experts = "q2" in weights
    if experts:
        rules.extend(expert_css.functions())
        rules.append("main:has(#experts:checked){--routed:1}")
    rules.extend(inputs(weights, words))
    memory = "topic" in weights
    linked = "linkTap" in weights
    if linked:
        association_css.cache(weights, rules, typed)
        kinds = association.types({"weights": weights, "words": words})
        association_css.explain(kinds, rules, typed)
    objects = "writeFilter" in weights
    if objects:
        roles = object_css.stream(weights, words, rules, typed, local)
        object_css.trail(roles, rules, typed)
    replay = "eventIn" in weights
    if replay:
        event_css.stream(weights, words, rules, typed, local)
    spatial = "spaceIn" in weights
    priority = "spatialChoice" if spatial else "eventAnswer"
    if spatial:
        locations = spatial_css.stream(weights, words, rules, typed, local)
    aligned = "roleInput" in weights
    if aligned:
        answers = role_css.cache(words, rules, typed, local)
    if memory:
        memory_css.cache(weights, words, rules, typed, local)
    # Keep the opening probabilities unchanged. Later draws can discourage
    # a new name once the story has a character. Let explicit introductions through.
    rules.append("main:has(#names:checked){--fewer:1}")
    rules.append(
        ".step:not(.first){--nameCost:calc(var(--fewer,0) * var(--hasName,0) * (1 - var(--intro)) * "
        + str(NAME_COST)
        + ")}"
    )
    if not memory:
        for i in sampling.EMIT:
            rules.append(
                f"@container style(--remember:{i}){{.advance{{--prevTwo{i}:var(--old30);--prevOne{i}:var(--old31)}}}}"
            )

    rules.append(".step{" + "".join(f"--old{i}:var(--c{i});" for i in range(1, CONTEXT)) + "}")
    rules.append("@container not style(--token:0){.project,.step{")

    def var(name, expr, *, shared=False):
        rules.append(declare(name, expr))
        if shared:
            local.discard(name)

    def linear(name, src, n, dest, residual=None, relu=False, shared=False):
        w = weights[name]
        for j, col in enumerate(zip(*w["values"])):
            dot = weighted([f"{src}{i}" for i in range(n)], col)
            expr = f"({dot}) * {w['scale'][j]:.10g}"
            if residual:
                expr = f"var(--{residual}{j}) + {expr}"
            var(f"{dest}{j}", f"max(0,{expr})" if relu else f"calc({expr})", shared=shared)

    def normalize(src, dest):
        squares = " + ".join(f"var(--{src}{j}) * var(--{src}{j})" for j in range(WIDTH))
        var(dest + "Scale", f"calc(1 / sqrt(({squares}) / {WIDTH} + {EPS}))")
        for j in range(WIDTH):
            var(f"{dest}{j}", f"calc(var(--{src}{j}) * var(--{dest}Scale))")

    def attend(layer, bank, span):
        for head in range(HEADS):
            tag = f"{layer}_{head}_"
            prefix = (f"lo{head}_", f"a{head}", f"cross{head}_")[layer]
            score = f"score{tag}"
            for age in range(span):
                terms = " + ".join(
                    f"var(--q{layer}_{j}) * var(--k{bank}_{age}_{j})"
                    for j in range(head * DEPTH, (head + 1) * DEPTH)
                )
                bias = weights[f"pos{layer}"]["values"][head][age]
                mask = f"10000 * (1 - sign(max(0,var(--length) - {age})))"
                var(score + str(age), f"calc(({terms}) / sqrt({DEPTH}) + {bias} - {mask})")
            var(f"peak{tag}", maximum(score + str(i) for i in range(span)))
            for age in range(span):
                var(f"e{tag}{age}", f"exp(var(--{score}{age}) - var(--peak{tag}))")
            var("sum" + tag, f"calc({total(f'e{tag}{i}' for i in range(span))})")
            for age in range(span):
                var(
                    prefix + str(CONTEXT - 1 - age),
                    f"calc(var(--e{tag}{age}) / var(--sum{tag}))",
                    shared=True,
                )
            for j in range(head * DEPTH, (head + 1) * DEPTH):
                mix = " + ".join(
                    f"var(--{prefix}{CONTEXT - 1 - i}) * var(--v{bank}_{i}_{j})"
                    for i in range(span)
                )
                gate = f"var(--on{head},0) * " if layer == 1 else ""
                var(f"mix{layer}_{j}", f"calc({gate}({mix}))")

    for layer, span in enumerate(WINDOWS):
        # Older prompt tokens only need their second-block keys and values here.
        if layer:
            normalize("out0_", "context")
            for k in ("k", "v"):
                linear(k + "1", "context", WIDTH, k + "1_0_", shared=True)
            rules.append("}}\n.step{")
            linear("q1", "context", WIDTH, "q1_")
        attend(layer, layer, span)
        base = f"base{layer}_"
        linear(
            f"o{layer}", f"mix{layer}_", HEADS * DEPTH, base, residual="out0_" if layer else "emb"
        )
        normalize(base, f"normal{layer}_")
        linear(f"up{layer}", f"normal{layer}_", WIDTH, f"hidden{layer}_", relu=True)
        linear(f"down{layer}", f"hidden{layer}_", HIDDEN, f"out{layer}_", residual=base)

    if memory:
        memory_css.summarize(weights, var, linear)
    normalize("combined" if memory else "out1_", "final")
    if "gate" in weights:
        gate = weighted([f"final{j}" for j in range(WIDTH)], weights["gate"]["values"])
        # 1 + tanh(x) via the logistic function. Bound exp() away from overflow.
        var("boost", f"calc(2 / (1 + exp(clamp(-60,-2 * ({gate}),60))))")
    if linked:
        association_css.retrieve(weights, var, linear)
    if objects:
        object_css.read(weights, roles, var, linear)
    if aligned:
        role_css.retrieve(weights, var, priority=priority if replay else None)
        if replay:
            event_css.retrieve(weights, var)
        if spatial:
            spatial_css.retrieve(weights, var)
        role_css.ceiling(VOCAB, var)
    output = "final"
    if experts:
        rules.append("} @container style(--routed:1){.step{")
        linear("q2", "final", WIDTH, "q2_")
        attend(2, 1, WINDOWS[1])
        linear("o2", "mix2_", HEADS * DEPTH, "residual", residual="final")
        normalize("residual", "feature")
        expert_css.select(weights, var)
        rules.append("}} .step{")
        for j in range(WIDTH):
            var(
                f"result{j}",
                f"if(style(--routed:1):var(--refined{j});else:var(--final{j}))",
            )
        output = "result"
    for i, col in enumerate(zip(*weights["read"]["values"])):
        expr = weighted([f"{output}{j}" for j in range(WIDTH)], col)
        scale = weights["read"]["scale"][i]
        bias = weights["bias"]["values"][i]
        change = sampling.adjust(i, CONTEXT - 1)
        correction = object_css.adjust(i, roles[i]) if objects else ""
        if replay and roles[i] == object_css.PERSON:
            correction = f" + if(style(--{priority}:0):calc(0{correction});else:0)"
        if not aligned:
            change += correction
        if i in sampling.EMIT:
            diff = (
                f"abs(var(--prevOne{i},-1) - var(--c31)) + abs(var(--prevTwo{i},-1) - var(--c30))"
            )
            active = "sign(var(--penalty,0))"
            if memory:
                active, diff = "var(--checkPair,0)", memory_css.pair_difference(i)
            change += f" - {active} * {TRIPLE_COST} * (1 - sign({diff}))"
        if words[i] in NAMES:
            change += f" - var(--nameCost,0) * (1 - sign(var(--seen{i},0)))"
        if aligned:
            costs, change = change, correction
        if "gate" in weights and i >= 3:
            age = f"var(--length) - var(--seen{i},-100)"
            recall = weights["recall"]["values"][i - 3]
            recent = weights["recent"]["values"][i - 3]
            if memory:
                age = f"var(--clock) - var(--seen{i},-128)"
                change += memory_css.recall(weights, i, age)
                if linked and kinds[i] >= 0:
                    change += association_css.recall(i, kinds[i], age)
            else:
                change += f" + var(--boost) * {recall} * clamp(0,{CONTEXT} - ({age}),1)"
            change += f" + {recent} * clamp(0,4 - ({age}),1)"
        score = f"calc({bias} + ({expr}) * {scale:.10g}{change})"
        if aligned:
            var(f"raw{i}", score)
            lift = role_css.adjust(i) if i in answers else ""
            if replay and (roles[i] == object_css.PERSON or (spatial and i in locations)):
                lift += event_css.adjust(i, priority)
            score = f"calc(var(--raw{i}){lift}{costs})"
        var(f"z{i}", score)
    valid = [i for i in range(VOCAB) if i not in (PAD, UNKNOWN)]
    readout(rules, declare, VOCAB, valid, 3, sampling)
