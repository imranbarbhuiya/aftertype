"""Stream a learned bag of words and expiry times through CSS inheritance."""

from story import VOCAB, sampling
from story.depth import CONTEXT, EPS, NAMES
from story.memory import CHANNELS, EARLIER, HISTORY


def prompt_pair(i):
    if i < 2:
        return "-1"
    return f"calc(var(--slot{i - 2}) * {VOCAB} + var(--slot{i - 1}))"


def layers():
    # One element per older token. Each supplies the lookup ID for its child.
    # Alternate accumulator names to avoid referring to a property within itself.
    start = "".join(
        f'<div class="memo {"even" if t % 2 else "odd"}" style="--stamp:{t + 1};'
        f'--incoming:var(--slot{t + 1});--inputPair:{prompt_pair(t)}">'
        for t in range(EARLIER)
    )
    return start, "</div>" * EARLIER


def cache(weights, words, rules, typed, local):
    """Keep 96 earlier IDs for eviction, plus the transformer's 32 current IDs."""
    typed.update({f"slot{i}": "integer" for i in range(HISTORY)})
    typed.update({f"pass{i}": "integer" for i in range(HISTORY // 2 + 1)})
    typed.update(drop="integer", clock="integer")
    for j in range(CHANNELS):
        for prefix in ("bag", "half", "add", "remove"):
            typed[f"{prefix}{j}"] = "integer"
        local.update((f"add{j}", f"remove{j}"))

    queue = "".join(f"--queue{i}:var(--slot{i});" for i in range(EARLIER))
    rules.extend(
        [
            f".decode{{{queue}}}",
            # Reparse an integer before style equality. A computed calc() can
            # serialize as 678 but fail style(--token:678) in Chrome 159.
            ".engine{--wide:1;--token:var(--slot0)}",
            ".memo{--token:var(--incoming)}",
            "main:has(#short:checked) :is(.engine,.memo){--token:0}",
            "main:has(#short:checked){--short:1}",
            "main:has(#short:checked) .engine{--wide:0}",
            # A nonempty older prefix implies a completely filled attention window.
            # Keep its position offset separate from the causal attention mask.
            f".engine{{--offset:calc({EARLIER} * var(--wide) * sign(var(--slot{EARLIER - 1})))}}",
            ".project,.step{--clock:calc(var(--offset) + var(--length))}",
        ]
    )
    for i in range(CONTEXT):
        rules.append(f".input{i}{{--inputPair:{prompt_pair(i + EARLIER)}}}")
    # Pair codes stay unregistered to retain all seven digits. A step can
    # inherit two distinct generated occurrences, even for consecutive IDs.
    rules.append("main:has(#short:checked) :is(.input0,.input1){--inputPair:-1}")
    rules.append(f".step{{--pair:calc(var(--c30) * {VOCAB} + var(--c31))}}")
    rules.append(
        ".step:not(.first){--checkPair:sign(var(--penalty,0))}.advance{--savePair:var(--pair)}"
    )
    for i in sampling.EMIT:
        rules.append(
            f"@container style(--token:{i}){{.memo,.project,.step.first{{--prompt{i}:var(--inputPair)}}"
            f".step:not(.first){{--priorPair{i}:var(--replaced);--generated{i}:var(--savePair)}}}}"
            f"@container style(--remember:{i}){{.advance{{--replaced:var(--generated{i},-1)}}}}"
        )

    for i, row in enumerate(weights["topic"]["values"]):
        if not i:
            continue
        add = "".join(f"--add{j}:{x};" for j, x in enumerate(row))
        remove = "".join(f"--remove{j}:{x};" for j, x in enumerate(row))
        memo = f"--seen{i}:var(--stamp);" if i >= 3 else ""
        if words[i] in NAMES:
            memo += "--hasName:1;"
        rules.append(
            f"@container style(--token:{i}){{.memo,.project,.step{{{add}}}.memo{{{memo}}}}}"
            f"@container style(--drop:{i}){{.advance{{{remove}}}}}"
        )

    def update(dest, src, adjustment, op="+"):
        return "".join(
            f"--{dest}{j}:calc(var(--{src}{j}) {op} var(--{adjustment}{j}));"
            for j in range(CHANNELS)
        )

    rules.extend(
        [
            ".memo.odd{" + update("half", "bag", "add") + "}",
            ".memo.even{" + update("bag", "half", "add") + "}",
            ".load,.advance{" + update("half", "bag", "remove", "-") + "}",
            ".project,.step{" + update("bag", "half", "add") + "}",
        ]
    )
    old = "".join(f"--priorQ{i}:var(--queue{i});" for i in range(1, EARLIER))
    shift = "".join(f"--queue{i}:var(--priorQ{i + 1});" for i in range(EARLIER - 1))
    rules.append(f".step{{--drop:var(--queue0);--old0:var(--c0);{old}}}")
    rules.append("main:has(#short:checked) .step{--drop:var(--c0)}")
    rules.append(f".advance{{{shift}--queue{EARLIER - 1}:var(--old0)}}")


def summarize(weights, var, linear):
    """Scale the exact int8 sums once per prediction, then project the normalized bag."""
    for j, scale in enumerate(weights["topic"]["scale"]):
        var(f"topic{j}", f"calc(var(--bag{j}) * {scale:.10g})")
    squares = " + ".join(f"var(--topic{j}) * var(--topic{j})" for j in range(CHANNELS))
    var("topicScale", f"calc(1 / sqrt(({squares}) / {CHANNELS} + {EPS}))")
    for j in range(CHANNELS):
        var(f"summary{j}", f"calc(var(--topic{j}) * var(--topicScale))")
    linear("project", "summary", CHANNELS, "combined", residual="out1_")


def recall(weights, i, age):
    close = weights["recall"]["values"][i - 3]
    far = weights["distant"]["values"][i - 3]
    return (
        f" + var(--boost) * ({close} * clamp(0,{CONTEXT} - ({age}),1)"
        f" + var(--wide) * {far} * clamp(0,min(({age}) - {CONTEXT - 1},{HISTORY} - ({age})),1))"
    )


def pair_difference(i):
    """A zero difference detects a triple in the opening or either saved draw."""
    tests = (
        f"abs(var(--{key}{i},-1) - var(--pair))" for key in ("prompt", "priorPair", "generated")
    )
    return "min(" + ",".join(tests) + ")"
