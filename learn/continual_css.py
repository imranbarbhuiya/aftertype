"""A reusable full-batch character GPT trainer with a CSS weight register."""

from learn import char_css as char
from learn import char_model as model
from learn.compiler import Sheet, adam, select
from learn.continual_model import (
    BETA1,
    COMPACT_STEPS,
    FIRST_RATE,
    LINE,
    RATE,
    SEED,
    STEPS,
)
from learn.registers import timelines

assert char.N == 3 * LINE


def fields():
    # Marker, signed range, initial value, value after the final Adam step.
    for i, w in enumerate(model.initial(SEED)):
        yield f"base{i}", 8, f"{w:.12g}", f"var(--w{i})"
    for i in range(char.N):
        value = f"var(--corpus{i})" if i < LINE else f"var(--last{i - LINE})"
        yield f"record{i}", 32, 0, value
    yield "serial", 65536, 0, "calc(var(--lessons) + 1)"
    yield "ack", 4, 0, "var(--request)"


def register(sheet):
    """The requested radio and acknowledgment differ exactly while training."""
    ranges, initial, hold, write, delays = [], [], [], [], []
    for name, extent, zero, source in fields():
        ranges.append((name, extent))
        cell = "saved" + name
        sheet.typed[cell] = sheet.typed[name] = "number"
        initial.append(f"--{cell}:{zero};")
        hold.append(f"--{cell}:-100000;")
        write.append(f"--{cell}:{source};")
        delays.append(f"--{cell} 0s 100000000s")
    markers = timelines(sheet, ranges)
    sheet.rule(".stored", hold + ["transition:" + ",".join(delays) + ";"])
    # The last frame writes the new weights and the receipt in the same layout.
    # The receipt turns the batch off and holds those coordinates for the next run.
    sheet.rules.append("@container style(--finished:1){")
    sheet.rule(".stored", write + ["transition:none;"])
    sheet.rules.append("}")
    sheet.rule("form:has(#empty:checked) .stored", initial + ["transition:none;"])
    return '<div class="stored">' + markers + "</div>"


def state(sheet):
    for name in (
        "finished",
        "compact",
        "request",
        "busy",
        "receipt",
        "lessons",
        "replay",
        "go",
        "trained",
        "start",
        "proceed",
    ):
        sheet.typed[name] = "integer"
    sheet.local.update(("start", "proceed"))
    sheet.rules.extend(
        [
            "form:has(#trainA:checked) .control{--request:1}",
            "form:has(#trainB:checked) .control{--request:2}",
            "form:has(#practice:checked) .control{--replay:1}",
            ".control{--receipt:clamp(0,var(--ack),2);--lessons:max(0,var(--serial));--busy:calc(sign(var(--request))*sign(abs(var(--request) - var(--receipt))))}",
        ]
    )
    inputs = []
    for i in range(char.PARAMETERS):
        sheet.put(inputs, f"var(--base{i})", f"w{i}", shared=True)
    for i in range(char.N):
        sheet.put(
            inputs,
            f"clamp(0,var(--record{i}),31)",
            f"last{i}",
            shared=True,
            kind="integer",
        )
    sheet.rule(".model", inputs)


def train(sheet, *, webkit=False):
    if webkit:
        start = f"{FIRST_RATE:.12g}".removeprefix("0")
        delta = f"{RATE - FIRST_RATE:.12g}".removeprefix("0")
        rate = f"calc({start} + {delta}*sign(var(--lessons)))"
    else:
        rate = f"if(style(--lessons:0):{FIRST_RATE};else:{RATE})"
    data = [f"--rate:{rate};"]
    for i in range(char.N):
        source = (
            f"var(--corpus{i})"
            if i < LINE
            else f"calc(var(--replay)*var(--last{i - LINE}))"
        )
        sheet.put(data, source, f"c{i}", kind="integer", shared=True)
    count = " + ".join(f"sign(var(--c{i}))" for i in range(char.N) if i % LINE)
    sheet.put(data, f"max(1,{count})", "count", shared=True, kind="integer")
    sheet.rule(".engine", data)
    sheet.rules.append("@container style(--busy:1) and style(--corpusReady:1){")
    sheet.rules.append(
        ".engine{--start:1;transition:--start 0s 150ms;--go:var(--start)}"
    )
    for i in range(STEPS):
        sheet.rules.append(
            f".f{i}{{--b1:{1 - BETA1 ** (i + 1):.12g};--b2:{1 - 0.999 ** (i + 1):.12g}}}"
        )
    for i in range(2, STEPS, 2):
        sheet.rules.append(f".f{i}{{--go:0}}")
    sheet.rules.append("@container style(--go:1){")
    for i in range(2, STEPS, 2):
        sheet.rules.append(
            f".f{i}{{--trained:{i};--proceed:1;transition:--proceed 0s 70ms;--go:var(--proceed)}}"
        )
    # The last commit inherits --go from the preceding checkpoint.
    sheet.rules.append(f".f{STEPS}{{--trained:{STEPS};--finished:1}}")
    # A short run stops before the first unused forward/backward pass.
    sheet.rules.append(
        "@container style(--compact:1){"
        f".f{COMPACT_STEPS - 1}>.commit{STEPS}{{--go:0;--trained:{COMPACT_STEPS};--finished:1}}"
        "}"
    )
    graph = char.batch(sheet, line_size=LINE, skip_first=True, webkit=webkit)
    updates, commit = adam(
        sheet, char.PARAMETERS, beta1=BETA1, gradient_scale=graph.gradient_scale
    )
    sheet.rule(f".back{STEPS}", graph.forward + graph.backward + updates)
    # A replay slot starts with a nonzero character exactly when it is in
    # the batch. Otherwise its non-inherited temporaries default to zero.
    for offset, (forward, backward) in graph.replay.items():
        sheet.rules.append(f"@container not style(--c{offset}:0){{")
        sheet.rule(f".back{STEPS}", forward + backward)
        sheet.rules.append("}")
    sheet.rule(f".commit{STEPS}", commit)
    sheet.rules.append("}}")


def inference(sheet, *, webkit=False):
    char.generator(sheet, webkit=webkit)
    # The three automatic probes seed the generator with only the first
    # word. No suffix from the history enters a generated context.
    for row in range(3):
        codes = [f"var(--last{row * LINE + i})" for i in range(char.C)]
        first_stop = ",".join(
            f"{i} + 8*sign(abs({x}*({x} - 27)))" for i, x in enumerate(codes)
        )
        sheet.rule(
            f".probe{row}",
            [
                f"--promptLength:min(8,{first_stop});",
                *(f"--prompt{i}:{x};" for i, x in enumerate(codes)),
            ],
        )
    for i in range(char.C):
        sheet.rules.append(
            f".readout{{--echo{i}:calc(var(--prompt{i}) * max(0,sign(var(--promptLength) - {i})))}}"
        )
        sheet.typed[f"echo{i}"] = "integer"
    context = ["--prior:27164;--temp:0;"]
    for i in range(char.C):
        choices = []
        for length in range(char.C + 1):
            j = i + length - char.C
            choices.append((length, f"var(--prompt{j})" if j >= 0 else "0"))
        context.append(f"--in{i}:{select('promptLength', choices, arithmetic=webkit)};")
    sheet.rule(".readout", context)


def compile_css(*, webkit=False):
    sheet = Sheet()
    state(sheet)
    markers = register(sheet)
    train(sheet, webkit=webkit)
    inference(sheet, webkit=webkit)
    return sheet.render(), markers
