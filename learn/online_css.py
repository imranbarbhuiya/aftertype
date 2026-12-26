"""Online error correction and a reusable state register built from CSS view timelines."""

from learn.compiler import Sheet
from learn.online_model import (
    ALPHABET,
    CAPACITY,
    FEATURES,
    KNOWN,
    NOVEL,
    RIDGE,
    WIDTH,
    D,
)
from network_css import prop

V = len(ALPHABET)


def s(i, j):
    # A symmetric matrix only needs its upper triangle.
    return f"s{min(i, j)}_{max(i, j)}"


def w(k, j):
    return f"w{k}_{j}"


def dot(xs, ys):
    terms = (f"{x}*{y}" for x, y in zip(xs, ys, strict=True))
    return "calc(" + " + ".join(terms) + ")"


def project(sheet, name):
    """Compute the same network for the lesson, the independent query and probes."""
    rules = []
    ids = [prop(f"{name}{k}") for k in range(WIDTH)]

    def put(suffix, expr, kind="number"):
        key = sheet.put(rules, expr, name + suffix, kind=kind, shared=True)
        return prop(key)

    h, z, outputs = [], [], []
    for i, row in enumerate(FEATURES):
        angle = dot([f"{c:.15g}" for c in row], ids + ["1"])
        h.append(put(f"h{i}", f"sin({angle})"))
    for i in range(D):
        z.append(put(f"z{i}", dot([prop(s(i, j)) for j in range(D)], h)))
    q = put("Q", dot(h, z))
    known = put("Known", f"calc(min(1,var(--n))*max(0,sign({KNOWN} - {q})))", "integer")
    for k in range(WIDTH):
        y = put(f"y{k}", dot([prop(w(k, j)) for j in range(D)], h))
        outputs.append(y)
        put(f"Letter{k}", f"clamp(0,{V}*{y},{V})", "integer")
    if name == "cue":
        add = put(
            "Add",
            f"calc(min(1,{CAPACITY} - var(--n))*clamp(0,1 + sign({q} - {NOVEL}),1))",
            "integer",
        )
        put(
            "Allow",
            f"min(var(--cueReady),var(--targetReady),{known} + {add},sign(max(0,{q})))",
            "integer",
        )
        errors = []
        for k, y in enumerate(outputs):
            errors.append(put(f"Err{k}", f"calc(var(--target{k}) / {V} - {y})"))
        worst = ",".join(f"abs({err})" for err in errors)
        put("Same", f"min({known},max(0,sign(.5 - {V}*max({worst}))))", "integer")
    sheet.rule("." + name + "-math", rules)


def update():
    """Yield register name, initial value, numeric extent and next value."""
    for i in range(D):
        for j in range(i, D):
            key = s(i, j)
            expr = f"calc({prop(key)} - var(--cueAdd)*var(--cuez{i})*var(--cuez{j}) / max(.001,{RIDGE} + var(--cueQ)))"
            yield key, int(i == j), 2, expr
    for k in range(WIDTH):
        for j in range(D):
            key = w(k, j)
            expr = f"calc({prop(key)} + var(--cueErr{k})*var(--cuez{j}) / max(.0001,var(--cueQ)))"
            yield key, 0, 4, expr
    yield "size", 0, 16, "calc(var(--n) + var(--cueAdd))"


def memory(sheet):
    # Each zero-height marker drives one timeline, mapping its vertical
    # position back into a number on an ancestor. No scroll action is required.
    names, animations, markers = [], [], []
    init, lock, read, write, move = [], [], [], [], []
    proposals, held = [], []
    for key, zero, extent, next_value in update():
        shadow, cell = "draft" + key, "saved" + key
        for name in (key, shadow, cell):
            sheet.typed[name] = "number"
        names.append("--t" + key)
        animations.append(f"read{key} 1s linear both")
        sheet.rules.append(
            f"@keyframes read{key}{{from{{--{key}:-{extent}}}to{{--{key}:{extent}}}}}"
        )
        init.append(f"--{cell}:{zero};")
        read.append(
            f"--{shadow}:if(style(--cueAllow:1):{next_value};else:{prop(key)});"
        )
        proposals.append(f"--{shadow} 0s 100000000s")
        held.append(f"--{cell} 0s 100000000s")
        lock.append(f"--{cell}:-20;")
        write.append(f"--{shadow}:-21;")
        move.append(f"--{cell}:{prop(shadow)};")
        markers.append(
            f'<i style="top:calc({524288 // extent}px * ({extent} - {prop(cell)}));view-timeline:--t{key} block"></i>'
        )
    timelines = ",".join(names)
    sheet.rules.extend(
        [
            f".scope{{timeline-scope:{timelines}}}",
            f".memory{{animation:{','.join(animations)};animation-timeline:{timelines}}}",
            ".markers{position:absolute;top:0;left:0;width:1px;height:1px;overflow:clip;pointer-events:none;opacity:0}",
            ".track{position:absolute;top:0;left:0;width:1px;height:1048576px;overflow:hidden;overflow-anchor:none}",
            ".track i{position:absolute;width:1px;height:0}",
            ".track:after{display:block;content:'';height:1048592px}",
        ]
    )
    # A radio change creates a short write pulse. Outside that pulse the
    # committed coordinates are held while new inputs change the proposal.
    # Freeze the proposal during the pulse, so feedback cannot update twice.
    for key in ("n", "request", "queued", "armed", "settled", "pulse", "pending"):
        sheet.typed[key] = "integer"
    sheet.rules.extend(
        [
            ".meter{--n:clamp(0,var(--size),16)}",
            "form:has(#teachA:checked) .pulse{--request:1}",
            "form:has(#teachB:checked) .pulse{--request:2}",
            # A click can also blur the editor. Wait for both measurements,
            # then give the proposal a full style update before freezing it.
            ".pulse{--queued:var(--request);transition:none}",
            "@container not (style(--cueReady:1) and style(--targetReady:1)){.pulse{--queued:-1;transition:--queued 0s 100000000s}}",
            (
                ".clock{--armed:var(--queued);--settled:var(--queued);transition:--armed 0s 50ms,--settled 0s 260ms;"
                "--pulse:sign(abs(var(--armed) - var(--settled)));--pending:sign(abs(var(--request) - var(--settled)))}"
            ),
            "form:has(#empty:checked) .clock{transition:none;--armed:0;--settled:0;--pending:0;--pulse:0}",
        ]
    )
    sheet.rule(".proposal", read + ["transition:none;"])
    sheet.rule(".stored", lock + ["transition:" + ",".join(held) + ";"])
    sheet.rules.append("@container style(--pulse:1){")
    sheet.rule(".proposal", write + ["transition:" + ",".join(proposals) + ";"])
    sheet.rule(".stored", move + ["transition:none;"])
    sheet.rules.append("}")
    sheet.rule("form:has(#empty:checked) .stored", init + ["transition:none;"])
    return (
        '<div class="proposal"><div class="stored"><div class="markers" aria-hidden="true"><div class="track">'
        + "".join(markers)
        + "</div></div></div></div>"
    )


def compile_css():
    sheet = Sheet()
    project(sheet, "cue")
    project(sheet, "ask")
    markers = memory(sheet)
    return sheet.render(), markers
