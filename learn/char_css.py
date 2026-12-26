"""Compile a one-block causal character decoder and its training loop to CSS."""

from math import sqrt

from learn import char_model as model
from learn.compiler import (
    Graph,
    Sheet,
    columns,
    indicator,
    matrices,
    select,
    update_rules,
)
from network_css import maximum, prop, total

C = model.CONTEXT
N = model.MAX_TEXT
V = len(model.ALPHABET)
PARAMETERS = int(model.OFFSETS[-1])
STEPS = (0, 4, 8, 16, 32)
PRESET_STEPS = (0, 4, 8, 16)
PRESET_RATE = 0.061
SEEDS = (11, 0, 1, 2)
RATE = 0.055
LENGTH = 24
TEMPERATURES = (0, 0.7, 1)


class Decoder(Graph):
    """Each tape holds one training batch or one step of generation."""

    def __init__(self, sheet, *, webkit=False):
        super().__init__(sheet)
        self.webkit = webkit
        # Small derivatives can round through zero in WebKit and reverse
        # the first Adam update. The optimizer cancels this factor.
        self.gradient_scale = 10_000 if webkit else 1
        self.replay = {}
        self.e, self.q, self.k, self.v, self.o, self.r, self.up, self.down, self.lm = (
            matrices(model.SHAPES)
        )

    def masked(self, token, i, value):
        if self.webkit:
            mask = indicator(token, i)
            return f"calc({mask})" if value == "1" else f"calc({mask}*{value})"
        return f"if(style(--{token}:{i}):{value};else:0)"

    def lookup(self, token):
        """Gather the active embedding. Send its gradient back to this row only."""
        row = []
        for column in columns(self.e):
            choices = list(enumerate(map(prop, column)))
            y = self.value(select(token, choices, arithmetic=self.webkit))
            row.append(y)
            for i, w in enumerate(column):
                self.inputs[w].append(self.masked(token, i, prop(self.grad(y))))
        return row

    def rms(self, x):
        ss = " + ".join(f"{prop(i)}*{prop(i)}" for i in x)
        scale = self.value(f"sqrt(({ss}) / {len(x)} + {model.EPS})")
        y = [self.value(f"calc({prop(i)} / {prop(scale)})") for i in x]
        projection = " + ".join(f"{prop(i)}*{prop(self.grad(i))}" for i in y)
        mean = self.sheet.put(self.backward, f"calc(({projection}) / {len(y)})")
        for i, j in zip(x, y, strict=True):
            self.inputs[i].append(
                f"({prop(self.grad(j))} - {prop(j)}*{prop(mean)}) / {prop(scale)}"
            )
        return y

    def silu(self, x):
        gate = self.value(f"calc(1 / (1 + exp(-1 * {prop(x)})))")
        y = self.value(f"calc({prop(x)}*{prop(gate)})")
        self.inputs[x].append(
            f"{prop(self.grad(y))}*{prop(gate)}*(1 + {prop(x)}*(1 - {prop(gate)}))"
        )
        return y

    def score(self, q, k, relative):
        """Relative keys are shared by distance across all the windows."""
        terms = list(zip(q, k, relative, strict=True))
        dot = " + ".join(f"{prop(a)}*({prop(b)} + {prop(r)})" for a, b, r in terms)
        y = self.value(f"calc(({dot}) / {sqrt(len(q))})")
        dy = self.sheet.put(
            self.backward, f"calc({prop(self.grad(y))} / {sqrt(len(q))})"
        )
        for a, b, r in terms:
            self.inputs[a].append(f"{prop(dy)}*({prop(b)} + {prop(r)})")
            for x in (b, r):
                self.inputs[x].append(f"{prop(dy)}*{prop(a)}")
        return y

    def project_token(self, e):
        x = self.rms(e)
        return e, x, self.project(x, self.k), self.project(x, self.v)

    def predict(self, window):
        e, x, _, _ = window[-1]
        q = self.project(x, self.q)
        scores = [
            self.score(q, row[2], r) for row, r in zip(window, self.r, strict=True)
        ]
        a = self.attention(scores)
        pool = [self.dot(a, col) for col in columns([row[3] for row in window])]
        h = [self.add(u, v) for u, v in zip(e, self.project(pool, self.o), strict=True)]
        hidden = [self.silu(u) for u in self.project(self.rms(h), self.up)]
        y = [
            self.add(u, v)
            for u, v in zip(h, self.project(hidden, self.down), strict=True)
        ]
        return self.project(self.rms(y), self.lm), a

    def target(self, z, token):
        """Do not count right-padding as an end token or a training example."""
        probs, peak, denom = self.normalize(z)
        choices = [(j + 1, prop(s)) for j, s in enumerate(z)]
        target = self.value(select(token, choices, arithmetic=self.webkit))
        mask = f"sign({prop(token)})"
        scale = f" * {self.gradient_scale}" if self.gradient_scale != 1 else ""
        for i, (s, p) in enumerate(zip(z, probs, strict=True), 1):
            hot = self.masked(token, i, "1")
            self.inputs[s].append(f"{mask}*({prop(p)} - {hot}){scale} / var(--count)")
        return self.value(
            f"calc({mask}*({prop(peak)} - {prop(target)} + log({prop(denom)})))"
        )


def batch(sheet, *, line_size=N, skip_first=False, webkit=False):
    g = Decoder(sheet, webkit=webkit)
    forward, backward = g.forward, g.backward
    # Project each character once. The target never reaches its own query,
    # and adjacent queries reuse seven keys and values.
    losses, hits = [], []
    for i in range(N):
        # A replayed line starts with its own empty context.
        if i % line_size == 0:
            g.forward, g.backward = forward, backward
            # The padding embedding contributes to shared weight derivatives.
            # Keep its RMS denominator defined even for an absent line.
            window = [g.project_token(g.e[0])] * C
            if webkit and i:
                g.forward, g.backward = g.replay[i] = ([], [])
            if skip_first:
                window = window[1:] + [g.project_token(g.lookup(f"c{i}"))]
                continue
        z, _ = g.predict(window)
        losses.append(g.target(z, f"c{i}"))
        guess = g.winner(z, f"guess{i}", dest=forward)
        hit = f"calc(1 - sign(abs({prop(guess)} + 1 - var(--c{i}))))"
        hits.append(sheet.put(forward, hit, f"hit{i}", kind="integer", shared=True))
        if (i + 1) % line_size:
            window = window[1:] + [g.project_token(g.lookup(f"c{i}"))]
    g.forward, g.backward = forward, backward
    sheet.put(g.forward, f"calc(({total(losses)}) / var(--count))", "loss", shared=True)
    sheet.put(g.forward, f"calc({total(hits)})", "correct", kind="integer", shared=True)
    g.gradients(PARAMETERS)
    return g


def checkpoints(sheet):
    """Defer the first batch so the selected control can paint immediately."""
    # The delayed value is local. Each checkpoint opens the next group on
    # a later rendering frame. Preset changes always select step zero.
    for name in ("go", "trained", "targetSteps", "proceed", "armed"):
        sheet.typed[name] = "integer"
    sheet.local.add("proceed")
    sheet.rules.append(
        ".engine{--go:1;--plan:calc(10 * var(--initial) + var(--preset,0))}"
        # Keep the original loss and guesses visible while the first
        # backward pass is deferred. Children can only run once it starts.
        ".f0{--go:var(--armed)}"
    )
    for n in STEPS:
        sheet.rules.append(f"form:has(.step{n}:checked) .engine{{--targetSteps:{n}}}")
    gate = "calc(1 - sign(abs(var(--proceed) - var(--plan))))"
    sheet.rules.append(
        "@container style(--corpusReady:1){"
        "form:has(.run:checked) .engine{--proceed:var(--plan);"
        "transition:--proceed 0s 180ms;--armed:" + gate + "}}"
    )

    # WebKit gets smaller groups and fewer total frames to retain. Earlier
    # frames still contain the full model and moments for every parameter.
    for i in range(2, STEPS[-1] + 1, 2):
        compact = i % 4 != 0
        if compact and i >= PRESET_STEPS[-1]:
            continue
        if compact:
            sheet.rules.append("@container style(--compact:1){")
        if i < STEPS[-1]:
            sheet.rules.append(f".f{i}{{--go:0}}")
        sheet.rules.append("@container style(--corpusReady:1) and style(--go:1){")
        selected = ",".join(f".step{n}:checked" for n in STEPS if n >= i)
        sheet.rules.append(f"form:has({selected}) .f{i}{{--trained:{i}}}")
        later = ",".join(f".step{n}:checked" for n in STEPS if n > i)
        if later:
            sheet.rules.append(
                f"form:has({later}) .f{i}{{"
                "--proceed:var(--plan);transition:--proceed 0s 90ms;--go:" + gate + "}"
            )
        sheet.rules.append("}")
        if compact:
            sheet.rules.append("}")


def trainer(sheet):
    for index, seed in enumerate(SEEDS, 1):
        sheet.rule(
            f"form:has(#seed option[value='{seed}']:checked) .engine",
            [f"--initial:{index};"]
            + [f"--w{i}:{w:.12g};" for i, w in enumerate(model.initial(seed))],
        )
    sheet.rules.append(f".engine{{--rate:{RATE}}}")
    for i in range(STEPS[-1]):
        sheet.rules.append(
            f".f{i}{{--b1:{1 - 0.9 ** (i + 1):.12g};--b2:{1 - 0.999 ** (i + 1):.12g}}}"
        )
    checkpoints(sheet)
    for i in range(STEPS[-1] + 1):
        sheet.rules.append(f".f{i}{{--L{i}:var(--loss)}}")
    graph = batch(sheet)
    sheet.rules.append("@container style(--corpusReady:1) and style(--go:1){")
    update_rules(
        sheet,
        graph,
        PARAMETERS,
        STEPS,
        step_selector=".step",
        backward_when="style(--armed:1)",
    )
    sheet.rules.append("}")


def generator(sheet, *, webkit=False):
    g = Decoder(sheet, webkit=webkit)
    out = g.forward
    window = [g.project_token(g.lookup(f"in{i}")) for i in range(C)]
    z, a = g.predict(window)
    probs, _, _ = g.normalize(z)
    g.winner(z, "top")
    for prefix, group in (("a", a), ("p", probs)):
        for i, x in enumerate(group):
            sheet.put(out, prop(x), f"{prefix}{i}", shared=True)
    # Sampling has independent state and never feeds back into Adam.
    peak = sheet.put(out, maximum(probs), "peak", shared=True)
    sheet.put(
        out, "mod(var(--prior) * 251,65521)", "state", shared=True, kind="integer"
    )
    acc = []
    for p in probs:
        r = g.value(f"calc({prop(p)} / {prop(peak)})")
        mass = f"max(0,sign({prop(r)} - .05))*pow({prop(r)},1 / max(.1,var(--temp)))"
        acc.append(g.value(f"calc({prop(acc[-1]) if acc else 0} + {mass})"))
    threshold = g.value(f"calc(var(--state) / 65521 * {prop(acc[-1])})")
    skip = " + ".join(f"max(0,sign({prop(x)} - {prop(threshold)}))" for x in acc[:-1])
    sheet.put(
        out,
        "calc(1 + var(--top))"
        if webkit
        else f"if(style(--temp:0):calc(1 + var(--top));else:calc({V} - ({skip})))",
        "winner",
        shared=True,
        kind="integer",
    )
    advance = ["--prior:var(--state);"]
    for i in range(C):
        sheet.put(out, f"var(--in{i})", f"prev{i}", kind="integer", shared=True)
        sheet.put(
            advance,
            f"var(--prev{i + 1})" if i + 1 < C else "var(--winner)",
            f"in{i}",
            kind="integer",
            shared=True,
        )
    sheet.typed["prior"] = "integer"
    # Hide the output while the readers run, but always define the shift.
    # Switching this rule on via a style query during overlapping reads
    # can leave descendants inheriting the unchanged prompt in Chromium.
    sheet.rule(".glyph", out)
    sheet.rule(".advance", advance)


def compile_css():
    sheet = Sheet()
    trainer(sheet)
    generator(sheet)
    data = []
    sheet.put(data, "max(1,var(--corpusLength))", "count", shared=True, kind="integer")
    for i in range(N):
        sheet.put(data, f"var(--corpus{i})", f"c{i}", kind="integer", shared=True)
    sheet.rule(".engine", data)
    # The reader returns a left-aligned array. Contexts are right-aligned
    # so the newest character always occupies the final query position.
    context = ["--prior:27164;"]
    for i in range(C):
        choices = []
        for length in range(C + 1):
            j = i + length - C
            choices.append((length, prop(f"prompt{j}") if j >= 0 else "0"))
        context.append(f"--in{i}:{select('promptLength', choices)};")
    sheet.rule(".readout", context)
    for temp in TEMPERATURES:
        sheet.rules.append(
            f".readout:has(#temp option[value='{temp}']:checked){{--temp:{temp}}}"
        )
    return sheet.render()
