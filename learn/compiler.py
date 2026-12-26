"""Compile forward and reverse passes into CSS numeric custom properties.

An element holds one full batch. Every update reuses the same declarations
and all the examples in a batch share their token projections.
"""

from collections import defaultdict
from itertools import count
from math import sqrt

from learn.reference import OFFSETS, SHAPES, TEST, TRAIN, WIDTH, WORDS, initial
from network_css import maximum, prop, stylesheet, total

STEPS = (0, 4, 8, 16, 32)
SEEDS = (11, 0, 1, 2, 3)
PARAMETERS = int(OFFSETS[-1])


def indicator(name, i):
    return f"(1 - sign(abs({prop(name)} - {i})))"


def select(name, choices, *, arithmetic=False):
    """Select by ID, using one-hot arithmetic on engines without CSS if()."""
    if arithmetic:
        # Token and length IDs run from 0 to the last choice. Target logits
        # start at 1, with padding (0) taking the same fallback as in if().
        assert [i for i, _ in choices] == list(range(choices[0][0], choices[-1][0] + 1))
        assert choices[0][0] in (0, 1)
        terms = []
        for i, value in choices:
            if value == "0":
                continue
            mask = indicator(name, i)
            if i == choices[-1][0] and choices[0][0] == 1:
                mask = f"({indicator(name, 0)} + {mask})"
            terms.append(f"{mask}*{value}")
        return "calc(" + " + ".join(terms) + ")" if terms else "0"
    *arms, (_, fallback) = choices
    cases = "".join(f"style(--{name}:{i}):{value};" for i, value in arms)
    return f"if({cases}else:{fallback})"


def columns(rows):
    return list(zip(*rows, strict=True))


def matrices(shapes=SHAPES):
    ids = (f"w{i}" for i in count())
    return tuple([[next(ids) for _ in range(n)] for _ in range(m)] for m, n in shapes)


class Sheet:
    def __init__(self):
        self.typed = {}
        self.local = set()
        self.rules = []
        self.ids = count()

    def put(self, dest, expr, name=None, *, shared=False, kind="number"):
        if name is None:
            name = f"x{next(self.ids)}"
        self.typed[name] = kind
        if not shared:
            self.local.add(name)
        dest.append(f"--{name}:{expr};")
        return name

    def rule(self, selector, values):
        self.rules.append(selector + "{\n" + "\n".join(values) + "\n}")

    def render(self):
        return stylesheet(self.typed, self.rules, local=self.local)


class Graph:
    """Build a tape of adjoint contributions. Shared nodes add all incoming uses."""

    def __init__(self, sheet):
        self.sheet = sheet
        self.forward = []
        self.backward = []
        self.inputs = defaultdict(list)
        self.derivatives = {}

    def value(self, expr, name=None):
        key = self.sheet.put(self.forward, expr, name)
        # Emit an activation's derivative under the same optional line
        # condition as the activation, even though we sum its uses later.
        self.derivatives[key] = self.backward
        return key

    @staticmethod
    def grad(x):
        return "g" + x[1:] if x.startswith("w") else "d" + x

    def add(self, a, b):
        y = self.value(f"calc({prop(a)} + {prop(b)})")
        for x in (a, b):
            self.inputs[x].append(prop(self.grad(y)))
        return y

    def dot(self, left, right, scale=1):
        pairs = list(zip(left, right, strict=True))
        expr = " + ".join(f"{prop(a)}*{prop(b)}" for a, b in pairs)
        y = self.value(f"calc(({expr})*{scale})")
        dy = prop(self.grad(y))
        if scale != 1:
            dy += f"*{scale}"
        for a, b in pairs:
            self.inputs[a].append(f"{dy}*{prop(b)}")
            self.inputs[b].append(f"{dy}*{prop(a)}")
        return y

    def project(self, row, matrix):
        return [self.dot(row, column) for column in columns(matrix)]

    def normalize(self, scores):
        peak = self.value(maximum(scores))
        terms = [self.value(f"exp({prop(s)} - {prop(peak)})") for s in scores]
        denom = self.value(f"calc({total(terms)})")
        probs = [self.value(f"calc({prop(t)} / {prop(denom)})") for t in terms]
        return probs, peak, denom

    def winner(self, logits, name, *, dest=None):
        # Resolve ties in token order, before the display softmax can round
        # two close probabilities to the same value.
        # Compare computed numbers directly. In WebKit a style query
        # comparing two variables can miss even the maximum itself.
        peak = self.value(maximum(logits))
        candidates = ",".join(
            f"{i} + {len(logits)}*sign({prop(peak)} - {prop(p)})"
            for i, p in enumerate(logits)
        )
        return self.sheet.put(
            self.forward if dest is None else dest,
            f"min({candidates})",
            name,
            kind="integer",
            shared=True,
        )

    def attention(self, scores):
        """Softmax backward, applied without materializing a Jacobian."""
        probs, _, _ = self.normalize(scores)
        center = " + ".join(f"{prop(p)}*{prop(self.grad(p))}" for p in probs)
        mean = self.sheet.put(self.backward, f"calc({center})")
        for s, p in zip(scores, probs, strict=True):
            self.inputs[s].append(f"{prop(p)}*({prop(self.grad(p))} - {prop(mean)})")
        return probs

    def cross_entropy(self, scores, target, size):
        """Stable log-sum-exp loss and its derivative for one editable label."""
        probs, peak, denom = self.normalize(scores)
        chosen = self.value(
            select(target, [(i, prop(s)) for i, s in enumerate(scores[:8])])
        )
        for i, (s, p) in enumerate(zip(scores, probs, strict=True)):
            hot = f"if(style(--{target}:{i}):1;else:0)" if i < 8 else "0"
            self.inputs[s].append(f"({prop(p)} - {hot}) / {size}")
        return self.value(f"calc({prop(peak)} - {prop(chosen)} + log({prop(denom)}))")

    def gradients(self, parameters=PARAMETERS):
        # CSS resolves dependencies by name. All paths must end in an actual
        # gradient definition, including every trainable embedding and matrix.
        for x, terms in self.inputs.items():
            self.sheet.put(
                self.derivatives.get(x, self.backward),
                "calc(" + " + ".join(terms) + ")",
                self.grad(x),
            )
        assert all(f"w{i}" in self.inputs for i in range(parameters))


def projections(graph):
    embed, pos, query, key, value, output = matrices()
    # There are only 18 distinct (slot, word) pairs in the entire batch.
    # Reuse their activations and sum their gradients at each shared node.
    x = {
        (t, i): [graph.add(a, b) for a, b in zip(embed[i], pos[t], strict=True)]
        for t in range(3)
        for i in (range(8) if t < 2 else (8, 9))
    }
    q = {i: graph.project(x[2, i], query) for i in (8, 9)}
    k = {slot: graph.project(row, key) for slot, row in x.items()}
    scores = {
        (t, i, op): graph.dot(q[op], row, 1 / sqrt(WIDTH))
        for (t, i), row in k.items()
        for op in (8, 9)
        if t < 2 or i == op
    }
    values = {slot: graph.project(row, value) for slot, row in x.items()}
    return scores, values, output


def pool(graph, attention, rows, output):
    # Keep pooling before the output projection, as in the reference.
    # Reordering these linear operations changes close calls after rounding.
    pooled = [graph.dot(attention, col) for col in columns(rows)]
    return graph.project(pooled, output)


def batch(sheet):
    graph = Graph(sheet)
    scores, values, output = projections(graph)
    losses = []
    for j, row in enumerate(TRAIN):
        attention = graph.attention([scores[t, i, row[2]] for t, i in enumerate(row)])
        z = pool(graph, attention, [values[t, i] for t, i in enumerate(row)], output)
        losses.append(graph.cross_entropy(z, f"y{j}", len(TRAIN)))
    sheet.put(
        graph.forward, f"calc(({total(losses)}) / {len(losses)})", "loss", shared=True
    )
    graph.gradients()
    return graph


def adam(sheet, parameters=PARAMETERS, *, beta1=0.9, gradient_scale=1):
    """Write into fresh properties, then commit the entire vector on a child."""
    updates, commit = [], []
    decay = f"{beta1:.12g}".removeprefix("0")
    # Undo any scaling used during backpropagation before accumulating the
    # first and second moments, which depend on g and g² respectively.
    gain = f"{(1 - beta1) * 1e6 / gradient_scale:.12g}"
    square_gain = f"{1e9 / gradient_scale**2:.12g}"
    for i in range(parameters):
        w, m, v, g = [f"var(--{key}{i})" for key in "wmvg"]
        # Keep small second moments away from zero when WebKit serializes
        # computed values. Scale the first moment and epsilon by 10^6 and
        # the second by 10^12. The factors cancel in the update.
        sheet.put(updates, f"calc({decay}*{m} + {gain}*{g})", f"nm{i}", shared=True)
        sheet.put(
            updates, f"calc(.999*{v} + {square_gain}*{g}*{g})", f"nv{i}", shared=True
        )
        step = f"var(--rate)*var(--nm{i}) / var(--b1) / (sqrt(var(--nv{i}) / var(--b2)) + .01)"
        sheet.put(updates, f"calc({w} - {step})", f"nw{i}", shared=True)
        for key in "wmv":
            sheet.put(commit, f"var(--n{key}{i})", f"{key}{i}", shared=True)
    return updates, commit


def computation(sheet):
    for seed in SEEDS:
        sheet.rule(
            f"form:has(#seed option[value='{seed}']:checked) .engine",
            [f"--w{i}:{w:.12g};" for i, w in enumerate(initial(seed))],
        )
    sheet.rules.append(".engine{--rate:.055}")
    graph = batch(sheet)
    update_rules(sheet, graph, PARAMETERS, STEPS)


def update_rules(
    sheet, graph, parameters, steps, *, step_selector="#s", backward_when=None
):
    updates, commit = adam(sheet, parameters)
    # Descendants beyond the requested step just pass through the last state.
    for cls, declarations in [
        ("loss", graph.forward),
        ("back", graph.backward + updates),
        ("commit", commit),
    ]:
        arms = [
            f"form:has({step_selector}{n}:checked) .{cls}{n}"
            for n in steps
            if n or cls == "loss"
        ]
        if cls == "back" and backward_when:
            sheet.rules.append(f"@container {backward_when}{{")
        sheet.rule(",\n".join(arms), declarations)
        if cls == "back" and backward_when:
            sheet.rules.append("}")


def frames(steps=STEPS):
    start, close = [], []
    for i in range(steps[-1] + 1):
        forward = " ".join(f"loss{n}" for n in steps if i <= n)
        backward = " ".join(f"back{n}" for n in steps if i < n)
        start.append(f'<div class="frame f{i} {forward} {backward}">')
        close.append("</div>")
        if i < steps[-1]:
            commit = " ".join(f"commit{n}" for n in steps if i < n)
            start.append(f'<div class="{commit}">')
            close.append("</div>")
    return "\n".join(start), "".join(close)


def training_data(sheet):
    # Only training targets depend on the preset and the 32 individual edits.
    normal, flipped = [], []
    for i, (left, right, op) in enumerate(TRAIN):
        a, b = (left, right) if op == 8 else (right, left)
        normal.append(f"--y{i}:{a};")
        flipped.append(f"--y{i}:{b};")
    sheet.rule(".engine", normal)
    sheet.rule("form:has(#flip:checked) .engine", flipped)
    for i in range(len(TRAIN)):
        for j in range(8):
            sheet.rules.append(
                f'form:has(#y{i} option[value="{j}"]:checked) .engine{{--y{i}:{j}}}'
            )
    for i in range(STEPS[-1]):
        sheet.rules.append(
            f".f{i}{{--b1:{1 - 0.9 ** (i + 1):.12g};--b2:{1 - 0.999 ** (i + 1):.12g}}}"
        )


def inference(sheet):
    """A fresh forward pass on the user's query, downstream of training."""
    graph = Graph(sheet)
    scores, values, output = projections(graph)
    out = graph.forward
    keys, rows = [], []
    for t, name in enumerate(("first", "second", "verb")):
        ids = range(8) if t < 2 else (8, 9)
        for i in ids:
            sheet.rules.append(
                f'.readout:has(#{name} option[value="{i}"]:checked){{--{name}:{i}}}'
            )

        def score(i, t=t):
            if t == 2:
                return prop(scores[t, i, i])
            return select("verb", [(j, prop(scores[t, i, j])) for j in (8, 9)])

        keys.append(graph.value(select(name, [(i, score(i)) for i in ids])))
        rows.append(
            [
                graph.value(select(name, [(i, prop(values[t, i][v])) for i in ids]))
                for v in range(WIDTH)
            ]
        )
    attention, _, _ = graph.normalize(keys)
    z = pool(graph, attention, rows, output)
    probs, _, _ = graph.normalize(z)
    for prefix, group in (("a", attention), ("p", probs)):
        for i, x in enumerate(group):
            sheet.put(out, prop(x), f"{prefix}{i}", shared=True)
    graph.winner(z, "winner")
    sheet.put(out, maximum(probs), "peak", shared=True)
    sheet.put(
        out,
        "mod(var(--second) - var(--first),8)",
        "offset",
        kind="integer",
        shared=True,
    )
    sheet.put(
        out,
        "round(nearest,var(--loss) * 10000,1)",
        "fixed",
        kind="integer",
        shared=True,
    )
    validation(graph, scores, values, output)
    sheet.rule(".readout", out)


def validation(graph, scores, values, output):
    """Grade predictions separately. No target or test result feeds the trainer."""
    out = graph.forward
    guesses = []
    for j, row in enumerate(TEST):
        keys = [scores[t, i, row[2]] for t, i in enumerate(row)]
        attention, _, _ = graph.normalize(keys)
        z = pool(graph, attention, [values[t, i] for t, i in enumerate(row)], output)
        guess = graph.winner(z, f"guess{j}")
        a, b = (row[0], row[1]) if row[2] == 8 else (row[1], row[0])
        expected = graph.sheet.put(
            out,
            f"if(style(--reverse:1):{b};else:{a})",
            f"expected{j}",
            kind="integer",
            shared=True,
        )
        hit = graph.sheet.put(
            out,
            f"calc(1 - sign(abs({prop(guess)} - {prop(expected)})))",
            f"hit{j}",
            kind="integer",
            shared=True,
        )
        guesses.append(prop(hit))
    graph.sheet.put(
        out, f"calc({' + '.join(guesses)})", "correct", shared=True, kind="integer"
    )


def instruments(sheet):
    sheet.typed["tenths"] = "integer"
    sheet.rules.append("form:has(#flip:checked) .readout{--reverse:1}")
    for n in STEPS:
        sheet.rules.append(f"form:has(#s{n}:checked) .readout{{--steps:{n}}}")
    for i in range(STEPS[-1] + 1):
        sheet.rules.append(f".f{i}{{--L{i}:var(--loss)}}")
        sheet.rules.append(
            f".curve i:nth-child({i + 1}){{--sample:var(--L{i});--index:{i}}}"
        )
    for i in range(len(WORDS)):
        sheet.rules.append(
            f".distribution li:nth-child({i + 1}){{--chance:var(--p{i})}}"
        )
        sheet.rules.append(
            f"@container style(--winner:{i}){{.distribution li:nth-child({i + 1}){{--color:var(--blue);font-weight:600}}}}"
        )
    caption = " ".join(f'"{word}"' for word in WORDS)
    sheet.rules.append(
        f"@counter-style token{{system:fixed 0;symbols:{caption};suffix:''}}"
    )
    sheet.rules.append(
        "@counter-style digits{system:numeric;symbols:'0' '1' '2' '3' '4' '5' '6' '7' '8' '9';pad:4 '0'}"
    )


def compile_css():
    sheet = Sheet()
    training_data(sheet)
    computation(sheet)
    inference(sheet)
    instruments(sheet)
    return sheet.render()
