"""Generate the attention, feed-forward and readout CSS for either vocabulary."""

from itertools import chain

BLOCK = 128


def prop(n):
    return f"var(--{n})"


def weighted(names, weights):
    return " + ".join(f"{prop(n)} * {w}" for n, w in zip(names, weights, strict=True))


def total(names):
    return " + ".join(map(prop, names))


def maximum(names):
    return "max(" + ", ".join(map(prop, names)) + ")"


def packed_weights(bank, values):
    # Three signed weights fit in one exactly representable 24-bit integer.
    packed = [
        sum((v + 127) << (8 * k) for k, v in enumerate(values[start : start + 3]))
        for start in range(0, len(values), 3)
    ]
    return "".join(f"--{chr(65 + bank)}{j}:{n};" for j, n in enumerate(packed))


def stylesheet(typed, rules, *, local=()):
    registers = [
        f'@property --{name} {{ syntax:"<{kind}>"; inherits:{"false" if name in local else "true"}; initial-value:0 }}'
        for name, kind in typed.items()
    ]
    return "\n".join(registers + rules)


def network(Q, rules, declare, choices=1, *, exclude=(), lookup=None, sampler=None):
    P = {name: entry["values"] for name, entry in Q.items()}
    BANKS = sum(name.startswith("pair") for name in P)
    T, V, H, D, F = (
        len(P["pos"]),
        len(P["out"]),
        len(P["pos"][0]),
        len(P["q"][0][0]),
        len(P["bias"]),
    )
    C = H * D
    pack = lookup.PACK if lookup else 3
    if lookup:
        rules.extend(lookup.projections(P))
    else:
        rules.append("/* One-hot token projections. Only the newest token supplies the query. */")
        for t in range(T):
            for i in range(V):
                rules.append(f"@container style(--c{t}: {i}) {{ .step {{")
                for key in ("k", "v", "q") if t == T - 1 else ("k", "v"):
                    flat = chain.from_iterable(P[key][i])
                    prefix = key if key == "q" else f"{key}{t}_"
                    rules.append("  " + " ".join(f"--{prefix}{j}:{v};" for j, v in enumerate(flat)))
                if t == T - 1:
                    rules.append(
                        "  " + " ".join(f"--skip{j}:{v};" for j, v in enumerate(P["skip"][i]))
                    )
                rules.append("} }")
    if sampler:
        sampler.bounds(rules, declare, F)
    rules.append("/* Each nested .step reuses this block. */\n.step {")
    rules.append("  " + " ".join(f"--old{i}:var(--c{i});" for i in range(1, T)))
    rules.append("  /* Softmax over positions, independently per head. */")
    qk = [
        a * b
        for a, b in zip(
            chain.from_iterable(Q["q"]["scale"]),
            chain.from_iterable(Q["k"]["scale"]),
            strict=True,
        )
    ]
    for h in range(H):
        for t in range(T):
            dot = " + ".join(
                f"var(--q{j}) * var(--k{t}_{j}) * {qk[j]:.10g}" for j in range(h * D, (h + 1) * D)
            )
            rules.append(declare(f"s{h}{t}", f"calc(({dot}) / sqrt({D}) + {P['pos'][t][h]})"))
        rules.append(declare(f"peak{h}", maximum(f"s{h}{t}" for t in range(T))))
        for t in range(T):
            rules.append(declare(f"e{h}{t}", f"exp(var(--s{h}{t}) - var(--peak{h}))"))
        rules.append(declare(f"sum{h}", f"calc({total(f'e{h}{t}' for t in range(T))})"))
        for t in range(T):
            rules.append(declare(f"a{h}{t}", f"calc(var(--e{h}{t}) / var(--sum{h}))"))
    rules.append("  /* Concatenate attention outputs and add the most recent token embedding. */")
    for j in range(C):
        h = j // D
        expr = " + ".join(f"var(--a{h}{t}) * var(--v{t}_{j})" for t in range(T))
        rules.append(
            declare(
                f"x{j}",
                f"calc(var(--skip{j}) * {Q['skip']['scale'][j]:.10g} + var(--on{h},0) * {Q['v']['scale'][h][j % D]:.10g} * ({expr}))",
            )
        )
    rules.append("  /* ReLU feed-forward layer. */")
    x = [f"x{j}" for j in range(C)]
    for j, col in enumerate(zip(*P["up"])):
        local = " + ".join(
            f"(mod(round(down,var(--{chr(65 + i)}{j // pack}) / {256 ** (j % pack)},1),256) - 127) * {Q[f'pair{i}']['scale'][j]:.10g}"
            for i in range(BANKS)
        )
        rules.append(
            declare(
                f"h{j}",
                f"max(0, {P['bias'][j]} + {local} + ({weighted(x, col)}) * {Q['up']['scale'][j]:.10g})",
            )
        )
    rules.append("  /* Residual readout and deterministic argmax. Ties favor lower token IDs. */")
    valid = [i for i in range(V) if i not in exclude]
    for j, col in enumerate(zip(*P["down"])):
        terms = []
        for off in range(0, F, 32):
            dot = weighted([f"h{i}" for i in range(off, min(off + 32, F))], col[off : off + 32])
            if sampler:
                # The 48-unit Stories layer fits directly in a single calc().
                terms.append(f"({dot})")
            else:
                name = f"part{j}_{off}"
                terms.append(prop(name))
                rules.append(declare(name, f"calc({dot})"))
        skip = weighted(x, [row[j] for row in P["direct"]])
        direct = f"{P['out'][j]} + ({skip}) * {Q['direct']['scale'][j]:.10g}"
        hidden = f"({' + '.join(terms)}) * {Q['down']['scale'][j]:.10g}"
        if "recall" in P and j >= 3:
            # Include both signed contributions before testing the upper bound.
            age = f"var(--position) - var(--seen{j},-100)"
            for key, span in (("recall", "var(--window)"), ("recent", "4")):
                direct += f" + {P[key][j - 3]} * clamp(0,{span} - ({age}),1)"
        if sampler and j > valid[BLOCK - 1]:
            ceiling = max(0, max(col)) * Q["down"]["scale"][j]
            expr = sampler.bounded_score(rules, j, direct, hidden, ceiling, T - 1)
        else:
            delta = sampler.adjust(j, T - 1) if sampler else ""
            expr = f"calc({direct} + {hidden}{delta})"
        rules.append(declare(f"z{j}", expr))

    readout(rules, declare, V, valid, choices, sampler)


def readout(rules, declare, V, valid, choices, sampler):
    """Select and normalize logits from any CSS model."""

    # Bound the number of terms per CSS expression for large vocabularies.
    def reduce_css(name, values, function, peak=None):
        def combine(items):
            if function == "calc":
                return "calc(" + " + ".join(items) + ")"
            return function + "(" + ", ".join(items) + ")"

        if len(values) <= 256:
            return combine(values)
        parts = []
        for off in range(0, len(values), BLOCK):
            part = f"{name}Block{off}"
            expr = combine(values[off : off + BLOCK])
            if peak and sampler:
                # Only blocks tied for the maximum can contain the winning ID.
                expr = f"if(style(--{peak}Block{off}:var(--{peak})):{expr};else:{2 * V})"
            rules.append(declare(part, expr))
            parts.append(prop(part))
        return combine(parts)

    def select(names, peak, result):
        rules.append(declare(peak, reduce_css(peak, [prop(names[i]) for i in valid], "max")))
        ids = [f"{i} + {V} * sign(var(--{peak}) - var(--{names[i]}))" for i in valid]
        if sampler and result == "top1":
            # Later sampled steps need the maximum score but not its token ID.
            rules.append("}\n@container not style(--skipTop:1){.step {")
        rules.append(declare(result, reduce_css(result, ids, "min", peak), "integer"))

    select([f"z{i}" for i in range(V)], "best", "winner" if choices == 1 else "top1")
    if choices != 1:
        rules.append(declare("winner", "var(--top1)", "integer"))
    if sampler:
        rules.append("}")
    rules.append(
        "}\n.first { /* Only the visible next-token distribution needs a final softmax. */"
    )
    for i in range(V):
        rules.append(declare(f"w{i}", f"exp(var(--z{i}) - var(--best))"))
    rules.append(declare("den", reduce_css("den", [prop(f"w{i}") for i in range(V)], "calc")))
    for i in range(V):
        rules.append(declare(f"p{i}", f"calc(var(--w{i}) / var(--den))"))
    if choices > 1:
        # Only the first position needs second and third choices.
        rules.append(declare("prob1", "calc(1 / var(--den))"))
        for rank in range(2, choices + 1):
            names = []
            for i in range(V):
                previous = f"z{i}" if rank == 2 else f"rank{rank - 1}_{i}"
                name = f"rank{rank}_{i}"
                names.append(name)
                rules.append(
                    declare(
                        name,
                        f"calc(var(--{previous}) - 10000 * (1 - sign(abs(var(--top{rank - 1}) - {i}))))",
                    )
                )
            select(names, f"best{rank}", f"top{rank}")
            rules.append(
                declare(
                    f"prob{rank}",
                    f"calc(exp(var(--best{rank}) - var(--best)) / var(--den))",
                )
            )
    rules.append("}")
