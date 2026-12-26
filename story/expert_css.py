"""Compile a balanced routing tree and a bank of feed-forward networks to CSS."""

from network_css import weighted
from story.depth import WIDTH
from story.experts import COUNT, UNITS


def functions():
    # A shared function for each group of 64 inputs keeps a million terms
    # compact. Only the chosen expert's integer coefficients are substituted.
    args = [f"--weight{i}" for i in range(WIDTH)]
    for name, source, size in (
        ("expand", "feature", WIDTH),
        ("contract", "unit", UNITS),
    ):
        for offset in range(0, size, WIDTH):
            row = [f"{source}{offset + i}" for i in range(WIDTH)]
            dot = weighted(row, [f"var({arg})" for arg in args])
            yield f"@function --{name}{offset}({','.join(args)}){{result:calc({dot})}}"


def project(w, name, col):
    terms = []
    for start in range(0, len(w["values"]), WIDTH):
        coeffs = ",".join(str(row[col]) for row in w["values"][start : start + WIDTH])
        terms.append(f"--{name}{start}({coeffs})")
    return f"({' + '.join(terms)}) * {w['scale'][col]:.10g}"


def select(weights, var):
    # Keep the router on the unmodified output so training and execution
    # always agree about which branch receives a given story.
    def child(node):
        return str(node - COUNT + 1) if node >= COUNT - 1 else f"var(--branch{node})"

    for node, axis in enumerate(zip(*weights["planes"]["values"])):
        dot = weighted([f"final{i}" for i in range(WIDTH)], axis)
        score = f"{weights['thresholds']['values'][node]} + {dot}"
        direction = f"sign(max(0,{score}))"
        left, right = child(2 * node + 1), child(2 * node + 2)
        var(f"branch{node}", f"calc({left} + {direction} * ({right} - {left}))")
    var("route", "var(--branch0)", shared=True)

    # if() resolves only the selected argument list. The rest of the bank
    # stays in the stylesheet without computing inactive hidden units.
    def choose(name, j):
        cases = []
        for i in range(COUNT):
            dot = project(weights[f"{name}{i}"], name, j)
            cases.append(f"style(--route:{i}):calc({dot});")
        return "if(" + "".join(cases) + "else:0)"

    for i in range(UNITS):
        var(f"unit{i}", f"max(0,{choose('expand', i)})")
    for i in range(WIDTH):
        var(f"refined{i}", f"calc(var(--residual{i}) + {choose('contract', i)})")
