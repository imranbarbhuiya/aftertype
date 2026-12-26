"""Compile the Stories lookup tables and reuse attention keys and values."""

from itertools import chain

from story import CONTEXT, ORDERS, VOCAB

# Prime, coprime to the vocabulary size. On the published tables the longest
# bucket has 32 entries and every quotient fits in six decimal digits.
BUCKETS = 1151
PACK = 6


def pack(row, size=PACK):
    # Substitution of an unregistered CSS variable preserves the decimal
    # literal. All six bytes are exact in the double used by CSS math.
    if not 1 <= size <= 6:
        raise ValueError("Pack at most six bytes into a CSS number")
    return tuple(
        sum((v + 127) << (8 * j) for j, v in enumerate(row[start : start + size]))
        for start in range(0, len(row), size)
    )


def buckets(keys, rows):
    groups = [[] for _ in range(BUCKETS)]
    for key, row in zip(keys, rows[1:], strict=True):
        tag, bucket = divmod(key, BUCKETS)
        groups[bucket].append((tag, pack(row)))
    return groups


def functions(size):
    # A variable containing a comma-separated list is still one argument.
    # Pass the literal columns directly to the functions instead.
    args = ",".join(f"--i{j}:-1" for j in range(1, size + 1))
    find = ";".join(f"style(--tag:var(--i{j})):{j}" for j in range(1, size + 1))
    pick = ";".join(f"style(--row:{j}):var(--i{j})" for j in range(1, size + 1))
    yield f"@function --find(--tag,{args}){{result:if({find};else:0)}}"
    yield f"@function --pick(--row,--default,{args}){{result:if({pick};else:var(--default))}}"


def suffix_rules(tables, weights, typed, context=CONTEXT):
    """One matched rule per bank, then an exact lookup inside its bucket."""
    banks = [buckets(keys, weights[f"pair{i}"]["values"]) for i, keys in enumerate(tables)]
    yield from functions(max(len(group) for bank in banks for group in bank))
    for i, (order, bank) in enumerate(zip(ORDERS, banks, strict=True)):
        name = chr(65 + i)
        default = pack(weights[f"pair{i}"]["values"][0])
        key = f"var(--c{context - order})"
        for slot in range(context - order + 1, context):
            key = f"({key}*{VOCAB} + var(--c{slot}))"
        # Don't register the full key. A ten-digit value loses precision
        # when serialized back into a CSS expression. Chrome also needs the
        # var() copy for equality queries on some large calculated integers.
        for field in ("bucket", "hash", "tag"):
            typed[field + name] = "integer"
        yield (
            f".engine,.advance{{--bucket{name}:mod({key},{BUCKETS});"
            f"--hash{name}:var(--bucket{name});--tag{name}:round(down,{key}/{BUCKETS},1)}}"
        )
        for b, group in enumerate(bank):
            row = f"row{name}"
            tags = ",".join(str(tag) for tag, _ in group)
            match = f"--{row}:--find(var(--tag{name}),{tags});" if group else ""
            values = []
            for j, fallback in enumerate(default):
                column = ",".join(str(v[j]) for _, v in group)
                value = f"--pick(var(--{row}),{fallback},{column})" if group else fallback
                values.append(f"--{name}{j}:{value};")
            yield f"@container style(--hash{name}:{b}){{.step{{{match}{''.join(values)}}}}}"


def prompt_layers(context=CONTEXT):
    """Each wrapper reads one prompt token using the same projection rules."""
    return "".join(f'<div class="project slot{i}">' for i in range(context - 1))


def projections(params):
    last = len(params["pos"]) - 1
    channels = len(params["skip"][0])
    yield ".engine{--token:var(--c0)}"
    carry, shift = [], []
    for t in range(last):
        initial = []
        for key in ("k", "v"):
            for j in range(channels):
                dest = f"--{key}{t}_{j}"
                initial.append(f"{dest}:var(--{key}{last}_{j});")
                # Shift through a separate name on .advance so all reads
                # refer to the previous step, even when token IDs repeat.
                carry.append(f"--old{key}{t}_{j}:var(--{key}{t + 1}_{j});")
                shift.append(f"{dest}:var(--old{key}{t}_{j});")
        yield f".slot{t}{{--token:var(--c{t + 1});{''.join(initial)}}}"
    yield ".advance{--token:var(--winner);" + "".join(carry) + "}"
    yield ".step:not(.first){" + "".join(shift) + "}"
    # Each head has five channels. Unpack one literal per head only on
    # the element that loads the token, before shifting its K and V.
    depth = len(params["k"][0][0])
    for keys, selector in ((("k", "v"), ".project,.step"), (("q", "skip"), ".step")):
        fields = []
        for key in keys:
            prefix = f"{key}{last}_" if key in ("k", "v") else key
            for j in range(channels):
                word = f"var(--{key}P{j // depth})"
                value = f"mod(round(down,{word}/{256 ** (j % depth)},1),256) - 127"
                fields.append(f"--{prefix}{j}:calc({value});")
        yield selector + "{" + "".join(fields) + "}"
    for i in range(VOCAB):
        fields = []
        for key in ("k", "v", "q", "skip"):
            values = params[key][i]
            if key != "skip":
                values = list(chain.from_iterable(values))
            fields.append("".join(f"--{key}P{j}:{v};" for j, v in enumerate(pack(values, depth))))
        k, v, q, skip = fields
        if "recall" in params and i >= 3:
            # Stamp the current position once on the existing token lookup.
            # Later steps inherit the stamp until the same word appears again.
            k += f"--seen{i}:var(--position);"
        yield f"@container style(--token:{i}){{.project,.step{{{k}{v}}}.step{{{q}{skip}}}}}"
