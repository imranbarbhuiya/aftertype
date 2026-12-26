"""Compile a native input reader and its CSS pass sequence."""

from story import VOCAB, wordfont


def wrappers(context):
    """Each nested container starts one transition after its parent finishes."""
    passes = wordfont.passes(context)
    return "".join(f'<div class="pass{i}">' for i in passes), "</div>" * len(passes)


def rules(context, pass_delay, *, recent=None):
    """Capture two IDs per pass and restore the visible editor at the end."""
    passes = wordfont.passes(context)
    phases = " or ".join(f"style(--phase:{i})" for i in passes)
    yield (
        f"@container {phases}{{\n"
        "  #prompt{position:static;min-width:0;width:auto;field-sizing:content;border:none;"
        "padding:0;height:1px;margin-bottom:-1px;font:96px/1 StoryMeter;opacity:0;"
        "pointer-events:none}\n}"
    )
    # A chain of transitions waits for every measurement. A single keyframe
    # animation could skip passes when the browser misses a frame.
    for i in passes:
        yield (
            f"@container style(--pass{i - 1}:1){{.pass{i}{{--pass{i}:1;"
            f"transition:--pass{i} 0s {pass_delay}ms}}}}"
        )
    progress = " + ".join(f"var(--pass{i})" for i in range(len(passes) + 1))
    yield f".rail{{--phase:calc({progress})}}"
    slots = [f"--slot{i}" for i in range(context)]
    yield (
        ".capture{"
        + "".join(f"{s}:-1;" for s in slots)
        + "transition-property:"
        + ",".join(slots)
        + ";transition-delay:100000000s;"
        + "--ready:calc(sign(min("
        + ",".join(f"var({s})" for s in slots)
        + f") + 1) * max(0,var(--phase) - {len(passes)}))}}"
    )
    # A seven-digit registered property loses precision when substituted back
    # into math in Chrome. Split the expression before storing its two IDs.
    code = f"round(nearest,100cqi / 1ch * {wordfont.CALIBRATION},1)"
    for phase in passes:
        i = context - 2 * phase
        delay = ",".join("0s" if k in (i, i + 1) else "100000000s" for k in range(context))
        yield (
            f'@container style(--phase:{phase}){{#prompt{{font-feature-settings:"ccmp" 1,"{wordfont.feature(phase)}" 1}}'
            f".capture{{--slot{i}:round(down,{code} / {VOCAB},1);"
            f"--slot{i + 1}:mod({code},{VOCAB});transition-delay:{delay}}}}}"
        )
    source = "slot" if context > 8 else "c"
    for i in range(1, context):
        yield (
            f"@container style(--{source}{i - 1}:0) or style(--{source}{i - 1}:1)"
            f"{{.seed:nth-child({i + 1})::before{{content:counter(seed,capital)}}}}"
        )
    recent = recent or context
    yield (
        ".decode{"
        + "".join(f"--c{i}:var(--slot{i + context - recent});" for i in range(recent))
        + "}"
    )
    selectors = ",".join(f".pass{i}" for i in passes)
    reset = ";".join(f"--pass{i}:0" for i in passes)
    yield (
        "/* Cancel pending later passes even if the user refocuses mid-scan. */\n"
        f".scanner:has(#prompt:is(:focus,:invalid)) :is({selectors}){{\n"
        f"  transition:none;{reset}\n"
        "}\n@container style(--phase:0){.capture{transition:none}}"
    )
