# /// script
# requires-python = ">=3.12"
# dependencies = ["fonttools==4.61.1"]
# ///
"""Compile typed input, attention and autoregressive decoding into one HTML page."""

import argparse
from base64 import b64encode
from pathlib import Path

import checkpoint
from build_sentences import PROPER, count_values, suffix_rules
from network_css import network, stylesheet
from story import (
    CONTEXT,
    LIMIT,
    MAX_CHARS,
    PAD,
    PERIOD,
    PROMPT,
    UNKNOWN,
    VOCAB,
    alternate,
    association,
    association_ui,
    depth,
    depth_css,
    depth_ui,
    event_ui,
    events,
    expert_ui,
    experts,
    long,
    lookup,
    memory,
    memory_ui,
    object_ui,
    objects,
    reader,
    role_ui,
    roles,
    sampling,
    spatial,
    spatial_ui,
    wordfont,
)


def css(data, classic):
    deep = "pos0" in data["weights"]
    context = depth.CONTEXT if deep else len(data["weights"]["pos"]["values"])
    extended = context == long.CONTEXT
    stop = 8 if extended else 2 if classic else 4
    typed = {f"{prefix}{i}": "integer" for prefix in ("slot", "c") for i in range(context)}
    typed.update({f"pass{i}": "integer" for i in range(context // 2 + 1)})
    typed.update(
        id="integer",
        turn="integer",
        phase="integer",
        ready="integer",
        periods="integer",
        previous="integer",
    )

    local = set()

    def declare(name, expr, kind="number"):
        # Keep private arithmetic on the step that uses it. Only expose
        # context, attention, UI values and outputs needed by descendants.
        if (
            not classic
            and not name.startswith(("top", "prob", "a", "lo"))
            and name not in {"winner", "state", "draw", "remember"}
        ):
            local.add(name)
        typed[name] = kind
        return f"  --{name}: {expr};"

    rules = [
        ".advance{"
        + "".join(f"--c{i}:var(--old{i + 1});" for i in range(context - 1))
        + f"--c{context - 1}:var(--winner);--previous:var(--periods)}}",
        f".step{{--periods:calc(var(--previous) + 1 - sign(abs(var(--winner) - {PERIOD})))}}",
        "@container style(--periods:"
        + str(stop)
        + "){.advance{content-visibility:hidden;display:inline-block;width:0;height:0}.truncated{display:none}}",
    ]
    if extended and not deep:
        # Resolve each newly unpacked key and value once. Otherwise the
        # 31 shifts retain calc() text and reparse it in every attention sum.
        channels = len(data["weights"]["skip"]["values"][0])
        for key in ("k", "v"):
            for j in range(channels):
                typed[f"{key}{context - 1}_{j}"] = "integer"
        typed["position"] = "integer"
        rules.extend(long.memory(data["weights"]))
    for h in range(4):
        rules.append(f"main:has(#head{h}:checked){{--on{h}:1}}")
    if deep:
        depth_css.network(data["weights"], data["words"], rules, declare, typed, local)
    else:
        if classic:
            rules.extend(suffix_rules(data["tables"], data["weights"], VOCAB))
        else:
            typed["token"] = "integer"
            rules.extend(lookup.suffix_rules(data["tables"], data["weights"], typed, context))
        network(
            data["weights"],
            rules,
            declare,
            choices=3,
            exclude=(PAD, UNKNOWN),
            lookup=None if classic else lookup,
            sampler=None if classic else sampling,
        )
    if not classic:
        sampling.sampler(rules, declare, context - 1)
        for i in range(1, 4):
            rules.append(f"@container style(--locked:{i}){{.step.first{{--winner:var(--top{i})}}}}")
    else:
        for i in range(2, 4):
            rules.append(f"main:has(#rank{i}:checked) .first{{--winner:var(--top{i})}}")
    model = stylesheet(typed, rules, local=local)
    if classic:
        return model
    # Whitespace around + and - is significant in CSS math.
    return model.replace(" * ", "*").replace(" / ", "/").replace(", ", ",").replace(": ", ":")


def build(
    dest,
    *,
    classic=False,
    extended=False,
    deep=False,
    history=False,
    associations=False,
    updates=False,
    routed=False,
    aligned=False,
    replay=False,
    locations=False,
):
    replay = replay or locations
    aligned = aligned or replay
    routed = routed or aligned
    updates = updates or routed
    associations = associations or updates
    history = history or associations
    deep = deep or history
    extended = extended or deep
    context = long.CONTEXT if extended else CONTEXT
    limit = (
        depth.LIMIT
        if deep
        else long.LIMIT
        if extended
        else LIMIT
        if classic
        else sampling.LONG_LIMIT
    )
    if locations:
        data = spatial.load()
    elif replay:
        data = events.load()
    elif aligned:
        data = roles.load()
    elif routed:
        data = experts.load()
    elif updates:
        data = objects.load()
    elif history:
        data = association.load() if associations else memory.load()
    elif deep:
        data = depth.load()
    else:
        data = long.load() if extended else checkpoint.read("story/model.json")
    slots = memory.HISTORY if history else context
    passes, end_passes = reader.wrappers(slots)
    words = data["words"]
    proper = PROPER | depth.NAMES if deep else PROPER
    labels = ["·", ".", "?"] + [w.title() if w in proper else w for w in words[3:]]
    choices = "".join(
        f'<label style="--id:var(--top{i});--chance:var(--prob{i})">'
        f'<input type="radio" id="rank{i}" name="rank" aria-label="Choice {i}"'
        + (" checked" if classic and i == 1 else "")
        + '><span class="choice"><b></b><i></i><em></em></span></label>'
        for i in range(1, 4)
    )
    columns = "".join(f'<span style="--id:var(--c{i})"></span>' for i in range(context))
    heads = []
    for h in range(4):
        cells = "".join(
            f'<span class="cell" style="--a:var(--a{h}{i})"></span>' for i in range(context)
        )
        heads.append(
            f'<label class="head"><span><input type="checkbox" id="head{h}" checked>Head {h + 1}</span>{cells}</label>'
        )
    suffix = '<span class="glyph"></span><span class="truncated" title="Generation limit reached">…</span>'
    # Share the reveal and model element on the longer reader to stay below
    # the HTML parser's nesting limit on the 128th generation step.
    wrapper = (
        '<span class="reveal step">' if history else '<span class="reveal"><span class="step">'
    )
    for _ in range(limit - 1):
        suffix = (
            '<span class="glyph"></span><span class="advance">'
            + wrapper
            + suffix
            + "</span>" * (2 if history else 3)
        )
    count = sum(count_values(x["values"]) for x in data["weights"].values())
    temps = "".join(
        f'<label><input type="radio" id="temp{i}" name="temperature" value="{temp}"'
        + (" checked" if temp == (0.6 if aligned else 0.9) else "")
        + f"><span>{temp or 'Off'}</span></label>"
        for i, temp in enumerate(sampling.TEMPERATURES)
    )
    fields = {
        "PASSES": passes,
        "END_PASSES": end_passes,
        "CONTEXT": context,
        "LAST": context - 1,
        "TITLE": "Stories",
        "HEAD_LABEL": "4 heads",
        "SOURCE_LINK": "",
        "WINDOW": "eight",
        "PASS_COUNT": "four",
        "HELP": "Only the last eight tokens count. A question mark stands for an unfamiliar word.",
        "TOKEN_LABEL": "Next token",
        "ONE_LABEL": "One sentence",
        "TWO_LABEL": "Two sentences",
        "ATTENTION": "<h2>Attention</h2>\n                <p>Switch off a head to see its effect. Dots mark empty slots.</p>",
        "TRAINING": "The model learned from pairs of neighboring sentences",
        "SAMPLING_CSS": "" if classic else Path("story/sampling.css").read_text(),
        "EXTRA_CONTROLS": "",
        "DEFAULT_SEED": sampling.DEFAULT_SEED,
        "PROJECTIONS": "" if classic else lookup.prompt_layers(context),
        "END_PROJECTIONS": "" if classic else "</div>" * (context - 1),
        "GATE": "" if classic else '<div class="gate"><div class="entropy">',
        "END_GATE": "" if classic else "</div></div>",
        "OPENING": "Tim saw a big" if classic else "Once upon a time there was a little",
        "LONG": ""
        if classic
        else '<label><input type="radio" id="long" name="mode"><span>Four sentences</span></label>',
        "SETTINGS": ""
        if classic
        else Path("story/settings.html.in").read_text().replace("{{TEMPS}}", temps),
        "WINDOW_SWITCH": "",
        "NAME_CONTROL": "",
        "CHOICE_TITLE": "<h2>Choose what comes next</h2><p>Pick a word to change the rest of the story.</p>"
        if classic
        else (
            '<div class="select-title"><h2>First prediction</h2><label class="auto">'
            '<input type="radio" name="rank" id="auto" checked><span>Auto</span></label></div>'
            "<p>Model probabilities. Pick a rank to lock it.</p>"
        ),
        "SHUFFLE": ""
        if classic
        else (
            '<label class="roll"><input type="checkbox" id="shuffle" role="button" aria-label="Shuffle">'
            '<svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
            '<path d="M3 6h2c6 0 8 12 14 12h2m-3-3 3 3-3 3M3 18h2c2 0 3.5-1.4 5-3.5M14 9c1.6-2 3-3 5-3h2m-3-3 3 3-3 3"/></svg>Shuffle</label>'
            '<label class="edit" for="prompt">Edit prompt</label>'
        ),
        "EXPLAIN": "The selected rank stays active when you change the opening. Later steps take the highest score and move the context forward by one token."
        if classic
        else (
            "Auto lets the model choose the first token. Selecting a rank overrides that draw until you switch back to Auto. The percentages show the top three model probabilities before sampling. Auto can also pick a word outside those three.</p>"
            "<p>With temperature off, the highest score wins. Otherwise CSS samples words with more than a tenth of the leading probability. Higher temperatures give alternatives more weight. Shuffle changes the seed. The same prompt, settings and seed reproduce a run.</p>"
            "<p>Reduce repeats lowers a word’s score if it last followed the same token. {{CONTEXT_INFO}}"
        ),
        "CONTEXT_INFO": (
            "Context sets how many tokens the model sees at each step. Choose 8 to replace the oldest 24 slots with padding. The faded words in your opening fall outside that window. The model learns a separate score adjustment for each word that appears in context and another for words in the last four positions."
            if extended
            else "The model keeps eight tokens in context, even in four-sentence mode."
        ),
        "STORIES_LINK": '<a href="index.html">Stories</a><strong aria-current="page">Two sentences</strong>'
        if classic
        else '<a href="index.html">Stories</a><strong aria-current="page">Sampling</strong>',
        "MODEL": css(data, classic),
        "READER": "\n".join(
            reader.rules(slots, 32 if classic else 1, recent=context, long_input=locations)
        ),
        "LABELS": " ".join(f'"{w}"' for w in labels),
        "NEXT": " ".join(f'" {w}"' for w in labels[2:]),
        "CAPS": " ".join(f'" {w.title()}"' for w in labels[2:]),
        "PREFIX": "".join(
            f'<span class="seed" style="--id:var(--c{i})"></span>' for i in range(context)
        ),
        "SUFFIX": suffix,
        "COLUMNS": columns,
        "HEADS": "".join(heads),
        "CHOICES": choices,
        "COUNT": f"{count:,}",
        "LIMIT": limit,
        "FONT": b64encode(wordfont.build_font(words, context=slots)).decode("ascii"),
        "PATTERN": PROMPT,
        "MAX_CHARS": MAX_CHARS,
        "WORDS": " · ".join(sorted(labels[3:], key=str.lower)),
    }
    if extended:
        long.customize(fields)
        if deep:
            depth_ui.customize(fields)
            fields["PROJECTIONS"], fields["END_PROJECTIONS"] = depth_css.layers()
            if not history:
                fields["STORIES_LINK"] = (
                    '<a href="index.html">Stories</a><strong aria-current="page">Two blocks</strong>'
                )
    if updates:
        object_ui.customize(fields)
        if routed:
            expert_ui.customize(fields)
            if aligned:
                role_ui.customize(fields)
                if replay:
                    event_ui.customize(fields)
                    if locations:
                        spatial_ui.customize(fields)
                        fields["STORIES_LINK"] += (
                            '<a class="train" href="continual.html">Train</a>'
                            '<a class="webkit-train" href="webkit.html">Train</a>'
                        )
                        fields["SAMPLING_CSS"] += (
                            "nav .webkit-train{display:none}"
                            f"@supports ({alternate.TOUCH}) and (field-sizing:content) and (timeline-scope:--t){{"
                            "nav .train{display:none}nav .webkit-train{display:block}}"
                            "@media(max-width:430px){nav>*{padding-inline:6px}}"
                            "@media(max-width:390px){nav>*{padding-inline:5px}nav{font-size:12px}}"
                        )
            if not locations:
                label = "Events" if replay else "Roles" if aligned else "Experts"
                fields["STORIES_LINK"] = (
                    f'<a href="index.html">Stories</a><strong aria-current="page">{label}</strong>'
                )
                fields["SAMPLING_CSS"] += (
                    "@media(max-width:390px){nav>*{padding-inline:5px}nav{font-size:12px}}"
                )
        else:
            fields["STORIES_LINK"] = (
                '<a href="index.html">Stories</a><strong aria-current="page">Objects</strong>'
            )
            fields["SAMPLING_CSS"] += (
                "@media(max-width:390px){nav>*{padding-inline:5px}nav{font-size:12px}}"
            )
    elif associations:
        association_ui.customize(fields)
        fields["STORIES_LINK"] = (
            '<a href="index.html">Stories</a><strong aria-current="page">Associations</strong>'
        )
        fields["SAMPLING_CSS"] += (
            "@media(max-width:390px){nav>*{padding-inline:5px}nav{font-size:12px}}"
        )
    elif history:
        memory_ui.customize(fields)
        fields["STORIES_LINK"] = (
            '<a href="index.html">Stories</a><strong aria-current="page">Memory</strong>'
        )
        fields["SAMPLING_CSS"] += "@media(max-width:360px){nav>*{padding-inline:6px}}"
    page = Path("story/page.html.in").read_text()
    for key, value in fields.items():
        page = page.replace("{{" + key + "}}", str(value))
    if updates:
        presets = role_ui.PRESETS if aligned else None
        if replay:
            presets = spatial_ui.PRESETS if locations else event_ui.PRESETS
        page = alternate.install(page, words, presets, long_input=locations)
    if "{{" in page:
        raise ValueError("Missing template value")
    dest.write_text(page)
    print(f"Wrote {dest} ({dest.stat().st_size:,} bytes)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write the selected page here")
    version = parser.add_mutually_exclusive_group()
    version.add_argument(
        "--memory", action="store_true", help="Only build the story memory experiment"
    )
    version.add_argument(
        "--deep", action="store_true", help="Only build the earlier two-block model"
    )
    version.add_argument(
        "--long", action="store_true", help="Only build the earlier 32-token model"
    )
    version.add_argument("--sample", action="store_true", help="Only build the eight-token sampler")
    version.add_argument(
        "--associations", action="store_true", help="Build the association experiment"
    )
    version.add_argument(
        "--objects", action="store_true", help="Build the object memory experiment"
    )
    version.add_argument("--experts", action="store_true", help="Build the mixture of experts")
    version.add_argument("--spatial", action="store_true", help="Build the location graph")
    version.add_argument("--events", action="store_true", help="Build the event history reader")
    version.add_argument("--roles", action="store_true", help="Build the actor and place reader")
    args = parser.parse_args()
    if args.events:
        build(args.out or Path("events.html"), replay=True)
    elif args.roles:
        build(args.out or Path("roles.html"), aligned=True)
    elif args.experts:
        build(args.out or Path("experts.html"), routed=True)
    elif args.objects:
        build(args.out or Path("objects.html"), updates=True)
    elif args.associations:
        build(args.out or Path("associations.html"), associations=True)
    elif args.memory:
        build(args.out or Path("memory.html"), history=True)
    elif args.deep:
        build(args.out or Path("deep.html"), deep=True)
    elif args.long:
        build(args.out or Path("long.html"), extended=True)
    elif args.sample:
        build(args.out or Path("sampling.html"))
    else:
        build(args.out or Path("index.html"), locations=True)
        if not (args.spatial or args.out):
            build(Path("events.html"), replay=True)
            build(Path("roles.html"), aligned=True)
            build(Path("experts.html"), routed=True)
            build(Path("objects.html"), updates=True)
            build(Path("associations.html"), associations=True)
            build(Path("memory.html"), history=True)
            build(Path("deep.html"), deep=True)
            build(Path("sampling.html"))
            build(Path("stories.html"), classic=True)
            build(Path("long.html"), extended=True)
