"""Make the tap-only embed. No font or text input is required for this version."""
from pathlib import Path

source = Path('index.html').read_text()
network = source[source.index('@counter-style'):source.index('</style>')]
controls = source[source.index('<div class="step first">'):source.index('</form>')].split('</div></div></div>\n    </div>')[0]
controls = controls.replace('for="type"', '').replace('<label  class="prediction"', '<label class="prediction"')
# Share the instrument's styles, omitting the page shell and physical keyboard.
design = source[source.index('.instrument{'):source.index('</style>\n</head>')]
design = '\n'.join(line for line in design.splitlines() if not any(word in line for word in
    ('#type', 'style(--len:', 'h1{', '.subtitle{', 'footer', 'header{', 'main{')))
design = design.replace("clamp(116px,16vh,160px)", "105px").replace("100vw - 28px","100vw - 20px")
design = design.replace("Type up to four letters or tap the keys", "Tap a letter to start a word").replace("cursor:text","cursor:default")
design = design.replace('var(--ink)', 'var(--paper-ink)')
# Keep the instrument on light paper. The chart below uses the host's colors.
theme = """
:root{--paper-ink:#18273e;--blue:#264bea;--muted:#536582;--width:min(880px,100vw - 20px)}
*{box-sizing:border-box}
body{margin:0;color:var(--foreground,#18273e);font:15px/1.4 var(--font-sans,system-ui,sans-serif)}
form{width:var(--width);margin:0 auto}
.instrument{color:var(--paper-ink)}
.tools,.pair,.title,.legend,.row{display:flex;align-items:center}
.tools,.pair,.title{justify-content:space-between}
h2{margin:0}
"""
tail = """
.decode{--typed:0}
.pair{gap:5%;margin:20px 0 4px}
.pair h2{font-size:18px}
.pair small,.axis{color:var(--muted-foreground,currentColor)}
.pair small{font-size:12px}
.bar span{background:var(--secondary,#dbe3f2)}
.bar span::before{background:var(--chart-1,#264bea)}
.head input{accent-color:var(--chart-1,#264bea)}
@media(min-width:651px){.pair{display:flex}.bars{height:155px}.bar{flex-basis:31px}.cell{line-height:28px}}
@media(max-width:650px){.pair{display:block}}
"""
html = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'none'; form-action 'none'; base-uri 'none'">
<title>Aftertype · Tap to predict</title><style>
""" + network + theme + design + tail + """</style></head>
<body><form><div class="decode">""" + controls + """</div></div></form></body></html>"""
Path('tap.html').write_text(html)
