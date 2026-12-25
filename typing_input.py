"""A pair of native four-letter inputs with separately measurable widths."""


def _field(name, description, focus=False):
    return (
        f'<input id="{name}" type="text" maxlength="4" placeholder="" aria-label="{description}" '
        'pattern="[a-zA-Z]{0,4}" spellcheck="false" autocapitalize="off" '
        'autocorrect="off" autocomplete="off"' + (" autofocus" if focus else "") + ">"
    )


# Each rail shrinks to the width of its text field. Inline-size containment
# keeps the visible application and the inner rail out of that measurement.
OPEN = (
    '<div class="rail"><input type="submit" disabled hidden>'
    + _field("type", "First four letters. Press Tab for four more.", True)
    + '<div class="measure"><div class="rail second">'
    + _field("type2", "Next four letters. Press Shift Tab to return.")
    + '<div class="measure">'
)
CLOSE = "</div></div></div></div>"
LABELS = (
    '<div class="chunks">'
    '<label for="type">First four<b aria-hidden="true"></b></label>'
    '<label for="type2">Next four<b aria-hidden="true"></b></label>'
    "</div>"
)

# Registered integer properties resolve cqi in the *current* container before
# inheritance. Otherwise both readings would use the innermost container.
STYLE = """
.rail{width:max-content;min-width:1px}
.rail>input[type=text],.rail.second,.measure>.decode{font:64px/1 Meter}
.rail>input[type=text]{font-feature-settings:"ccmp" 1;letter-spacing:0;display:block;appearance:none;field-sizing:content;height:1px;min-width:0;border:0;padding:0;margin:0;opacity:0;pointer-events:none}
.measure{container-type:inline-size;width:100%}
/* 1ch follows the font's actual scale even at fractional page zoom.
   Empty fields can still reserve a pixel for the caret. Leave those IDs at zero. */
#type:not(:placeholder-shown)+.measure>.rail.second{--typed:round(nearest,100cqi / 1ch * 729,1)}
#type2:not(:placeholder-shown)+.measure>.decode{--typed2:round(nearest,100cqi / 1ch * 729,1)}
.chunks{display:flex;justify-content:center;align-items:center;min-height:34px;gap:8px;margin-top:12px}
.chunks label{cursor:text;display:flex;align-items:center;gap:8px;font-size:13px;color:var(--muted);border:1px solid var(--line);padding:6px 10px;border-radius:7px;line-height:20px}
.chunks b{font:600 15px/20px ui-monospace,monospace;letter-spacing:1px;color:var(--ink)}
.chunks label[for=type] b::before{counter-reset:a var(--letter0) b var(--letter1) c var(--letter2) d var(--letter3)}
.chunks label[for=type2] b::before{counter-reset:a var(--letter4) b var(--letter5) c var(--letter6) d var(--letter7)}
.chunks b::before{content:counter(a,axis) counter(b,axis) counter(c,axis) counter(d,axis)}
.chunks label:hover{border-color:var(--muted)}
#type:focus+.measure .chunks [for=type],#type2:focus+.measure .chunks [for=type2]{border-color:var(--blue);color:var(--blue);box-shadow:0 0 0 1px var(--blue)}
#type:invalid+.measure .chunks [for=type],#type2:invalid+.measure .chunks [for=type2]{border-color:#ae3040;box-shadow:0 0 0 1px #ae3040}
#type:invalid+.measure .chunks [for=type] b::before,#type2:invalid+.measure .chunks [for=type2] b::before{content:"a–z"}
form:has(.key :checked) :is(#type,#type2){visibility:hidden}
form:has(.key :checked) .chunks label{display:none}
form:has(.key :checked) .chunks::after{content:"Undo all taps to type again";color:var(--muted);font-size:13px}
form:has(#type:focus) .hint::after{content:"Type four letters, then press Tab for more"}
form:has(#type2:focus) .hint::after{content:"Type up to four more letters or tap a key"}
form:not(:has(.key :checked,#type:focus,#type2:focus)) .hint::after{content:"Choose a field to type, or tap a key"}
@container style(--len1:4){form:has(#type:focus) .hint::after{content:"Press Tab for four more letters or tap a key" !important}}
@container style(--len2:4){form:has(#type2:focus) .hint::after{content:"Tap the keys to continue or use Backspace to edit" !important}}
form:has(input[type=text]:invalid) .hint::after{content:"Edit the highlighted field or reset" !important}
form:has(input[type=text]:invalid) .prediction{font-size:24px;letter-spacing:-.5px;align-items:center;padding:0}
form:has(input[type=text]:invalid) .prediction>*{display:none}
form:has(input[type=text]:invalid) .prediction::before{content:"Use only letters a–z"}
form:has(input[type=text]:invalid) :is(.pair,.deck){visibility:hidden}
@media(max-width:440px){.chunks label{font-size:12px;padding:5px 7px;gap:5px}.chunks b{font-size:14px;letter-spacing:0}}
"""
