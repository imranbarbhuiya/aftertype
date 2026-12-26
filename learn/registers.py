"""Feed numbers from descendants back into a stylesheet via view timelines."""

from network_css import prop


def timelines(sheet, fields):
    """Map (register name, range) to signed coordinates in a clipped scrollport.

    Each zero-height marker is driven by --saved<key> on a descendant.
    Its timeline animates --<key> on .memory. No scrolling is required.
    """
    names, animations, markers = [], [], []
    for key, extent in fields:
        cell = "saved" + key
        names.append("--t" + key)
        animations.append(f"read{key} 1s linear both")
        sheet.rules.append(
            f"@keyframes read{key}{{from{{--{key}:-{extent}}}to{{--{key}:{extent}}}}}"
        )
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
    return (
        '<div class="markers" aria-hidden="true"><div class="track">'
        + "".join(markers)
        + "</div></div>"
    )
