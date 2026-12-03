"""Render the demo screen: a request's marks over the poster, and two editors' results with their checks."""

import json
from html import escape

from .episode import get_layer
from .scene import render_svg

PEN = "#2457d6"
MISS = "#d43d3d"
OK = "#1f8a4c"
INK = "#1d1f24"
MUTED = "#5b6270"
LINE = "#d9dce3"
FONT = "Geist, 'Helvetica Neue', Arial, sans-serif"
MONO = "'Geist Mono', Menlo, monospace"


def _poster(scene: dict) -> str:
    """The renderer's own SVG without its outer element, so it can sit in a group."""
    body = render_svg(scene).split("\n")
    return "\n".join(body[1:-1])


def _arrow(start, end, color, extra=0) -> str:
    (x1, y1), (x2, y2) = start, end
    length = max(1.0, ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5)
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    left = (x2 - 11 * ux + 6 * uy, y2 - 11 * uy - 6 * ux)
    right = (x2 - 11 * ux - 6 * uy, y2 - 11 * uy + 6 * ux)
    return (
        f'<line x1="{x1}" y1="{y1}" x2="{x2 - 8 * ux:.1f}" y2="{y2 - 8 * uy:.1f}" stroke="{color}" stroke-width="{5 + extra}" '
        f'stroke-linecap="round"/><polygon points="{x2},{y2} {left[0]:.1f},{left[1]:.1f} {right[0]:.1f},{right[1]:.1f}" '
        f'fill="{color}" stroke="{color}" stroke-width="{extra}"/><circle cx="{x1}" cy="{y1}" r="{5 + extra / 2}" fill="{color}"/>'
    )


def render_marks(sketch: list[dict], color: str = PEN) -> str:
    """Arrows, circles and crosses in poster coordinates over a white halo, each with its id in a tag."""
    halo = _render_marks(sketch, "#ffffff", 6)
    return f'<g opacity="0.9">{halo}</g>' + _render_marks(sketch, color, 0)


def _render_marks(sketch: list[dict], color: str, extra: int) -> str:
    parts = []
    for mark in sketch:
        if mark["type"] == "arrow":
            parts.append(_arrow(mark["start"], mark["end"], color, extra))
            tag_x, tag_y = mark["start"]
        elif mark["type"] == "circle":
            (cx, cy), r = mark["center"], mark["radius"]
            parts.append(
                f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{color}" stroke-width="{5 + extra}" '
                'stroke-dasharray="14 8"/>'
            )
            tag_x, tag_y = cx + r * 0.7, cy - r * 0.7
        else:
            (cx, cy), r = mark["center"], mark["radius"]
            parts.append(
                f'<path d="M{cx - r} {cy - r}L{cx + r} {cy + r}M{cx + r} {cy - r}L{cx - r} {cy + r}" '
                f'stroke="{color}" stroke-width="{6 + extra}" stroke-linecap="round"/>'
            )
            tag_x, tag_y = cx + r, cy - r
        if "id" in mark and not extra:
            parts.append(
                f'<g transform="translate({tag_x:.0f},{tag_y:.0f})"><rect x="-4" y="-34" width="46" height="30" rx="15" '
                f'fill="{color}"/><text x="19" y="-13" font-family="{FONT}" font-size="20" font-weight="700" '
                f'fill="#fff" text-anchor="middle">{escape(mark["id"])}</text></g>'
            )
    return "".join(parts)


def _outline(layer: dict, color: str, label: str) -> str:
    x, y, w, h = layer["x"] - 6, layer["y"] - 6, layer["width"] + 12, layer["height"] + 12
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="none" stroke="{color}" stroke-width="5" '
        f'stroke-dasharray="12 7" rx="8"/><rect x="{x}" y="{y + h + 4}" width="{12 * len(label) + 20}" height="32" '
        f'rx="6" fill="{color}"/><text x="{x + 10}" y="{y + h + 27}" font-family="{FONT}" font-size="20" '
        f'font-weight="600" fill="#fff">{escape(label)}</text>'
    )


def _text(x, y, text, size=15, weight=400, color=INK, family=FONT, anchor="start") -> str:
    return (
        f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" font-weight="{weight}" fill="{color}" '
        f'text-anchor="{anchor}">{escape(text)}</text>'
    )


def _wrap(text: str, limit: int) -> list[str]:
    lines, current = [], ""
    for word in text.split(" "):
        if current and len(current) + 1 + len(word) > limit:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    return [*lines, current] if current else lines


def _check(x, y, label, passed) -> str:
    if passed is None:
        return (
            f'<rect x="{x}" y="{y - 17}" width="{8.2 * len(label) + 20}" height="25" rx="12.5" fill="#eef0f4" '
            f'stroke="{LINE}"/>' + _text(x + 10, y + 1, label, 13, 600, MUTED)
        )
    color = OK if passed else MISS
    mark = "✓" if passed else "✗"
    return (
        f'<rect x="{x}" y="{y - 17}" width="{8.2 * len(label) + 34}" height="25" rx="12.5" fill="{color}" '
        f'fill-opacity="0.12" stroke="{color}"/>' + _text(x + 10, y + 1, f"{mark} {label}", 13, 600, color)
    )


def _panel(x, y, title, subtitle, scene, trace, checks, highlight="", note="") -> str:
    width, scale = 330, 0.6
    out = [
        f'<rect x="{x}" y="{y}" width="{width}" height="650" rx="12" fill="#fff" stroke="{LINE}"/>',
        _text(x + 18, y + 30, title, 17, 700),
        _text(x + 18, y + 51, subtitle, 13, 400, MUTED),
        f'<g transform="translate({x + 11},{y + 66}) scale({scale})"><rect width="512" height="512" fill="#fff"/>'
        f"{_poster(scene)}{highlight}</g>",
    ]
    top = y + 66 + 512 * scale + 24
    out.append(_text(x + 18, top, "Tool calls", 12, 700, MUTED))
    wrapped = [(part, number > 0) for line in trace for number, part in enumerate(_wrap(line, 38))]
    for index, (line, continued) in enumerate(wrapped):
        out.append(_text(x + 18 + (14 if continued else 0), top + 20 + 17 * index, line, 12, 400, INK, MONO))
    row = top + 20 + 17 * len(wrapped) + 14
    for index, (label, passed) in enumerate(checks):
        out.append(_check(x + 18, row + 31 * index, label, passed))
    for index, line in enumerate(_wrap(note, 52)):
        out.append(_text(x + 18, y + 622 + 15 * index, line, 11.5, 400, MUTED))
    return "".join(out)


def _trace(messages: list[dict]) -> list[str]:
    """The first request's tool calls and reply, one line each."""
    lines = []
    results = {m.get("tool_call_id"): m["content"] for m in messages if m["role"] == "tool"}
    for message in messages[2:]:
        if message["role"] == "user":
            break
        if message["role"] != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            name = call["function"]["name"]
            arguments = json.loads(call["function"]["arguments"] or "{}")
            if name == "apply_patches" and isinstance(arguments, dict) and isinstance(arguments.get("ops"), list):
                ops = ", ".join(f"{op.get('id')} {op.get('op')}" for op in arguments["ops"])
                line = f"apply_patches({ops})"
            elif name == "apply_patches":
                line = "apply_patches([…] not wrapped in ops)"
            elif name == "apply_patch" and isinstance(arguments, dict):
                line = f"apply_patch({arguments.get('id')} {arguments.get('op')})"
            else:
                line = f"{name}()"
            if '"error"' in results.get(call["id"], ""):
                line += " refused"
            lines.append(line)
        if not message.get("tool_calls"):
            lines.append("reply: " + (message.get("content") or "").strip().split(".")[0][:34] + "…")
    return lines


def render_demo(episode: dict, base: dict, target: dict, base_messages: list, target_messages: list) -> str:
    """The demo's first request: the marked poster, then the base and target results with their checks."""
    request = episode["requests"][0]
    patches = episode["edits"][0]
    width, height = 1100, 750
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="#f4f5f8"/>',
        _text(28, 40, "Sketch-guided poster revisions", 22, 700),
        _text(
            28,
            64,
            "Mock-up of the demo screen, drawn from a real held-out run: episode " + episode["id"],
            13,
            400,
            MUTED,
        ),
        f'<rect x="20" y="80" width="370" height="650" rx="12" fill="#fff" stroke="{LINE}"/>',
        _text(38, 110, "Request", 17, 700),
        _text(38, 131, "Marks over the original poster", 13, 400, MUTED),
        f'<g transform="translate(31,146) scale(0.68)"><rect width="512" height="512" fill="#fff"/>'
        f"{_poster(episode['scene'])}{render_marks(request['sketch'])}</g>",
    ]
    key = []
    for mark in request["sketch"]:
        if mark["type"] == "arrow":
            dx, dy = (end - start for start, end in zip(mark["start"], mark["end"], strict=True))
            key.append(f"{mark.get('id', '')} arrow: move ({dx:+d}, {dy:+d}) px")
        elif mark["type"] == "circle":
            key.append(f"{mark.get('id', '')} circle: shrink to 75%")
        else:
            key.append(f"{mark.get('id', '')} cross: remove")
    for index, line in enumerate(key):
        out.append(_text(38, 512 + 17 * index, line, 12.5, 600, PEN, MONO))
    lines = _wrap(request["instruction"], 40)
    first = 512 + 17 * len(key) + 14
    for index, line in enumerate(lines):
        out.append(_text(38, first + 19 * index, line, 13, 500, INK, MONO))
    button = first + 19 * len(lines) + 6
    out.append(f'<rect x="38" y="{button - 2}" width="64" height="28" rx="7" fill="{PEN}"/>')
    out.append(_text(70, button + 17, "Run", 14, 700, "#fff", anchor="middle"))

    def checks(result):
        done = sum(get_layer(result, p["id"]) == get_layer(target, p["id"]) for p in patches)
        targets = {p["id"] for p in patches}
        clean = [layer for layer in result["layers"] if layer["id"] not in targets] == [
            layer for layer in episode["scene"]["layers"] if layer["id"] not in targets
        ]
        return done, clean

    done, clean = checks(base)
    verbs = {"move": "moved", "resize": "shrunk", "remove": "removed"}

    def outcome(patch):
        before = get_layer(episode["scene"], patch["id"])
        if get_layer(base, patch["id"]) == before:
            return f"{patch['id']}: {patch['op']} skipped"
        return f"{patch['id']}: wrong {patch['op']}"

    highlight = "".join(
        _outline(get_layer(base, p["id"]) or get_layer(episode["scene"], p["id"]), MISS, outcome(p))
        for p in patches
        if get_layer(base, p["id"]) != get_layer(target, p["id"])
    )
    target_marks = "".join(
        _outline(get_layer(target, p["id"]) or get_layer(episode["scene"], p["id"]), OK, f"{p['id']} {verbs[p['op']]}")
        for p in patches
    )
    base_calls = sum(len(m.get("tool_calls") or []) for m in _first_turn(base_messages))
    target_calls = sum(len(m.get("tool_calls") or []) for m in _first_turn(target_messages))
    out.append(
        _panel(
            405,
            80,
            "Base Qwen3-4B",
            "prompted, 4-bit, recorded run",
            base,
            _trace(base_messages),
            [
                (f"requested edits {done}/{len(patches)}", done == len(patches)),
                ("unrelated layers unchanged", clean),
                (f"{base_calls} tool calls", None),
            ],
            highlight,
        )
    )
    tdone, tclean = checks(target)
    out.append(
        _panel(
            750,
            80,
            "Our adapter",
            "target result until SFT runs",
            target,
            _trace(target_messages),
            [
                (f"requested edits {tdone}/{len(patches)}", tdone == len(patches)),
                ("unrelated layers unchanged", tclean),
                (f"{target_calls} tool calls", None),
            ],
            target_marks,
            note="Shown: the reference result. The adapter's own output replaces it after training.",
        )
    )
    out.append("</svg>")
    return "\n".join(out)


def _first_turn(messages: list[dict]) -> list[dict]:
    turn = []
    for message in messages[2:]:
        if message["role"] == "user":
            break
        turn.append(message)
    return turn
