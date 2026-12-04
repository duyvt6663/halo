"""The demo screen for one sketch request: the request, the base model's result and another result, with checks."""

import base64
import io
import json
from html import escape

from PIL import ImageDraw, ImageFont

from .crello import compose
from .tasks import apply_ops, get_layer, grade

FONT = "Geist, 'Helvetica Neue', Arial, sans-serif"
MONO = "'Geist Mono', Menlo, monospace"
INK, MUTED, LINE, PEN = "#1d1f24", "#5b6270", "#d9dce3", "#2457d6"
RED, ORANGE, GREEN = (212, 61, 61), (230, 140, 20), (31, 138, 76)


def _jpeg(image, width: int) -> tuple[str, int]:
    height = round(image.height * width / image.width)
    buffer = io.BytesIO()
    image.convert("RGB").resize((width * 2, height * 2)).save(buffer, format="JPEG", quality=85)
    return base64.b64encode(buffer.getvalue()).decode(), height


def _outline(image, layer: dict, color, label: str):
    draw = ImageDraw.Draw(image)
    x0, y0, x1, y1 = layer["x"] - 4, layer["y"] - 4, layer["x"] + layer["width"] + 4, layer["y"] + layer["height"] + 4
    for offset in range(0, max(1, x1 - x0), 14):
        draw.line([(x0 + offset, y0), (min(x1, x0 + offset + 8), y0)], fill=color, width=4)
        draw.line([(x0 + offset, y1), (min(x1, x0 + offset + 8), y1)], fill=color, width=4)
    for offset in range(0, max(1, y1 - y0), 14):
        draw.line([(x0, y0 + offset), (x0, min(y1, y0 + offset + 8))], fill=color, width=4)
        draw.line([(x1, y0 + offset), (x1, min(y1, y0 + offset + 8))], fill=color, width=4)
    font = ImageFont.load_default(size=17)
    width = draw.textlength(label, font=font) + 14
    draw.rectangle([x0, y1 + 3, x0 + width, y1 + 27], fill=color)
    draw.text((x0 + 7, y1 + 5), label, fill=(255, 255, 255), font=font)


def marked_result(episode: dict, scene: dict | None, good: bool) -> tuple:
    """The re-rendered design with each gesture's outcome outlined; returns the image and the check results."""
    shown = scene or episode["scene"]
    image = compose(shown).convert("RGB")
    expected = apply_ops(episode["scene"], episode["edits"])
    result = grade(episode, scene)
    targets = set()
    for op, ok in zip(episode["edits"], result["edits"], strict=True):
        ids = [op["id"]] + ([op["with"]] if "with" in op else [])
        targets |= set(ids)
        for layer_id in ids:
            now = get_layer(shown, layer_id) or get_layer(episode["scene"], layer_id)
            before = get_layer(episode["scene"], layer_id)
            if ok:
                if good:
                    _outline(image, get_layer(expected, layer_id) or before, GREEN, f"{op['op']} done")
            else:
                label = f"{op['op']} skipped" if get_layer(shown, layer_id) == before else f"wrong {op['op']}"
                _outline(image, now, RED, label)
    if scene is not None:
        for layer in episode["scene"]["layers"]:
            if layer["id"] not in targets and get_layer(scene, layer["id"]) != layer:
                _outline(image, get_layer(scene, layer["id"]) or layer, ORANGE, "not asked")
    return image, result


def _trace(messages: list[dict]) -> list[str]:
    lines = []
    for message in messages:
        if message["role"] != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            args = call["function"]["arguments"]
            try:
                parsed = json.loads(args)
                if call["function"]["name"] == "apply_patches":
                    args = ", ".join(f"{o.get('op')} {o.get('id')}" for o in parsed.get("ops", []))
            except (json.JSONDecodeError, AttributeError):
                args = "unreadable"
            lines.append(f"{call['function']['name']}({args if args != '{}' else ''})")
        if not message.get("tool_calls") and message.get("content"):
            lines.append("reply: " + message["content"].strip()[:40] + "…")
    return lines


def _text(x, y, text, size=13, weight=400, color=INK, family=FONT):
    return f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" font-weight="{weight}" fill="{color}">{escape(text)}</text>'


def _chip(x, y, label, passed):
    if passed is None:
        color, mark, fill = MUTED, "", "#eef0f4"
    else:
        color, mark, fill = ("#1f8a4c", "✓ ", "#e6f3ec") if passed else ("#d43d3d", "✗ ", "#fbeaea")
    width = 7.4 * (len(label) + len(mark)) + 20
    return (
        f'<rect x="{x}" y="{y - 16}" width="{width:.0f}" height="23" rx="11.5" fill="{fill}" stroke="{color}"/>'
        + _text(x + 10, y, mark + label, 12.5, 600, color)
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


def render_demo(
    episode: dict,
    base: tuple,
    other: tuple,
    other_title: str,
    other_note: str,
    note: str,
    base_title: str = "Base Qwen3-VL-4B",
) -> str:
    """base and other are (scene or None, messages, calls)."""
    panel_w, image_w = 360, 330
    request_img, h = _jpeg(episode["image"], image_w)
    panels = [("Request", "Freehand marks over a held-out design", request_img, None, [], None)]
    for title, sub, (scene, messages, calls), good in (
        (base_title, "prompted, recorded run", base, False),
        (other_title, other_note, other, True),
    ):
        image, result = marked_result(episode, scene, good)
        data, _ = _jpeg(image, image_w)
        done = sum(result["edits"])
        checks = [
            (f"gestures done {done}/{len(result['edits'])}", done == len(result["edits"])),
            ("unrelated layers unchanged", result["unrelated_unchanged"]),
            (f"{calls} tool calls", None),
        ]
        panels.append((title, sub, data, checks, _trace(messages), result["success"]))
    top = 92
    body_h = h + 260
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{16 + 3 * (panel_w + 16)}" height="{top + body_h + 24}">',
        '<rect width="100%" height="100%" fill="#f4f5f8"/>',
        _text(24, 38, "Sketch on a design, get exact layer edits", 21, 700),
        _text(24, 62, note, 12.5, 400, MUTED),
    ]
    for index, (title, sub, data, checks, trace, _) in enumerate(panels):
        x = 16 + index * (panel_w + 16)
        out.append(
            f'<rect x="{x}" y="{top - 14}" width="{panel_w}" height="{body_h}" rx="12" fill="#fff" stroke="{LINE}"/>'
        )
        out.append(_text(x + 16, top + 12, title, 16, 700))
        out.append(_text(x + 16, top + 31, sub, 12, 400, MUTED))
        out.append(
            f'<image x="{x + 15}" y="{top + 44}" width="{image_w}" height="{h}" href="data:image/jpeg;base64,{data}"/>'
        )
        y = top + 44 + h + 24
        if checks is None:
            for line in _wrap(episode["instruction"], 44):
                out.append(_text(x + 16, y, line, 13, 500, INK, MONO))
                y += 18
            out.append(_text(x + 16, y + 10, "What the strokes ask for (not shown to the model):", 11.5, 600, MUTED))
            y += 14
            for gesture in episode.get("gestures", []):
                out.append(_text(x + 16, y + 12, "• " + gesture[:52], 11.5, 400, PEN))
                y += 16
            continue
        out.append(_text(x + 16, y, "Tool calls", 11.5, 700, MUTED))
        for part in [piece for entry in trace for piece in _wrap(entry, 44)][:6]:
            y += 16
            out.append(_text(x + 16, y, part, 11, 400, INK, MONO))
        y += 26
        for label, passed in checks:
            out.append(_chip(x + 16, y, label, passed))
            y += 29
    out.append("</svg>")
    return "\n".join(out)
