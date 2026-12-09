"""The demo screen for one sketch request: the request, the base model's result and another result, with checks."""

import base64
import io
import json
import math
from copy import deepcopy
from html import escape

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from . import markup
from .crello import compose
from .markup import FONTS, _font  # noqa: F401 - FONTS re-exported for callers of showcase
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


STYLE_FIELDS = ("text", "color", "bold", "italic", "caps", "align")


def _restyled(layer: dict) -> bytes:
    """A text layer drawn again from its fields, so a changed text, colour or style shows in the picture. Only for
    this demo screen: the model never sees it, and the stand-in typeface is not the design's."""
    text = layer.get("text") or ""
    text = text.upper() if layer.get("caps") else text
    lines = text.split("\n") or [""]
    width, height = max(1, layer["width"]), max(1, layer["height"])
    size = max(8, int(height / max(1, len(lines)) * 0.8))
    while size > 8:
        font = _font(bool(layer.get("bold")), bool(layer.get("italic")), size)
        if max(font.getlength(line) for line in lines) <= width:
            break
        size -= 2
    font = _font(bool(layer.get("bold")), bool(layer.get("italic")), size)
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    step = height / len(lines)
    anchor, x = {"left": ("lm", 0), "right": ("rm", width)}.get(layer.get("align") or "center", ("mm", width / 2))
    for index, line in enumerate(lines):
        draw.text((x, step * (index + 0.5)), line, fill=layer.get("color") or "#000000", font=font, anchor=anchor)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _recoloured(layer: dict) -> bytes:
    """A graphic's own picture filled with its new colour, keeping its shape (the alpha channel). A colour edit sets
    every fill of the graphic to the one colour (markup.apply_ops), so a flat fill is that result. Only for pictures
    people look at; the model never sees it."""
    art = Image.open(io.BytesIO(layer["image"])).convert("RGBA")
    flat = Image.new("RGBA", art.size, layer["colors"][0])
    flat.putalpha(art.getchannel("A"))
    buffer = io.BytesIO()
    flat.save(buffer, format="PNG")
    return buffer.getvalue()


SLANT = 0.21  # horizontal shift per pixel of height for italic: about 12 degrees, a common italic angle
RESTYLE_KEEPS_FONT = ("color", "bold", "italic", "align")  # changes drawn on the layer's own picture


def _bands(height: int, lines: int) -> list[tuple[int, int]]:
    return [(round(height * i / lines), round(height * (i + 1) / lines)) for i in range(lines)]


def _place(band: Image.Image, width: int, align: str | None, margin: int | None = None) -> Image.Image:
    """band's ink set left, centred or right (None: centred where it was) on a clear row width wide, scaled down
    when wider."""
    box = band.getchannel("A").getbbox()
    row = Image.new("RGBA", (width, band.height), (0, 0, 0, 0))
    if box is None:
        return row
    ink = band.crop((box[0], 0, box[2], band.height))
    if ink.width > width:
        ink = ink.resize((width, band.height), Image.LANCZOS)
    margin = max(0, min(box[0], band.width - box[2]) if margin is None else margin)
    x = {"left": margin, "right": width - margin - ink.width}.get(align or "")
    if x is None:
        x = round((box[0] + box[2]) / 2 - ink.width / 2) if align is None else (width - ink.width) // 2
    row.paste(ink, (max(0, min(width - ink.width, x)), 0), ink)
    return row


def _transformed(old: dict, layer: dict) -> bytes:
    """A text layer's own picture with its new colour, weight, slant and alignment, so the design's typeface stays
    (human-marks-4 p4-20: "London" in a script face came out in the stand-in sans). Italic shears each line about its
    middle by SLANT, bold thickens the strokes and not bold thins them (a 3 px or wider max or min filter on the ink),
    a colour fills the ink, and an alignment moves each line's ink to that side."""
    art = Image.open(io.BytesIO(old["image"])).convert("RGBA")
    width, height = art.size
    bands = _bands(height, max(1, int(layer.get("lines") or 1)))
    if bool(layer.get("italic")) != bool(old.get("italic")):
        slant = SLANT if layer.get("italic") else -SLANT
        out = Image.new("RGBA", art.size, (0, 0, 0, 0))
        for y0, y1 in bands:
            pad = math.ceil(abs(slant) * (y1 - y0) / 2)
            wide = Image.new("RGBA", (width + 2 * pad, y1 - y0), (0, 0, 0, 0))
            wide.paste(art.crop((0, y0, width, y1)), (pad, 0))
            sheared = wide.transform(
                wide.size, Image.AFFINE, (1, slant, -slant * (y1 - y0) / 2, 0, 1, 0), Image.BICUBIC
            )
            out.paste(_place(sheared, width, None), (0, y0))
        art = out
    if bool(layer.get("bold")) != bool(old.get("bold")) or layer.get("color") != old.get("color"):
        alpha = art.getchannel("A")
        if bool(layer.get("bold")) != bool(old.get("bold")):
            size = max(3, 2 * round(height / len(bands) * 0.03) + 1)
            alpha = alpha.filter(ImageFilter.MaxFilter(size) if layer.get("bold") else ImageFilter.MinFilter(size))
        art = Image.new("RGBA", art.size, layer.get("color") or "#000000")
        art.putalpha(alpha)
    if layer.get("align") != old.get("align"):
        out = Image.new("RGBA", art.size, (0, 0, 0, 0))
        boxes = [art.crop((0, y0, width, y1)).getchannel("A").getbbox() for y0, y1 in bands]
        margin = min((min(b[0], width - b[2]) for b in boxes if b), default=0)
        for y0, y1 in bands:
            out.paste(_place(art.crop((0, y0, width, y1)), width, layer.get("align"), margin), (0, y0))
        art = out
    buffer = io.BytesIO()
    art.save(buffer, format="PNG")
    return buffer.getvalue()


def _shown(original: dict, scene: dict) -> dict:
    """The scene with every changed text layer drawn again and every graphic whose colour changed filled with its new
    colour. A change of colour, weight, slant or alignment is made on the layer's own picture (_transformed), so the
    typeface stays; new words or capitals need the text drawn again in a stand-in face (_restyled). Graphics are
    pasted from their own pictures, so without this a recoloured graphic looked unchanged (human-marks-4 p4-08)."""
    before = {layer["id"]: layer for layer in original["layers"]}
    scene = deepcopy(scene)
    for layer in scene["layers"]:
        old = before.get(layer["id"])
        if not old:
            continue
        changed = {k for k in STYLE_FIELDS if layer.get(k) != old.get(k)}
        if layer.get("kind") == "text" and changed:
            keeps = changed <= set(RESTYLE_KEEPS_FONT) and layer.get("image") == old.get("image")
            layer["image"] = _transformed(old, layer) if keeps else _restyled(layer)
        elif layer.get("kind") != "text" and layer.get("colors") and layer.get("colors") != old.get("colors"):
            layer["image"] = _recoloured(layer)
    return scene


def marked_result(episode: dict, scene: dict | None, good: bool) -> tuple:
    """The re-rendered design with each gesture's outcome outlined; returns the image and the check results."""
    shown = scene or episode["scene"]
    image = compose(_shown(episode["scene"], shown) if scene else shown).convert("RGB")
    apply = markup.apply_ops if episode.get("api", 1) == 2 else apply_ops
    expected = apply(episode["scene"], episode["edits"])
    result = grade(episode, scene)
    original = {layer["id"] for layer in episode["scene"]["layers"]}
    added = iter([layer["id"] for layer in expected["layers"] if layer["id"] not in original])  # add_text, in order
    targets = set()
    for op, ok in zip(episode["edits"], result["edits"], strict=True):
        ids = [next(added, "")] if op["op"] == "add_text" else [op["id"]] + ([op["with"]] if "with" in op else [])
        targets |= set(ids)
        for layer_id in ids:
            before = get_layer(episode["scene"], layer_id)
            now = get_layer(shown, layer_id) or before or get_layer(expected, layer_id)
            if now is None:
                continue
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
        for layer in scene["layers"]:
            if layer["id"] not in original and layer["id"] not in targets:
                _outline(image, layer, ORANGE, "not asked")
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
                    args = ", ".join(
                        f"{o.get('op')} {o.get('id') or o.get('text', '')[:14]}" for o in parsed.get("ops", [])
                    )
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
