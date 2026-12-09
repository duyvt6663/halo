"""Generator v4 and tool API 2: text, colour and type-style edits, each drawn the many ways people mark them up.

API 2 keeps API 1's move, resize, remove and swap and adds four edits on rich designs (crello.iter_designs(rich=True)):
text (the whole new text of a text layer), add_text (a new text layer centred at x, y), color (a text layer's colour,
or every fill of a graphic) and style (bold, italic, align, case). Every gesture still stands for an exact edit, and
one edit has several drawings, so a model learns what a mark means rather than one picture of it:

- delete words: a line through them (sometimes ending in a proofreader's loop), a scribble, a cross, a circle with a
  slash through it, a circle with "delete" written, or an underline with "delete" written;
- replace words: a line through, a scribble, a cross or a circle on them, with the new words written above or beside
  (sometimes with an arrow from the new words to the old);
- insert words: a caret at the gap with the words written above it, or out in the margin with a line to the caret;
- capitals: a triple underline, or "caps", "CAPS", "ALL CAPS", "upper" written (circled or not); "lowercase" undoes it;
- bold: a wavy underline, an underline with a B, or "bold" written; italic: "italic" or "ital" written;
- align: "center", "centre", "left", "right" written, or arrows pointing in from both sides (center) or out to a bar;
- colour: a CSS colour name written by the circled or underlined layer, a swatch scribbled in the colour with an arrow
  to the layer, or a circle on another layer's colour with an arrow and "same color" written;
- add text: the text written in an empty spot, written in a rough box, or written elsewhere with an arrow to its spot.

Word positions inside a text layer's image come from Tesseract (pytesseract), kept only where its reading matches
the layer's own text; word_boxes caches them by image so a build is repeatable.
"""

import difflib
import hashlib
import io
import json
import math
import os
import re
from copy import deepcopy
from pathlib import Path
from random import Random

from PIL import Image, ImageDraw, ImageFont, ImageStat

from . import strokes
from .crello import _element, compose
from .scene import (
    CLEAN,
    POSITION_TOLERANCE,
    SIZE_TOLERANCE,
    _box,
    _center,
    _crosses,
    _note_spot,
    _xy,
    get_layer,
    grade_with_twins,
    note_blocks,
)
from .scene import apply_ops as apply_v1

API = 2
CSS_COLORS = {
    "red": "#ff0000", "orange": "#ffa500", "yellow": "#ffff00", "gold": "#ffd700", "green": "#008000",
    "teal": "#008080", "blue": "#0000ff", "navy": "#000080", "purple": "#800080", "pink": "#ffc0cb",
    "brown": "#a52a2a", "black": "#000000", "white": "#ffffff", "gray": "#808080",
}  # fmt: skip
SWATCHES = ("#e53935", "#1e88e5", "#43a047", "#fdd835", "#8e24aa", "#fb8c00", "#111111", "#ec407a", "#00897b")
COLOR_PASS = 25.0  # CIE76 distance in Lab
ADD_TOLERANCE = 0.05  # of the canvas's long side: where written text is centred is looser than an arrow's head
WORDS = (
    "new", "free", "best", "today", "now", "big", "summer", "winter", "special", "fresh", "online", "live", "more",
    "all", "great", "local", "daily", "open", "first", "final", "early", "easy", "kids", "family", "weekend", "night",
    "spring", "holiday", "happy", "classic", "modern", "healthy", "premium", "simple", "real", "top",
)  # fmt: skip
PHRASES = (
    "SALE", "50% OFF", "New!", "Free delivery", "Book now", "Join us", "Limited offer", "Open daily", "Thank you",
    "Coming soon", "Shop now", "Learn more", "Sign up today", "Grand opening", "Save 20%", "Only $19", "Call us",
    "Hot deal", "Best seller", "Welcome", "Free entry", "Order online", "Last chance", "Don't miss it", "Dec 12",
    "9 AM - 5 PM", "Tickets $10", "Live music", "Free Wi-Fi", "Since 1998", "Hello!", "Fresh & local", "Win a prize",
)  # fmt: skip
DELETE_NOTES = ("delete", "del", "remove", "delete!")
CAPS_NOTES = ("caps", "CAPS", "ALL CAPS", "upper")
LOWER_NOTES = ("lowercase", "lower case", "no caps")
BOLD_NOTES = ("bold", "Bold", "B")
ITALIC_NOTES = ("italic", "ital", "Italic")
ALIGN_NOTES = {
    "center": ("center", "centre", "centered"),
    "left": ("left", "align left"),
    "right": ("right", "align right"),
}
SAME_COLOR_NOTES = ("same color", "this color", "color", "same colour")
TEXT_KINDS = ("text_delete", "text_replace", "text_insert", "case", "bold", "italic", "align", "color")

SYSTEM_PROMPT = (
    "You edit a layered design from the user's pen marks. The image shows the design with handwritten marks on top; "
    "the marks are instructions, not part of the design. People mark the same edit in many ways, so read what each "
    "mark means. Move: an arrow moves the layer, or the circled group, its tail starts on by the arrow's "
    "displacement, head minus tail. Resize: a box or corner marks give a layer's new size around its center; a size "
    "written by a circled layer (150%, +20%, x1.5) resizes it, and by a circled group scales the group about the "
    "group's center. Remove: a cross, scribble, line through or 'delete' on a whole layer or circled group removes "
    "it. Swap: a two-headed arrow, two arrows or 'swap' between two layers exchanges their centers. Words: marks on "
    "some words inside a text change only those words: struck, scribbled, crossed, circled and slashed, or marked "
    "'delete' deletes them; new words written by struck or circled words replace them; a caret inserts the words "
    "written at it. Style: 'bold', a B or a wavy underline makes a text bold; 'italic' makes it italic; 'caps', "
    "'upper' or a triple underline sets it in capitals and 'lowercase' undoes that; 'center', 'left', 'right' or "
    "arrows to a side align it. Colour: a colour name by a layer, a swatch scribbled in a colour with an arrow to a "
    "layer, or an arrow from another layer's circled colour with 'same color' written recolours the layer; a colour "
    "name means its CSS colour. Text written on an empty spot, in a box, or with an arrow to a spot adds a text layer "
    "centred there. Call inspect_scene to read layer IDs, boxes in image pixels, texts, colours and styles, apply "
    "every edit in one apply_patches call, then reply in one short sentence. Change nothing else."
)
# Prompt version 6 (generator v6, grammar.py): API 2's prompt with the move, resize, remove, style and colour sentences
# reading each mark by its context. Version 4 (SYSTEM_PROMPT) stays what v4 and v4.1 trained and are scored with.
SYSTEM_PROMPT_V6 = (
    "You edit a layered design from the user's pen marks. The image shows the design with handwritten marks on top; "
    "the marks are instructions, not part of the design. People mark the same edit in many ways, so read each mark "
    "by its context: what is at both ends of an arrow, and what is written or drawn beside a layer. An arrow whose "
    "head touches or points at a layer, or a circle, box, corner brackets or underline on it, picks that layer; a "
    "circle around several layers picks the group. A sign at the arrow's tail, at its head when the arrow starts on "
    "the circle or box, or beside the picked layer says what to do with it. Move: a bare arrow from a layer, or a "
    "circled group, to an empty spot, with nothing written at either end, moves it by the arrow's displacement, head "
    "minus tail; 'here' written at the head means the same, and an arrow to a box drawn at the layer's size moves "
    "the layer into the box. Resize: a size as the sign (75%, ↓75%, ↑150%, +20%, x1.5, 2x) resizes the picked layer "
    "to it, and a circled group about the group's center; 'smaller' or 'bigger' with no size, or several short arrows "
    "pointing into or out of a layer, shrink it to 75% or grow it to 130% unless a size is written by them; a box or "
    "corner marks drawn at a new size around a layer give its new size around its center. Remove: an X, a cross, "
    "'delete', 'del' or 'remove' as the sign, or a cross, scribble or line through over a whole layer or circled "
    "group, removes it. Swap: a two-headed arrow, two arrows or 'swap' between two layers exchanges their centers. "
    "Words: marks on some words inside a text change only those words: struck, scribbled, crossed, circled and "
    "slashed, or marked 'delete' deletes them; new words written by struck or circled words replace them; a caret "
    "inserts the words written at it. Style: a style as the sign styles the picked text: 'bold', a B, or a thick or "
    "wavy underline makes it bold; 'italic', 'ital' or a slanted hatched box makes it italic; 'caps', 'ABC', 'upper' "
    "or a triple underline sets it in capitals and 'lower' or 'lowercase' undoes that; 'center', 'left', 'right', "
    "lines set flush to a side, or arrows to a side align it. Colour: a colour as the sign recolours the picked "
    "layer: a hex code, a colour name (its CSS colour), a dot or swatch in the colour, or 'this color' written in "
    "it; an arrow from another layer's circled colour with 'same color' written gives the layer that colour. Text "
    "written on an empty spot, in a box, or with an arrow to a spot adds a text layer centred there. Call "
    "inspect_scene to read layer IDs, boxes in image pixels, texts, colours and styles, apply every edit in one "
    "apply_patches call, then reply in one short sentence. Change nothing else."
)
PROMPTS = {4: SYSTEM_PROMPT, 6: SYSTEM_PROMPT_V6}


def system_prompt(version: int | None = None) -> str:
    """API 2's system prompt by version: 4 (the default, SYSTEM_PROMPT) or 6 (SYSTEM_PROMPT_V6)."""
    if version not in (None, *PROMPTS):
        raise ValueError(f"no API 2 prompt version {version}; use one of {sorted(PROMPTS)}")
    return PROMPTS[version or 4]


_OP = {
    "type": "object",
    "properties": {
        "op": {"type": "string", "enum": ["move", "resize", "remove", "swap", "text", "add_text", "color", "style"]},
        "id": {"type": "string"},
        "dx": {"type": "integer"},
        "dy": {"type": "integer"},
        "percent": {"type": "integer"},
        "with": {"type": "string"},
        "text": {"type": "string"},
        "x": {"type": "integer"},
        "y": {"type": "integer"},
        "color": {"type": "string", "pattern": "^#[0-9a-fA-F]{6}$"},
        "bold": {"type": "boolean"},
        "italic": {"type": "boolean"},
        "align": {"type": "string", "enum": ["left", "center", "right"]},
        "case": {"type": "string", "enum": ["upper", "none"]},
    },
    "required": ["op"],
    "additionalProperties": False,
}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "inspect_scene",
            "description": (
                "List the editable layers with their IDs, kinds, labels and boxes in image pixels, each text's full "
                "text, color, bold, italic, align and caps, and each graphic's fill colors."
            ),
            "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_patches",
            "description": (
                "Apply edits in order as one step: move (id, dx, dy in pixels), resize (id, percent, around the "
                "center), remove (id), swap (id, with: exchange centers), text (id, text: the layer's whole new text), "
                "add_text (text, x, y: a new text layer centred there), color (id, color: #rrggbb; a text's color or "
                "every fill of a graphic), style (id and any of bold, italic, align, case: upper or none). If any edit "
                "is invalid, none is applied."
            ),
            "parameters": {
                "type": "object",
                "properties": {"ops": {"type": "array", "items": _OP, "minItems": 1, "maxItems": 8}},
                "required": ["ops"],
                "additionalProperties": False,
            },
        },
    },
]
FIELDS = {
    "move": ({"op", "id", "dx", "dy"}, set()),
    "resize": ({"op", "id", "percent"}, set()),
    "remove": ({"op", "id"}, set()),
    "swap": ({"op", "id", "with"}, set()),
    "text": ({"op", "id", "text"}, set()),
    "add_text": ({"op", "text", "x", "y"}, set()),
    "color": ({"op", "id", "color"}, set()),
    "style": ({"op", "id"}, {"bold", "italic", "align", "case"}),
}
STYLE_KEYS = ("text", "color", "colors", "bold", "italic", "align", "caps")


# ---------------------------------------------------------------- the scene under API 2


def inspect_scene(scene: dict) -> dict:
    layers = []
    for layer in scene["layers"]:
        if not layer["editable"]:
            continue
        item = {key: layer[key] for key in ("id", "kind", "label", "x", "y", "width", "height")}
        item.update({key: layer[key] for key in STYLE_KEYS if key in layer})
        layers.append(item)
    return {"width": scene["width"], "height": scene["height"], "layers": layers}


FONTS = {  # (bold, italic) -> TrueType names tried in order; Pillow's own font when none is installed
    (False, False): ("DejaVuSans.ttf", "Arial.ttf", "Helvetica.ttc"),
    (True, False): ("DejaVuSans-Bold.ttf", "Arial Bold.ttf", "Arial.ttf"),
    (False, True): ("DejaVuSans-Oblique.ttf", "Arial Italic.ttf", "Arial.ttf"),
    (True, True): ("DejaVuSans-BoldOblique.ttf", "Arial Bold Italic.ttf", "Arial.ttf"),
}


def _font(bold: bool, italic: bool, size: int):
    """A stand-in typeface for drawing a text layer again: Crello's own fonts are not installed, so only weight and
    slant follow the layer."""
    for name in FONTS[bold, italic]:
        for path in (name, f"/System/Library/Fonts/Supplemental/{name}", f"/usr/share/fonts/truetype/dejavu/{name}"):
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow before 10.1 (an evaluation image may have one): the fixed-size default font
        return ImageFont.load_default()


def _text_image(text: str, width: int, height: int, color: str, bold: bool = False, italic: bool = False) -> bytes:
    image = Image.new("RGBA", (max(1, width), max(1, height)), (0, 0, 0, 0))
    font = _font(bold, italic, max(8, int(height * 0.8)))
    ImageDraw.Draw(image).text((width / 2, height / 2), text, fill=color, font=font, anchor="mm")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _added_style(scene: dict, x: int, y: int) -> dict:
    """The style a text added at (x, y) takes: the nearest text layer's colour, weight, slant, capitals and line
    height (a designer adding a line matches what is beside it), the line height kept within 2.5% to 10% of the
    canvas's long side. Black, plain and 4.5% when the design has no text. Style is never graded for add_text (only
    the words and the spot), so this changes how an added text looks, not what passes."""
    long_side = max(scene["width"], scene["height"])
    texts = [layer for layer in scene["layers"] if layer["kind"] == "text" and (layer.get("text") or "").strip()]

    def gap(layer: dict) -> float:
        dx = max(layer["x"] - x, 0, x - layer["x"] - layer["width"])
        dy = max(layer["y"] - y, 0, y - layer["y"] - layer["height"])
        return math.hypot(dx, dy)

    near = min(texts, key=gap, default=None)
    if near is None:
        return {"color": "#000000", "bold": False, "italic": False, "caps": False, "height": round(0.045 * long_side)}
    line = near["height"] / max(1, near.get("lines") or 1)
    return {
        "color": near.get("color") or "#000000", "bold": bool(near.get("bold")), "italic": bool(near.get("italic")),
        "caps": bool(near.get("caps")), "height": round(min(max(line, 0.025 * long_side), 0.1 * long_side)),
    }  # fmt: skip


SLANT_SEEN = 0.12  # measured slant above which a text already reads as italic (see looks_italic)
WEIGHT_SEEN = 0.13  # stroke width over line height above which a text already reads as bold (see looks_bold)
_LOOKS: dict[tuple, tuple] = {}


def _measure(layer: dict) -> tuple[float, float | None]:
    """A text layer's slant and stroke weight, read from its own picture. Slant: the shear, from -0.45 to 0.45 in
    0.03 steps of horizontal shift per pixel of height, that lines its strokes up best (the column sums of each line,
    sheared about its middle, have the largest sum of squares). Weight: mean stroke width (twice the ink over its edge
    pixels) over the line height; None for under 50 pixels of ink."""
    import numpy as np  # noqa: PLC0415 - only clean builds measure; the evaluation path never calls this

    key = (hashlib.sha1(layer["image"]).hexdigest(), layer.get("lines") or 1)
    if key in _LOOKS:
        return _LOOKS[key]
    ink = np.asarray(Image.open(io.BytesIO(layer["image"])).convert("RGBA").getchannel("A"), dtype=np.float32) / 255
    height, width = ink.shape
    lines = max(1, int(layer.get("lines") or 1))
    bands = [ink[round(height * i / lines) : round(height * (i + 1) / lines)] for i in range(lines)]
    best, slant = -1.0, 0.0
    for shear in np.linspace(-0.45, 0.45, 31):
        score = 0.0
        for band in bands:
            if band.sum() < 1:
                continue
            reach = int(abs(shear) * len(band)) + 2
            profile = np.zeros(width + 2 * reach)
            for row, values in enumerate(band):
                start = reach + round(-shear * (row - len(band) / 2))
                profile[start : start + width] += values
            score += float((profile**2).sum() / band.sum())
        if score > best:
            best, slant = score, float(shear)
    mask = ink > 0.5
    inner = np.roll(mask, 1, 0) & np.roll(mask, -1, 0) & np.roll(mask, 1, 1) & np.roll(mask, -1, 1)
    edge = int((mask & ~inner).sum())
    weight = None if mask.sum() < 50 else float(2 * mask.sum() / max(1, edge) / (height / lines))
    if len(_LOOKS) > 4096:
        _LOOKS.clear()
    _LOOKS[key] = (slant, weight)
    return _LOOKS[key]


def looks_italic(layer: dict) -> bool:
    """The text already slants, whatever its italic flag says (a script face, say): asking for italic would change
    nothing a person sees. On 1,470 text layers of Crello's test designs, 90% of those flagged italic measure a slant
    of at least SLANT_SEEN and half the others 0.03 or less; "London" in human-marks-4 p4-20 measures 0.45."""
    return abs(_measure(layer)[0]) >= SLANT_SEEN


def looks_bold(layer: dict) -> bool:
    """The text's strokes are already as heavy as a typical bold text (WEIGHT_SEEN, the median of the layers flagged
    bold on the same 1,470, 0.128; half of the others measure under 0.10), whatever its bold flag says: "Five joys" in
    human-marks-1 p1-24 measures 0.133."""
    weight = _measure(layer)[1]
    return weight is not None and weight >= WEIGHT_SEEN


def _label(text: str) -> str:
    first = " ".join(text.split())[:32]
    return f'text "{first}"' if first else "text"


def apply_ops(scene: dict, ops: object) -> dict:
    """API 2's apply_patches: return the edited scene, or raise ValueError and leave it unchanged."""
    if not isinstance(ops, list) or not 1 <= len(ops) <= 8:
        raise ValueError("Pass ops as a list of 1 to 8 edits.")
    result = deepcopy(scene)
    for number, op in enumerate(ops, start=1):
        try:
            if not isinstance(op, dict) or not isinstance(op.get("op"), str) or op["op"] not in FIELDS:
                raise ValueError("use one of move, resize, remove, swap, text, add_text, color or style")
            need, optional = FIELDS[op["op"]]
            if not need <= set(op) <= need | optional or (optional and not set(op) & optional):
                raise ValueError(f"use the fields of {op['op']}")
            if op["op"] in ("move", "resize", "remove", "swap"):
                try:
                    result = apply_v1(result, [op])
                except ValueError as error:
                    raise ValueError(
                        str(error).removeprefix("Edit 1: ").removesuffix(". No edit was applied.")
                    ) from None
                continue
            if op["op"] == "add_text":
                if not isinstance(op["text"], str) or not 1 <= len(op["text"].strip()) <= 80:
                    raise ValueError("text must be 1 to 80 characters")
                if type(op["x"]) is not int or type(op["y"]) is not int:
                    raise ValueError("use integers")
                if not (0 <= op["x"] <= result["width"] and 0 <= op["y"] <= result["height"]):
                    raise ValueError("x and y must be on the canvas")
                style = _added_style(result, op["x"], op["y"])
                height = style["height"]
                width = round(min(len(op["text"]) * 0.55 * height + height, result["width"] * 0.9))
                shown = op["text"].upper() if style["caps"] else op["text"]
                taken = [int(layer["id"][1:]) for layer in result["layers"] if re.fullmatch(r"T[0-9]+", layer["id"])]
                number_of = max(taken, default=0) + 1  # never reuse an ID, even after a lower one was removed
                result["layers"].append({
                    "id": f"T{number_of}", "kind": "text", "label": _label(op["text"]),
                    "x": op["x"] - width // 2, "y": op["y"] - height // 2, "width": width, "height": height,
                    "opacity": 1.0, "editable": True,
                    "image": _text_image(shown, width, height, style["color"], style["bold"], style["italic"]),
                    "text": op["text"], "color": style["color"], "bold": style["bold"], "italic": style["italic"],
                    "align": "center", "caps": style["caps"], "lines": 1,
                })  # fmt: skip
                continue
            layer = get_layer(result, op["id"])
            if layer is None or not layer["editable"]:
                raise ValueError(f"{op['id']} is not an editable layer; call inspect_scene")
            if op["op"] == "color":
                if not isinstance(op["color"], str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", op["color"]):
                    raise ValueError("color must be #rrggbb")
                if layer["kind"] == "text":
                    layer["color"] = op["color"].lower()
                elif layer.get("colors"):
                    layer["colors"] = [op["color"].lower()] * len(layer["colors"])
                else:
                    raise ValueError(f"{op['id']} has no color to change")
                continue
            if layer["kind"] != "text" or "text" not in layer:
                raise ValueError(f"{op['id']} is not a text layer")
            if op["op"] == "text":
                if not isinstance(op["text"], str) or not op["text"].strip() or len(op["text"]) > 600:
                    raise ValueError("text must be 1 to 600 characters")
                layer["text"], layer["label"] = op["text"], _label(op["text"])
                continue
            for key in ("bold", "italic"):
                if key in op:
                    if type(op[key]) is not bool:
                        raise ValueError(f"{key} must be true or false")
                    layer[key] = op[key]
            if "align" in op:
                if op["align"] not in ("left", "center", "right"):
                    raise ValueError("align must be left, center or right")
                layer["align"] = op["align"]
            if "case" in op:
                if op["case"] not in ("upper", "none"):
                    raise ValueError("case must be upper or none")
                layer["caps"] = op["case"] == "upper"
        except ValueError as error:
            raise ValueError(f"Edit {number}: {error}. No edit was applied.") from None
    return result


def _lab(hex_color: str) -> tuple[float, float, float]:
    rgb = [int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    x = (0.4124 * lin[0] + 0.3576 * lin[1] + 0.1805 * lin[2]) / 0.95047
    y = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    z = (0.0193 * lin[0] + 0.1192 * lin[1] + 0.9505 * lin[2]) / 1.08883
    f = [t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116 for t in (x, y, z)]
    return 116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])


def color_distance(a: str, b: str) -> float:
    return math.dist(_lab(a), _lab(b))


def _norm(text: str) -> str:
    return " ".join(text.split()).casefold()


def _same(want: dict, got: dict, tolerance: float, size_tolerance: float) -> bool:

    (wx, wy), (gx, gy) = _center(want), _center(got)
    if ((wx - gx) ** 2 + (wy - gy) ** 2) ** 0.5 > tolerance:
        return False
    if any(abs(got[k] - want[k]) > size_tolerance * want[k] + 2 for k in ("width", "height")):
        return False
    if "text" in want and _norm(got.get("text", "")) != _norm(want["text"]):
        return False
    if "color" in want and color_distance(got.get("color", "#000000"), want["color"]) > COLOR_PASS:
        return False
    if want.get("colors") and (
        len(got.get("colors") or []) != len(want["colors"])
        or any(color_distance(g, w) > COLOR_PASS for g, w in zip(got["colors"], want["colors"], strict=True))
    ):
        return False
    return all(got.get(k) == want.get(k) for k in ("bold", "italic", "align", "caps", "opacity", "kind"))


def grade(episode: dict, scene: dict | None) -> dict:
    """_grade, also passing an edit made on a stacked twin of its layer instead (scene.grade_with_twins)."""
    return grade_with_twins(_grade, episode, scene)


def _grade(episode: dict, scene: dict | None) -> dict:
    """Each edit within tolerance (position and size as in API 1, text equal up to case and spacing, colour within
    COLOR_PASS, style exact; an added text within ADD_TOLERANCE of its spot), and every other layer as it was."""
    original = episode["scene"]
    expected = apply_ops(original, episode["edits"])
    long_side = max(original["width"], original["height"])
    tolerance = POSITION_TOLERANCE * long_side
    targets = {op["id"] for op in episode["edits"] if "id" in op} | {
        op["with"] for op in episode["edits"] if "with" in op
    }
    known = {layer["id"] for layer in original["layers"]}
    added = [layer for layer in (scene or {}).get("layers", []) if layer["id"] not in known]
    results, matched = [], set()
    for op in episode["edits"]:
        if scene is None:
            results.append(False)
            continue
        if op["op"] == "add_text":
            hit = next(
                (index for index, layer in enumerate(added) if index not in matched
                 and _norm(layer.get("text", "")) == _norm(op["text"])
                 and math.dist(_center(layer), (op["x"], op["y"])) <= ADD_TOLERANCE * long_side),
                None,
            )  # fmt: skip
            if hit is not None:
                matched.add(hit)
            results.append(hit is not None)
            continue
        ok = True
        for layer_id in [op["id"]] + ([op["with"]] if "with" in op else []):
            want, got = get_layer(expected, layer_id), get_layer(scene, layer_id)
            ok = ok and (
                got is None if want is None else got is not None and _same(want, got, tolerance, SIZE_TOLERANCE)
            )
        results.append(ok)
    untouched = scene is not None and len(added) == len(matched) and [
        {k: v for k, v in layer.items() if k != "image"} for layer in scene["layers"] if layer["id"] in known and layer["id"] not in targets
    ] == [
        {k: v for k, v in layer.items() if k != "image"} for layer in original["layers"] if layer["id"] not in targets
    ]  # fmt: skip
    return {"success": all(results) and untouched, "edits": results, "unrelated_unchanged": untouched}


# ---------------------------------------------------------------- word positions


_WORDS_CACHE: dict | None = None
_SAVE_PATH: Path | None = None


def _cache_path() -> Path:
    return Path(os.environ.get("SKETCH_WORDBOXES", Path(__file__).with_name("data") / "wordboxes.json"))


def _load_cache() -> dict:
    global _WORDS_CACHE  # noqa: PLW0603
    if _WORDS_CACHE is None:
        path = _cache_path()
        _WORDS_CACHE = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return _WORDS_CACHE


def use_word_cache(load: Path, save: Path) -> None:
    """Read Tesseract's words from load (when it exists) and save what this process adds to save."""
    global _WORDS_CACHE, _SAVE_PATH  # noqa: PLW0603
    _WORDS_CACHE = json.loads(load.read_text(encoding="utf-8")) if load.exists() else {}
    _SAVE_PATH = save


def save_word_cache() -> None:
    path = _SAVE_PATH or _cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_load_cache(), sort_keys=True), encoding="utf-8")


def _tokens(text: str) -> list[tuple[str, int, int]]:
    return [(m.group(), m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def _ocr(layer: dict) -> list[list]:
    """Tesseract's words in the layer's image at its size, as [word, x0, y0, x1, y1, line] in layer pixels."""
    import pytesseract  # noqa: PLC0415 - optional: only a build without a complete wordboxes.json reads text

    art = _element(layer["image"]).resize((layer["width"], layer["height"]))
    ink = Image.new("L", art.size, 255)
    ink.paste(0, (0, 0), art.getchannel("A"))
    scale = 3
    data = pytesseract.image_to_data(
        ink.resize((ink.width * scale, ink.height * scale), Image.LANCZOS),
        output_type=pytesseract.Output.DICT, config="--psm 6", timeout=30,
    )  # fmt: skip
    words = []
    for i, word in enumerate(data["text"]):
        if word.strip() and float(data["conf"][i]) >= 50:
            x, y, w, h = (data[k][i] / scale for k in ("left", "top", "width", "height"))
            words.append([word, round(x, 1), round(y, 1), round(x + w, 1), round(y + h, 1),
                          data["block_num"][i] * 1000 + data["par_num"][i] * 100 + data["line_num"][i]])  # fmt: skip
    return words


def word_boxes(layer: dict) -> list[dict] | None:
    """The layer's words that Tesseract read as written, each with its token index in the layer's text, its box in
    image pixels and its line; None when too few words matched to trust (script fonts, mostly)."""
    if layer["kind"] != "text" or not layer.get("text"):
        return None
    key = hashlib.sha1(layer["image"] + f"{layer['width']}x{layer['height']}".encode()).hexdigest()
    cache = _load_cache()
    if key not in cache:
        try:
            cache[key] = _ocr(layer)  # an empty reading is cached as [] too
        except Exception as error:  # noqa: BLE001 - re-raised with what to do about it
            raise RuntimeError(
                f"Tesseract could not read the words of layer {layer['id']} (word cache key {key}): {error!r}. "
                "Install a working Tesseract (and pytesseract), or build with a complete wordboxes.json in --out."
            ) from error
    read = cache[key]
    tokens = _tokens(layer["text"])
    clean = lambda s: re.sub(r"[^0-9a-z]", "", s.casefold())  # noqa: E731
    matcher = difflib.SequenceMatcher(a=[clean(t[0]) for t in tokens], b=[clean(w[0]) for w in read], autojunk=False)
    words = []
    for a, b, size in matcher.get_matching_blocks():
        for k in range(size):
            word = read[b + k]
            if clean(word[0]):
                words.append({"index": a + k, "box": (layer["x"] + word[1], layer["y"] + word[2],
                                                      layer["x"] + word[3], layer["y"] + word[4]), "line": word[5]})  # fmt: skip
    return words if tokens and len(words) >= 0.7 * len(tokens) else None


# ---------------------------------------------------------------- sampling the edits


def _span_text(text: str, tokens, start: int, end: int, new: str | None) -> str:
    """text with tokens start..end (inclusive) replaced by new, or deleted with one neighbouring space."""
    a, b = tokens[start][1], tokens[end][2]
    if new is not None:
        return text[:a] + new + text[b:]
    if b < len(text) and text[b] == " ":
        b += 1
    elif a > 0 and text[a - 1] == " ":
        a -= 1
    return text[:a] + text[b:]


def _union(boxes) -> tuple[float, float, float, float]:
    return min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)


def sample(scene: dict, layer: dict, kind: str, rng: Random) -> dict | None:
    """One text, colour or style gesture on layer: a step with its edits and what the drawing needs."""
    long_side = max(scene["width"], scene["height"])
    if kind == "color":
        current = layer.get("color") if layer["kind"] == "text" else (layer.get("colors") or [None])[0]
        if current is None or (layer["kind"] != "text" and len(set(layer["colors"])) > 2):
            return None
        how = rng.choices(("name", "swatch", "dropper"), weights=(5, 3, 2))[0]
        if how == "dropper":
            sources = [
                other for other in scene["layers"] if other["editable"] and other is not layer
                and (other.get("color") if other["kind"] == "text" else (other.get("colors") or [None])[0])
            ]  # fmt: skip
            rng.shuffle(sources)
            for source in sources:
                color = source["color"] if source["kind"] == "text" else source["colors"][0]
                if color_distance(color, current) > 35:
                    return {"op": "markup", "kind": "color", "how": how, "id": layer["id"], "source": source["id"],
                            "edits": [{"op": "color", "id": layer["id"], "color": color}]}  # fmt: skip
            how = "name"
        if how == "swatch":
            choices = [c for c in SWATCHES if color_distance(c, current) > 35]
            if not choices:
                return None
            color = rng.choice(choices)
            return {"op": "markup", "kind": "color", "how": how, "id": layer["id"], "color": color,
                    "edits": [{"op": "color", "id": layer["id"], "color": color}]}  # fmt: skip
        names = [n for n, c in CSS_COLORS.items() if color_distance(c, current) > 35]
        if not names:
            return None
        name = rng.choice(names)
        return {"op": "markup", "kind": "color", "how": "name", "id": layer["id"], "name": name,
                "edits": [{"op": "color", "id": layer["id"], "color": CSS_COLORS[name]}]}  # fmt: skip
    if layer["kind"] != "text" or "text" not in layer:
        return None
    if kind == "bold":  # clean builds also skip a text that already looks bold or italic: the edit would not show
        return (
            None if layer["bold"] or (CLEAN.get() and looks_bold(layer)) else _style_step(layer, kind, {"bold": True})
        )
    if kind == "italic":
        seen = layer["italic"] or (CLEAN.get() and looks_italic(layer))
        return None if seen else _style_step(layer, kind, {"italic": True})
    if kind == "case":
        if layer["caps"]:
            return _style_step(layer, kind, {"case": "none"})
        letters = [c for c in layer["text"] if c.isalpha()]
        return (
            None if not letters or all(c.isupper() for c in letters) else _style_step(layer, kind, {"case": "upper"})
        )
    if kind == "align":
        if layer.get("lines", 1) < 2:
            return None
        align = rng.choice([a for a in ("left", "center", "right") if a != layer["align"]])
        return _style_step(layer, kind, {"align": align})
    # Word edits: a text of 3 to 30 words whose words Tesseract placed.
    tokens = _tokens(layer["text"])
    if not 3 <= len(tokens) <= 30 or len(layer["text"]) > 160:
        return None
    words = word_boxes(layer)
    if not words:
        return None
    placed = {w["index"]: w for w in words}
    if kind == "text_insert":
        after = rng.choice(sorted(placed))
        new = " ".join(rng.sample(WORDS, rng.choice((1, 1, 2))))
        a = tokens[after][2]
        text = layer["text"][:a] + " " + new + layer["text"][a:]
        nxt = placed.get(after + 1)
        box = placed[after]["box"]
        same_line = nxt is not None and nxt["line"] == placed[after]["line"]
        x = (box[2] + nxt["box"][0]) / 2 if same_line else box[2] + 0.01 * long_side
        return {"op": "markup", "kind": kind, "id": layer["id"], "new": new, "at": (x, box[3]), "height": box[3] - box[1],
                "after": tokens[after][0], "edits": [{"op": "text", "id": layer["id"], "text": text}]}  # fmt: skip
    # delete or replace: 1 to 3 placed tokens in a row on one line, never the whole text
    for _ in range(10):
        start = rng.choice(sorted(placed))
        size = rng.choice((1, 1, 2, 3)) if kind == "text_delete" else rng.choice((1, 1, 2))
        span = [placed.get(start + k) for k in range(size)]
        if any(s is None for s in span) or len({s["line"] for s in span}) > 1 or size >= len(tokens):
            continue
        new = None if kind == "text_delete" else " ".join(rng.sample(WORDS, rng.choice((1, 1, 2))))
        old = " ".join(tokens[start + k][0] for k in range(size))
        if new is not None and _norm(new) == _norm(old):
            continue
        text = _span_text(layer["text"], tokens, start, start + size - 1, new)
        return {"op": "markup", "kind": kind, "id": layer["id"], "old": old, "new": new,
                "box": _union([s["box"] for s in span]), "edits": [{"op": "text", "id": layer["id"], "text": text}]}  # fmt: skip
    return None


def _style_step(layer: dict, kind: str, fields: dict) -> dict:
    return {"op": "markup", "kind": kind, "id": layer["id"], "edits": [{"op": "style", "id": layer["id"], **fields}]}


def sample_add(scene: dict, rng: Random) -> dict | None:
    """Add text: a phrase written on the calmest of a few empty spots (or written elsewhere with an arrow to it)."""
    long_side = max(scene["width"], scene["height"])
    phrase = rng.choice(PHRASES)
    height = rng.uniform(0.04, 0.06) * long_side
    font = rng.choice(("futural", "scripts"))
    width = strokes.text_width(phrase, height, font)
    if width > scene["width"] * 0.8:
        return None
    gray = compose(scene).convert("L")

    def spot():
        best = None
        for _ in range(24):
            x, y = rng.uniform(8, scene["width"] - width - 8), rng.uniform(8, scene["height"] - height - 8)
            box = (x, y, x + width, y + height)
            busy = sum(
                max(0, min(box[2], lay["x"] + lay["width"]) - max(box[0], lay["x"]))
                * max(0, min(box[3], lay["y"] + lay["height"]) - max(box[1], lay["y"]))
                for lay in scene["layers"] if lay["kind"] == "text"
            ) / (width * height)  # fmt: skip
            cost = ImageStat.Stat(gray.crop(tuple(int(v) for v in box))).stddev[0] / 64 + 2 * busy
            if best is None or cost < best[0]:
                best = (cost, box)
        return best[1]

    box = spot()
    how = rng.choices(("written", "boxed", "arrow"), weights=(5, 2, 3))[0]
    target = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    step = {"op": "markup", "kind": "add_text", "how": how, "text": phrase, "box": box, "font": font, "height": height}
    if how == "arrow":
        other = spot()
        if math.dist(target, ((other[0] + other[2]) / 2, (other[1] + other[3]) / 2)) < 0.15 * long_side:
            step["how"] = "written"
        else:
            step["box"], target = other, target  # the phrase is written at other; the arrow points to target
            step["target"] = target
    step["edits"] = [{"op": "add_text", "text": phrase, "x": round(target[0]), "y": round(target[1])}]
    return step


def footprint(scene: dict, step: dict) -> tuple[float, float, float, float]:
    """The area a gesture and its notes may cover."""
    long_side = max(scene["width"], scene["height"])
    pad = 0.07 * long_side
    if step["kind"] == "add_text":
        boxes = [step["box"]]
        if "target" in step:
            boxes.append((*step["target"], *step["target"]))
        x0, y0, x1, y1 = _union(boxes)
        return x0 - pad / 2, y0 - pad / 2, x1 + pad / 2, y1 + pad / 2
    boxes = [_box(get_layer(scene, step["id"]))]
    if step.get("source"):
        boxes.append(_box(get_layer(scene, step["source"])))
    x0, y0, x1, y1 = _union(boxes)
    return x0 - pad, y0 - pad, x1 + pad * 2, y1 + pad


# ---------------------------------------------------------------- drawing


def _line(draw, a, b, color, width, rng, wobble=0.4):
    strokes.hand(draw, strokes._wobble(strokes._line(a, b), rng, width * wobble), color, width, rng)  # noqa: SLF001


def _underline(draw, box, color, width, rng, gap=0.0, wavy=False):
    x0, _, x1, y1 = box
    y = y1 + width * 1.5 + gap
    if wavy:
        cycles = max(3, int((x1 - x0) / (width * 5)))
        path = [(x0 + (x1 - x0) * i / (cycles * 8),
                 y + width * 1.2 * math.sin(math.tau * i / 8)) for i in range(cycles * 8 + 1)]  # fmt: skip
        strokes._stroke(draw, strokes._wobble(path, rng, width * 0.2), color, width, rng)  # noqa: SLF001
        return
    _line(draw, (x0 - width, y), (x1 + width, y + rng.uniform(-1, 1) * width), color, width, rng)


def _note(pen, scene, near, text, style, rng, avoid, above=False):

    height, font, color, width = style
    w = strokes.text_width(text, height, font)
    if above:
        x0, y0, x1, _ = near
        spot = ((x0 + x1 - w) / 2, y0 - height * 1.25)
        if (
            spot[1] < 4
            or spot[0] < 4
            or spot[0] + w > scene["width"] - 4
            or (CLEAN.get() and _stray(scene, near, (spot[0], spot[1], spot[0] + w, spot[1] + height), avoid))
        ):
            spot = _note_spot(scene, near, w, height, avoid, rng)
    else:
        spot = _note_spot(scene, near, w, height, avoid, rng)
    strokes.write(pen, text, spot, height, color, width, rng, font)
    return spot[0], spot[1], spot[0] + w, spot[1] + height


def _stray(scene: dict, near, spot, avoid: list) -> bool:
    """Clean builds: the note's spot crosses another gesture or a layer other than the one it is about."""
    return any(_crosses(spot, box) for box in [*avoid, *note_blocks(scene, near)])


def _free_below(scene: dict, layer_id: str, box, depth: float) -> bool:
    """No other text layer in the band under box, so an underline there can't read as a line through it."""
    band = (box[0], box[1] + (box[3] - box[1]) * 0.6, box[2], box[3] + depth)
    return not any(
        other["kind"] == "text" and other["id"] != layer_id
        and min(band[2], other["x"] + other["width"]) > max(band[0], other["x"])
        and min(band[3], other["y"] + other["height"]) > max(band[1], other["y"])
        for other in scene["layers"]
    )  # fmt: skip


def _pad(box, k):
    return box[0] - k, box[1] - k, box[2] + k, box[3] + k


def draw(pen, scene: dict, step: dict, style: tuple, rng: Random, avoid: list) -> dict:
    """Draw one text, colour or style gesture; return its mark (shape and any note) for the plan."""
    height, font, color, width = style
    kind = step["kind"]
    if kind == "add_text":
        write_height, wfont = step["height"], step["font"]
        x0, y0, x1, y1 = step["box"]
        strokes.write(pen, step["text"], (x0, y0), write_height, color, width, rng, wfont)
        if step["how"] == "boxed":
            strokes.box(pen, _pad(step["box"], write_height * 0.35), color, width, rng, 0.8)
        elif step["how"] == "arrow":
            tail = ((x0 + x1) / 2, y1 + write_height * 0.3)
            strokes.arrow_v3(pen, tail, step["target"], color, width, rng)
        return {
            "shape": {
                "written": "text written",
                "boxed": "text written in a box",
                "arrow": "text written with an arrow",
            }[step["how"]]
        }
    layer = get_layer(scene, step["id"])
    whole = _box(layer)
    if kind in ("text_delete", "text_replace"):
        box = step["box"]
        options = (
            "line through",
            "scribble",
            "cross",
            "circle and slash",
            "circle and note",
            "underline and note",
            "line through and loop",
        )
        weights = (
            (4, 2, 2, 2, 3, 0, 1) if kind == "text_delete" else (4, 2, 1, 0, 3, 0, 0)
        )  # no underlines: one under a word can strike the line below
        shape = rng.choices(options, weights=weights)[0]
        if kind == "text_replace" and shape == "circle and note":
            shape = "circle"
        if shape in ("line through", "line through and loop"):
            strokes.strike(pen, box, color, width, rng)
            if shape == "line through and loop":
                r = (box[3] - box[1]) * 0.35
                cx, cy = box[2] + r, (box[1] + box[3]) / 2 - r
                loop = [
                    (
                        cx + r * math.cos(t / 20 * math.tau + math.pi / 2),
                        cy + r * math.sin(t / 20 * math.tau + math.pi / 2),
                    )
                    for t in range(21)
                ]
                strokes._stroke(pen, strokes._wobble(loop, rng, width * 0.2), color, width, rng)  # noqa: SLF001
        elif shape == "scribble":
            strokes.scribble(pen, box, color, width, rng)
        elif shape == "cross":
            strokes.cross(pen, box, color, width, rng)
        elif shape in ("circle", "circle and slash", "circle and note"):
            rx, ry = strokes.circle(pen, box, color, width, rng)
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            if shape == "circle and slash":
                _line(pen, (cx - rx * 0.8, cy + ry * 0.8), (cx + rx * 0.8, cy - ry * 0.8), color, width, rng)
        mark = {"shape": shape}
        note_height = max(height * 0.8, (box[3] - box[1]) * 0.9)
        if kind == "text_delete" and shape in ("circle and note", "underline and note"):
            if shape == "underline and note":
                _underline(pen, box, color, width, rng)
            mark["note"] = rng.choice(DELETE_NOTES)
            _note(
                pen, scene, box, mark["note"], (note_height, font, color, width), rng, avoid, above=rng.random() < 0.5
            )
        if kind == "text_replace":
            above = rng.random() < 0.6
            spot = _note(pen, scene, box, step["new"], (note_height, font, color, width), rng, avoid, above=above)
            if not above and rng.random() < 0.5:
                tail = (spot[0], (spot[1] + spot[3]) / 2)
                strokes.arrow_v3(pen, tail, (box[2] + width, (box[1] + box[3]) / 2), color, width, rng)
                mark["arrow"] = True
            mark["note"] = step["new"]
        return mark
    if kind == "text_insert":
        x, y = step["at"]
        size = max(width * 3, step["height"] * 0.45)
        caret = [(x - size * 0.6, y + size * 0.9), (x, y - size * 0.1), (x + size * 0.6, y + size * 0.9)]
        strokes._stroke(pen, strokes._wobble(strokes._dense(caret, 3.0), rng, width * 0.2), color, width, rng)  # noqa: SLF001
        note_height = max(height * 0.8, step["height"] * 0.9)
        if rng.random() < 0.65:
            spot = _note(
                pen,
                scene,
                (x - 1, y - step["height"], x + 1, y),
                step["new"],
                (note_height, font, color, width),
                rng,
                avoid,
                above=True,
            )
            shape = "caret"
        else:
            spot = _note(pen, scene, whole, step["new"], (note_height, font, color, width), rng, avoid)
            _line(pen, (x, y + size * 0.9), ((spot[0] + spot[2]) / 2, spot[3] + width), color, width, rng, 0.6)
            shape = "caret and margin note"
        return {"shape": shape, "note": step["new"]}
    if kind in ("case", "bold", "italic", "align"):
        fields = step["edits"][0]
        below = _free_below(scene, layer["id"], whole, width * 8)
        if kind == "case" and fields["case"] == "upper" and below and rng.random() < 0.35:
            for k in range(3):
                _underline(pen, whole, color, max(2, width - 1), rng, gap=k * width * 1.8)
            return {"shape": "triple underline"}
        if kind == "bold" and below and rng.random() < 0.5:
            if rng.random() < 0.5:
                _underline(pen, whole, color, width, rng, wavy=True)
                return {"shape": "wavy underline"}
            _underline(pen, whole, color, width, rng)
            _note(pen, scene, whole, "B", style, rng, avoid)
            return {"shape": "underline", "note": "B"}
        x0, y0, x1, y1 = whole
        gap, length = 0.02 * max(scene["width"], scene["height"]), 0.06 * max(scene["width"], scene["height"])
        room = {  # arrows (and their heads) and the bar must land on the canvas, or the mark isn't drawn at all
            "center": x0 - gap - length - width * 5 >= 4 and x1 + gap + length + width * 5 <= scene["width"] - 4,
            "left": x0 - gap - width * 2 >= 4,
            "right": x1 + gap + width * 2 <= scene["width"] - 4,
        }  # fmt: skip
        if kind == "align" and room[fields["align"]] and rng.random() < 0.4:
            cy = (y0 + y1) / 2
            if fields["align"] == "center":
                strokes.arrow_v3(pen, (x0 - gap - length, cy), (x0 - gap, cy), color, width, rng, 0.0)
                strokes.arrow_v3(pen, (x1 + gap + length, cy), (x1 + gap, cy), color, width, rng, 0.0)
                return {"shape": "arrows in from both sides"}
            edge = x0 - gap if fields["align"] == "left" else x1 + gap
            _line(pen, (edge, y0), (edge, y1), color, width, rng)
            start = (x0 + x1) / 2
            strokes.arrow_v3(
                pen,
                (start, cy),
                (edge + (width * 2 if fields["align"] == "left" else -width * 2), cy),
                color,
                width,
                rng,
                0.0,
            )
            return {"shape": f"arrow to a bar on the {fields['align']}"}
        notes = {"case": CAPS_NOTES if fields.get("case") == "upper" else LOWER_NOTES, "bold": BOLD_NOTES,
                 "italic": ITALIC_NOTES, "align": ALIGN_NOTES.get(fields.get("align"), ())}[kind]  # fmt: skip
        text = rng.choice(notes)
        circled = rng.random() < 0.4
        near = whole
        if circled:
            rx, ry = strokes.circle(pen, whole, color, width, rng)
            cx, cy = (whole[0] + whole[2]) / 2, (whole[1] + whole[3]) / 2
            near = (cx - rx, cy - ry, cx + rx, cy + ry)
        _note(pen, scene, near, text, style, rng, avoid)
        return {"shape": "circle and note" if circled else "note", "note": text}
    # colour
    how = step["how"]
    if how == "name":
        shape = rng.choice(("circle and note", "underline and note", "note"))
        if shape == "underline and note" and not _free_below(scene, layer["id"], whole, width * 4):
            shape = "note"
        near = whole
        if shape == "circle and note":
            rx, ry = strokes.circle(pen, whole, color, width, rng)
            cx, cy = (whole[0] + whole[2]) / 2, (whole[1] + whole[3]) / 2
            near = (cx - rx, cy - ry, cx + rx, cy + ry)
        elif shape == "underline and note":
            _underline(pen, whole, color, width, rng)
        _note(pen, scene, near, step["name"], style, rng, avoid)
        return {"shape": shape, "note": step["name"]}
    if how == "swatch":
        side = 0.05 * max(scene["width"], scene["height"])
        x, y = _note_spot(scene, whole, side, side, avoid, rng)
        blob = (x, y, x + side, y + side)
        swatch_width = max(width, round(side / 6))
        strokes.scribble(pen, blob, step["color"], swatch_width, rng)
        strokes.scribble(pen, blob, step["color"], swatch_width, rng)
        if rng.random() < 0.7:
            strokes.arrow_v3(pen, ((blob[0] + blob[2]) / 2, (blob[1] + blob[3]) / 2),
                             ((whole[0] + whole[2]) / 2, (whole[1] + whole[3]) / 2), color, width, rng)  # fmt: skip
            return {"shape": "swatch and arrow"}
        strokes.circle(pen, whole, color, width, rng)
        return {"shape": "circle and swatch"}
    source = _box(get_layer(scene, step["source"]))
    rx, ry = strokes.circle(pen, source, color, width, rng)
    a = ((source[0] + source[2]) / 2, (source[1] + source[3]) / 2)
    b = ((whole[0] + whole[2]) / 2, (whole[1] + whole[3]) / 2)
    strokes.arrow_v3(pen, a, b, color, width, rng, rng.uniform(-0.3, 0.3))
    text = rng.choice(SAME_COLOR_NOTES)
    mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    _note(pen, scene, (mid[0] - 1, mid[1] - 1, mid[0] + 1, mid[1] + 1), text, style, rng, avoid)
    return {"shape": "circle, arrow and note", "note": text}


def describe(step: dict, scene: dict, mark: dict) -> str:
    """One gesture of the plan: what was drawn, then the edit it means."""
    edit = step["edits"][0]
    shape, note = mark["shape"], mark.get("note")
    written = f' with "{note}" written' if note else ""
    if step["kind"] == "add_text":
        return f'{shape[0].upper() + shape[1:]}: "{step["text"]}": add text at {_xy((edit["x"], edit["y"]))}.'
    label = f"the {get_layer(scene, step['id'])['label']} ({step['id']})"
    if step["kind"] in ("text_delete", "text_replace"):
        what = f'{shape[0].upper() + shape[1:]} on "{step["old"]}" in {label}'
        if step["kind"] == "text_delete":
            return f'{what}{written}: delete it; text becomes "{edit["text"]}".'
        return f'{what}, "{step["new"]}" written by it: replace it; text becomes "{edit["text"]}".'
    if step["kind"] == "text_insert":
        return (f'{shape[0].upper() + shape[1:]} after "{step["after"]}" in {label} with "{step["new"]}" written: '
                f'insert it; text becomes "{edit["text"]}".')  # fmt: skip
    if step["kind"] == "color":
        source = (
            f" from the {get_layer(scene, step['source'])['label']} ({step['source']})" if step.get("source") else ""
        )
        return f"{shape[0].upper() + shape[1:]}{source} on {label}{written}: color {edit['color']}."
    change = ", ".join(f"{k} {str(v).lower()}" for k, v in edit.items() if k not in ("op", "id"))
    return f"{shape[0].upper() + shape[1:]} on {label}{written}: style {change}."
