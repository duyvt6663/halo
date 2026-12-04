"""Sketch-to-SVG requests: a rough pen drawing in an empty part of a design asks for a new vector object.

The user draws an object (a rocket, a heart) on the design. The model calls inspect_scene, then add_object with the
box it drew in and SVG code for a clean icon in the design's accent colour: an outline icon for an outline sketch, a
filled icon when the sketch is shaded inside. Labels are exact because every sketch is drawn from an open-licensed
icon (Lucide, ISC; Tabler, MIT): the icon's own geometry, recoloured, is the target.

Grading renders the SVG: it must parse, sit on the drawn box, match the reference shape within a distance tolerance,
use the accent colour and the right style (outline or filled).
"""

import io
import json
import math
import re
import zlib
from dataclasses import dataclass
from pathlib import Path
from random import Random

from . import strokes
from .crello import compose
from .tasks import image_data_url, inspect_scene

SVG_SYSTEM_PROMPT = (
    "You edit a layered design from the user's freehand sketch. The image shows the design with pen strokes on top. "
    "A rough drawing of an object in the design asks for a new object there: call inspect_scene, then add_object "
    "with the box the drawing covers, in image pixels, and SVG code for a clean icon of that object. Write the icon on "
    'a 24 by 24 grid (viewBox="0 0 24 24") in the design\'s accent colour: an outline icon (fill="none", stroke '
    "width 2, round caps and joins) for an outline drawing, a filled icon when the drawing is shaded inside. Then "
    "reply in one short sentence. Change nothing else."
)
SVG_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "inspect_scene",
            "description": "List the editable layers with their IDs, kinds, labels and boxes in image pixels.",
            "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_object",
            "description": "Add a new vector layer: SVG code placed to fill the box (x, y, width, height in pixels).",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                    "width": {"type": "integer"},
                    "height": {"type": "integer"},
                    "svg": {"type": "string"},
                },
                "required": ["x", "y", "width", "height", "svg"],
                "additionalProperties": False,
            },
        },
    },
]
INSTRUCTIONS = (
    "Add what I drew.",
    "Turn my sketch into a proper icon.",
    "Clean up my drawing and add it to the design.",
    "Make this doodle a real graphic.",
    "Add the object I sketched, in the design's style.",
)
SHAPES = ("path", "circle", "rect", "line", "polyline", "polygon", "ellipse")
GEOMETRY = {
    "path": ("d",),
    "circle": ("cx", "cy", "r"),
    "rect": ("x", "y", "width", "height", "rx", "ry"),
    "line": ("x1", "y1", "x2", "y2"),
    "polyline": ("points",),
    "polygon": ("points",),
    "ellipse": ("cx", "cy", "rx", "ry"),
}
MAX_BODY_CHARS = 1100  # icons with longer geometry are left out: about 400 tokens of SVG at most
TEST_SHARE = 8  # percent of icon name families held out for the test split
SHAPE_F1_PASS = 0.85
COLOR_DELTA_PASS = 25.0  # CIE76 distance in Lab
BOX_IOU_PASS = 0.5


@dataclass(frozen=True)
class Icon:
    name: str
    source: str  # lucide | tabler
    style: str  # line | fill
    body: str  # the shape elements, geometry attributes only


def _family(name: str) -> str:
    return name.split("-")[0]


def split_of(name: str) -> str:
    return "test" if zlib.crc32(_family(name).encode()) % 100 < TEST_SHARE else "train"


def _attrs(tag: str, text: str) -> dict:
    return dict(re.findall(r'([a-zA-Z:-]+)="([^"]*)"', text))


def _body(svg_text: str) -> str | None:
    """The icon's shape elements with geometry attributes only, or None when an element can't be kept."""
    parts = []
    for tag, attrs in re.findall(r"<(" + "|".join(SHAPES) + r")\b([^>]*)/?>", svg_text):
        a = _attrs(tag, attrs)
        if a.get("stroke") == "none" and a.get("fill") in ("none", None) and tag == "path":
            continue  # Tabler's invisible 24x24 frame
        if any(k in a for k in ("transform", "opacity", "stroke-opacity", "fill-opacity", "fill-rule", "clip-path")):
            return None
        kept = " ".join(f'{k}="{a[k]}"' for k in GEOMETRY[tag] if k in a)
        parts.append(f"<{tag} {kept}/>")
    return "".join(parts) or None


# Tabler categories that hold objects a person would draw on a poster; the rest are UI symbols, letters, arrows,
# brand logos (trademarks) and document glyphs.
OBJECT_CATEGORIES = frozenset({
    "Animals", "Food", "Vehicles", "Buildings", "Nature", "Weather", "Sport", "Health", "Games", "Mood", "Devices",
    "Photography", "E-commerce", "Map", "Symbols", "Shapes", "Gestures", "Zodiac", "Electrical", "Communication",
    "Computers", "Media",
})  # fmt: skip


def load_icons(root: Path) -> list[Icon]:
    """Tabler outline and filled icons in object categories, from the npm package @tabler/icons unpacked under root
    (root/tabler/package). One drawing style throughout: 24-unit grid, stroke width 2, round caps."""
    package = root / "tabler" / "package"
    categories = json.loads((package / "icons.json").read_text(encoding="utf-8"))
    icons = []
    for style, folder in (("line", package / "icons" / "outline"), ("fill", package / "icons" / "filled")):
        for path in sorted(folder.glob("*.svg")):
            if path.stem.endswith("-off") or categories.get(path.stem, {}).get("category") not in OBJECT_CATEGORIES:
                continue
            body = _body(path.read_text(encoding="utf-8"))
            if body and len(body) <= MAX_BODY_CHARS:
                icons.append(Icon(path.stem, "tabler", style, body))
    return icons


def target_svg(icon: Icon, color: str) -> str:
    if icon.style == "fill":
        head = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="{color}">'
    else:
        head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="{color}" '
            'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        )
    return head + icon.body + "</svg>"


def _hex_lab(rgb) -> tuple[float, float, float]:
    return _lab("#{:02x}{:02x}{:02x}".format(*rgb))


def accent_color(image, box: tuple[int, int, int, int] | None = None, min_contrast: float = 35.0) -> str:
    """The design colour for a new object: among the design's eight main colours covering at least 2%, the most
    saturated one that stands out (CIE76 distance >= min_contrast) from the mean colour where the object goes."""
    if box is not None:
        x, y, w, h = box
        region = image.convert("RGB").crop((x, y, x + w, y + h)).resize((1, 1))
        local = _hex_lab(region.getpixel((0, 0)))
        pick = accent_color_options(image)
        for rgb in pick:
            if math.dist(_hex_lab(rgb), local) >= min_contrast:
                return "#{:02x}{:02x}{:02x}".format(*rgb)
        return "#ffffff" if local[0] < 50 else "#1f1f1f"
    return "#{:02x}{:02x}{:02x}".format(*accent_color_options(image)[0])


def accent_color_options(image) -> list[tuple[int, int, int]]:
    """The design's main colours, most saturated first (ties to the more common)."""
    small = image.convert("RGB").resize((96, 96))
    quant = small.quantize(colors=8, method=0)
    palette = quant.getpalette()[: 8 * 3]
    counts = sorted(quant.getcolors(), reverse=True)
    total = 96 * 96
    scored = []
    for count, index in counts:
        r, g, b = palette[3 * index : 3 * index + 3]
        hi, lo = max(r, g, b), min(r, g, b)
        saturation = 0.0 if hi == 0 else (hi - lo) / hi
        if count / total < 0.02:
            continue
        scored.append((saturation * (0.5 + min(count / total, 0.3)), count, (r, g, b)))
    scored.sort(reverse=True)
    return [rgb for _, _, rgb in scored] or [(31, 31, 31)]


def _polylines(icon: Icon, step: float = 0.35) -> list[list[tuple[float, float]]]:
    """Points along each shape of the icon, in grid units."""
    import svgelements  # noqa: PLC0415 - only the generator needs it

    SVG, SVGPath, Shape = svgelements.SVG, svgelements.Path, svgelements.Shape  # noqa: N806

    svg = SVG.parse(io.StringIO(target_svg(icon, "#000000")))
    lines = []
    for element in svg.elements():
        if not isinstance(element, Shape):
            continue
        path = SVGPath(element)
        for sub in path.as_subpaths():
            sub = SVGPath(sub)
            length = sub.length()
            if not length:
                continue
            count = max(4, int(length / step))
            lines.append([(p.x, p.y) for p in (sub.point(i / count) for i in range(count + 1))])
    return lines


def _mask(svg_text: str, size: int):
    """The rendered ink of an SVG as a boolean array, or None if it doesn't render."""
    import numpy as np  # noqa: PLC0415
    import resvg_py  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    try:
        png = resvg_py.svg_to_bytes(svg_string=svg_text, width=size, height=size)
        image = Image.open(io.BytesIO(bytes(png))).convert("RGBA").resize((size, size))
    except Exception:  # noqa: BLE001 - any failure to parse or render is an invalid SVG
        return None
    return np.asarray(image)[:, :, 3] > 40


def _place(scene: dict, image, rng: Random) -> tuple[int, int, int, int]:
    """A square box in the calmest of a few candidate spots: little text under it and little texture (pixel spread),
    so the sketch stays legible."""
    import numpy as np  # noqa: PLC0415

    w, h = scene["width"], scene["height"]
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    side = int(max(w, h) * rng.uniform(0.15, 0.27))
    best, best_cost = None, None
    for _ in range(32):
        x, y = rng.randint(8, max(9, w - side - 8)), rng.randint(8, max(9, h - side - 8))
        text = 0.0
        for layer in scene["layers"]:
            if layer["kind"] != "text":
                continue
            ix = max(0, min(x + side, layer["x"] + layer["width"]) - max(x, layer["x"]))
            iy = max(0, min(y + side, layer["y"] + layer["height"]) - max(y, layer["y"]))
            text += ix * iy / (side * side)
        cost = float(gray[y : y + side, x : x + side].std()) / 64 + 2 * text
        if best_cost is None or cost < best_cost:
            best, best_cost = (x, y, side, side), cost
    return best


def _hatch(mask, box, rng: Random) -> list[list[tuple[float, float]]]:
    """Diagonal shading lines inside a filled icon's ink, in image pixels."""
    x, y, side, _ = box
    size = mask.shape[0]
    gap = max(3, int(size * rng.uniform(0.06, 0.09)))
    lines = []
    for offset in range(-size, size, gap):
        run = []
        for i in range(size):
            j = i + offset
            if 0 <= j < size and mask[j, i]:
                run.append((x + side * i / size, y + side * j / size))
            elif run:
                if len(run) > 2:
                    lines.append(run)
                run = []
        if len(run) > 2:
            lines.append(run)
    return lines


def draw_sketch(image, icon: Icon, box: tuple[int, int, int, int], rng: Random) -> None:
    """Draw the icon as a wobbly pen sketch filling box, with a small random rotation, stretch and shear."""
    from PIL import ImageDraw  # noqa: PLC0415

    x, y, side, _ = box
    draw = ImageDraw.Draw(image)
    color, width = strokes.pen(rng, max(image.size))
    width = max(2, int(width * 0.8))
    angle = math.radians(rng.uniform(-7, 7))
    sx, sy, shear = rng.uniform(0.9, 1.1), rng.uniform(0.9, 1.1), rng.uniform(-0.08, 0.08)

    def to_px(px: float, py: float) -> tuple[float, float]:
        u, v = (px - 12) / 12, (py - 12) / 12
        u, v = u * sx + shear * v, v * sy
        u, v = u * math.cos(angle) - v * math.sin(angle), u * math.sin(angle) + v * math.cos(angle)
        return x + side / 2 + u * side / 2.2, y + side / 2 + v * side / 2.2

    for line in _polylines(icon):
        if len(line) < 2:
            continue
        points = strokes._wobble([to_px(*p) for p in line], rng, width * 0.35)  # noqa: SLF001
        strokes._stroke(draw, points, color, width, rng)  # noqa: SLF001
    if icon.style == "fill":
        mask = _mask(target_svg(icon, "#000000"), 64)
        if mask is not None:
            for line in _hatch(mask, (x + side * 0.05, y + side * 0.05, side * 0.9, side * 0.9), rng):
                strokes._stroke(draw, strokes._wobble(line, rng, width * 0.3), color, max(2, width - 1), rng)  # noqa: SLF001


def build_svg_episode(design: dict, icon: Icon, index: int, seed: int) -> dict:
    rng = Random(f"svg/{seed}/{design['id']}/{index}/{icon.source}/{icon.name}")
    base = compose(design).convert("RGB")
    box = _place(design, base, rng)
    color = accent_color(base, box)
    image = base.copy()
    draw_sketch(image, icon, box, rng)
    return {
        "id": f"svg-{design['id']}-{index}",
        "design": design["id"],
        "scene": design,
        "image": image,
        "instruction": rng.choice(INSTRUCTIONS),
        "edits": [
            {
                "op": "add_object",
                "box": list(box),
                "svg": target_svg(icon, color),
                "style": icon.style,
                "color": color,
                "icon": f"{icon.source}:{icon.name}",
            }
        ],  # fmt: skip
    }


def user_message(episode: dict) -> dict:
    return {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": episode.get("image_url") or image_data_url(episode["image"])}},
            {"type": "text", "text": episode["instruction"]},
        ],
    }


def play(episode: dict, policy, max_calls: int = 4) -> dict:
    """inspect_scene reads the layers; add_object records the object; a reply ends the request."""
    messages = [{"role": "system", "content": SVG_SYSTEM_PROMPT}, user_message(episode)]
    objects, calls, errors = [], 0, 0
    for _ in range(max_calls):
        message = policy(messages, SVG_TOOLS)
        messages.append(message)
        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            break
        for call in tool_calls:
            calls += 1
            name = call["function"]["name"]
            try:
                arguments = json.loads(call["function"].get("arguments") or "{}")
                if len(tool_calls) > 1:
                    raise ValueError("Make one tool call per message.")
                if name == "inspect_scene":
                    observation = inspect_scene(episode["scene"])
                elif name == "add_object":
                    if not isinstance(arguments, dict) or set(arguments) != {"x", "y", "width", "height", "svg"}:
                        raise ValueError("Pass x, y, width, height and svg.")
                    objects.append(arguments)
                    observation = {"ok": True}
                else:
                    raise ValueError("Use inspect_scene or add_object.")
            except (ValueError, json.JSONDecodeError) as error:
                observation = {"error": str(error)}
                errors += 1
            messages.append(
                {"role": "tool", "tool_call_id": call["id"], "name": name, "content": json.dumps(observation)}
            )
    return {"messages": messages, "objects": objects, "calls": calls, "errors": errors}


def _lab(hex_color: str) -> tuple[float, float, float]:
    r, g, b = (int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5))

    def lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = lin(r), lin(g), lin(b)
    x, y, z = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.9505, 0.2126 * r + 0.7152 * g + 0.0722 * b, (
        0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.089  # fmt: skip

    def f(t: float) -> float:
        return t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116

    return 116 * f(y) - 16, 500 * (f(x) - f(y)), 200 * (f(y) - f(z))


def _colors(svg_text: str) -> list[str]:
    found = re.findall(r"#[0-9a-fA-F]{6}\b", svg_text)
    found += [
        "#{:02x}{:02x}{:02x}".format(*map(int, m)) for m in re.findall(r"rgb\((\d+),\s*(\d+),\s*(\d+)\)", svg_text)
    ]
    return [c.lower() for c in found]


def _style(svg_text: str) -> str:
    head = svg_text[: svg_text.find(">") + 1] if ">" in svg_text else svg_text
    return "line" if 'fill="none"' in head or "stroke=" in head else "fill"


def _normalised(mask, out: int = 128):
    """The ink cropped to its bounding box, centred in a square and resized: position and scale no longer count
    (placement is graded on the box)."""
    import numpy as np  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    ys, xs = np.nonzero(mask)
    crop = mask[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    h, w = crop.shape
    side = max(h, w)
    square = np.zeros((side, side), dtype=bool)
    square[(side - h) // 2 : (side - h) // 2 + h, (side - w) // 2 : (side - w) // 2 + w] = crop
    return np.asarray(Image.fromarray(square.astype(np.uint8) * 255).resize((out, out))) > 127


def shape_f1(predicted: str, reference: str, size: int = 256, tolerance: int = 2) -> float | None:
    """Ink overlap of two SVGs, each normalised for position and scale, each allowed to miss by tolerance pixels.
    Calibrated on Tabler object icons (5 December): two random different icons score p90 0.70 and p99 0.85; the
    right icon shifted by half a unit and scaled by 0.94 scores 1.00. None when either doesn't render."""
    import numpy as np  # noqa: PLC0415
    from scipy.ndimage import binary_dilation  # noqa: PLC0415

    pred, ref = _mask(predicted, size), _mask(reference, size)
    if pred is None or ref is None or not pred.any() or not ref.any():
        return None
    pred, ref = _normalised(pred), _normalised(ref)
    kernel = np.ones((2 * tolerance + 1, 2 * tolerance + 1), dtype=bool)
    precision = (pred & binary_dilation(ref, kernel)).sum() / pred.sum()
    recall = (ref & binary_dilation(pred, kernel)).sum() / ref.sum()
    return float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0


def _iou(a: list[int], b: list[int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def grade(episode: dict, objects: list[dict]) -> dict:
    """One object expected: valid SVG on the drawn box, the reference shape, the accent colour and the style."""
    want = episode["edits"][0]
    result = {"success": False, "valid": False, "box_iou": 0.0, "shape_f1": None, "color_delta": None,
              "style_ok": False, "objects": len(objects)}  # fmt: skip
    if len(objects) != 1:
        return result
    got = objects[0]
    svg_text = str(got.get("svg", ""))
    f1 = shape_f1(svg_text, want["svg"])
    result["valid"] = f1 is not None
    result["shape_f1"] = round(f1, 4) if f1 is not None else None
    try:
        box = [int(got[k]) for k in ("x", "y", "width", "height")]
        result["box_iou"] = round(_iou(box, want["box"]), 4)
    except (KeyError, TypeError, ValueError):
        pass
    colors = _colors(svg_text)
    if colors:
        target = _lab(want["color"])
        result["color_delta"] = round(min(math.dist(_lab(c), target) for c in colors), 2)
    result["style_ok"] = _style(svg_text) == want["style"]
    result["success"] = bool(
        result["valid"] and result["box_iou"] >= BOX_IOU_PASS and f1 >= SHAPE_F1_PASS and result["style_ok"]
        and result["color_delta"] is not None and result["color_delta"] <= COLOR_DELTA_PASS
    )  # fmt: skip
    return result


def _words(icon: str) -> str:
    return icon.split(":", 1)[1].replace("-", " ")


def planned_policy(episode: dict):
    """The reference trajectory: inspect, add the reference object with a short plan, reply."""
    want = episode["edits"][0]
    x, y, w, h = want["box"]

    def respond(messages, _tools):
        step = sum(1 for m in messages if m["role"] == "assistant")
        if step == 0:
            return {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_0", "type": "function", "function": {"name": "inspect_scene", "arguments": "{}"}}]}  # fmt: skip
        if step == 1:
            style = "filled" if want["style"] == "fill" else "outline"
            plan = (f"Drawing from ({x}, {y}) to ({x + w}, {y + h}): a {_words(want['icon'])}, {style}, "
                    f"in the accent colour {want['color']}.")  # fmt: skip
            args = {"x": x, "y": y, "width": w, "height": h, "svg": want["svg"]}
            return {"role": "assistant", "content": plan, "tool_calls": [
                {"id": "call_1", "type": "function",
                 "function": {"name": "add_object", "arguments": json.dumps(args, separators=(",", ":"))}}]}  # fmt: skip
        return {"role": "assistant", "content": f"Done: added a {_words(want['icon'])}."}

    return respond


def eval_record(episode: dict) -> dict:
    scene = {**episode["scene"], "layers": [{k: v for k, v in layer.items() if k != "image"}
                                            for layer in episode["scene"]["layers"]]}  # fmt: skip
    return {"id": episode["id"], "instruction": episode["instruction"], "image_url": image_data_url(episode["image"]),
            "scene": scene, "edits": episode["edits"]}  # fmt: skip


def training_row(episode: dict, muse: bool = True) -> dict:
    """Halo's VLM SFT row; for Muse Glimmer the plan moves to reasoning_content, as build_data does."""
    played = play(episode, planned_policy(episode))
    if not grade(episode, played["objects"])["success"]:
        raise ValueError(f"Reference trajectory failed on {episode['id']}.")
    messages = []
    for message in played["messages"]:
        if isinstance(message.get("content"), list):
            message = {**message, "content": [
                {"type": "image", "image": p["image_url"]["url"]} if p["type"] == "image_url" else p
                for p in message["content"]]}  # fmt: skip
        if muse and message["role"] == "assistant" and message.get("tool_calls") and message.get("content"):
            message = {**message, "reasoning_content": message["content"], "content": None}
        messages.append(message)
    return {"id": episode["id"], "messages": json.dumps(messages), "tools": json.dumps(SVG_TOOLS)}
