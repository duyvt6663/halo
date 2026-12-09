"""Sketch-to-edit episodes on real designs: tools, gestures, grading with tolerances, and a planned policy."""

import base64
import io
import json
import math
from random import Random

from PIL import ImageChops

from . import grammar, markup, strokes
from .crello import compose
from .scene import (  # noqa: F401 - re-exported: callers import these from tasks
    CLEAN,
    FIELDS,
    POSITION_TOLERANCE,
    SIZE_TOLERANCE,
    NoRoom,
    _box,
    _center,
    _crosses,
    _note_spot,
    _on_canvas,
    _overlap,
    _xy,
    apply_ops,
    art_boxes,
    get_layer,
    grade_with_twins,
    inspect_scene,
    twins,
)

SYSTEM_PROMPT = (
    "You edit a layered design from the user's freehand sketch. The image shows the design with pen strokes on top. "
    "The strokes are instructions, not part of the design. An arrow moves the layer its tail starts on by the "
    "arrow's displacement, head minus tail. A rectangle drawn over a layer resizes that layer to fit the rectangle, "
    "keeping the layer's center. A cross or a scribble over a layer removes it. A curved arrow with a head at each "
    "end swaps the positions of the two layers it joins. Call inspect_scene to read layer IDs and boxes in image "
    "pixels, apply every edit in one apply_patches call, then reply in one short sentence. Change nothing else."
)
_OP = {
    "type": "object",
    "properties": {
        "op": {"type": "string", "enum": ["move", "resize", "remove", "swap"]},
        "id": {"type": "string"},
        "dx": {"type": "integer"},
        "dy": {"type": "integer"},
        "percent": {"type": "integer"},
        "with": {"type": "string"},
    },
    "required": ["op", "id"],
    "additionalProperties": False,
}
TOOLS = [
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
            "name": "apply_patches",
            "description": (
                "Apply edits in order as one step: move (dx, dy in pixels), resize (percent, around the center), "
                "remove, or swap (exchange the centers of id and with). If any edit is invalid, none is applied."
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
INSTRUCTIONS = (
    "Apply my sketch.",
    "Make the changes I marked.",
    "Please follow the marks on the design.",
    "Edit the design as sketched.",
    "Do what my pen marks say.",
    "Can you apply these edits?",
)


def _candidates(scene: dict) -> list[dict]:
    editable = [layer for layer in scene["layers"] if layer["editable"]]
    pool = [
        layer for layer in editable if all(_overlap(layer, other) <= 0.2 for other in editable if other is not layer)
    ]
    return [layer for layer in pool if _clear_target(scene, layer)] if CLEAN.get() else pool


_SEEN: dict[tuple, set] = {}


def _visible(scene: dict) -> set:
    """The editable layers that show in the composed design: removing one, with any stacked twin of it (scene.twins),
    changes at least 2% of its box by more than 24 levels (an empty picture, a layer hidden under another or one the
    colour of what lies beneath does not; a copy under its twin does, since the answer key takes either copy)."""
    key = (scene["id"], *((lay["id"], *_box(lay), hash(lay["image"])) for lay in scene["layers"]))
    if key not in _SEEN:
        if len(_SEEN) > 512:
            _SEEN.clear()
        full = compose(scene)
        seen = set()
        for layer in scene["layers"]:
            if not layer["editable"]:
                continue
            x0, y0 = max(0, layer["x"]), max(0, layer["y"])
            x1 = min(scene["width"], layer["x"] + layer["width"])
            y1 = min(scene["height"], layer["y"] + layer["height"])
            if x1 <= x0 or y1 <= y0:
                continue
            gone = {layer["id"], *twins(scene, layer["id"])}
            rest = compose({**scene, "layers": [other for other in scene["layers"] if other["id"] not in gone]})
            diff = ImageChops.difference(full.crop((x0, y0, x1, y1)), rest.crop((x0, y0, x1, y1)))
            changed = sum(diff.convert("L").point(lambda v: 255 if v > 24 else 0).histogram()[255:])
            if changed >= 0.02 * layer["width"] * layer["height"]:
                seen.add(layer["id"])
        _SEEN[key] = seen
    return _SEEN[key]


def _clear_target(scene: dict, layer: dict) -> bool:
    """A layer a clean build may edit: it shows. A layer with a stacked twin stays a target (owner, 9 December 2026):
    the answer key takes the edit on either copy (scene.grade_with_twins)."""
    return layer["id"] in _visible(scene)


def _clear_tails(scene: dict, layer: dict, dx: float, dy: float) -> list:
    """Clean builds: tails on a 5 by 5 grid over the middle 60% of layer whose arrow head (tail + (dx, dy)) lands on
    the canvas and clear of every other layer, so the arrow can't be read as pointing at one."""
    blocks = art_boxes(scene, (layer["id"],))
    inside = grammar._inside  # noqa: SLF001
    pad = 0.01 * max(scene["width"], scene["height"])
    x0, y0, x1, y1 = _box(layer)
    mx, my = (x1 - x0) * 0.2, (y1 - y0) * 0.2
    tails = []
    for i in range(5):
        for j in range(5):
            tail = (x0 + mx + (x1 - x0 - 2 * mx) * i / 4, y0 + my + (y1 - y0 - 2 * my) * j / 4)
            head = (tail[0] + dx, tail[1] + dy)
            on = 8 <= head[0] <= scene["width"] - 8 and 8 <= head[1] <= scene["height"] - 8
            if on and not any(inside(head, box, pad) for box in blocks):
                tails.append(tail)
    return tails


def _sample_op(scene: dict, layer: dict, kind: str, pool: list[dict], rng: Random) -> dict | None:
    long_side = max(scene["width"], scene["height"])
    if kind == "move":
        for _ in range(40):
            length = rng.uniform(0.1, 0.35) * long_side
            angle = rng.uniform(0, 6.2832)
            op = {
                "op": "move",
                "id": layer["id"],
                "dx": round(length * math.cos(angle)),
                "dy": round(length * math.sin(angle)),
            }
            if _on_canvas(get_layer(apply_ops(scene, [op]), layer["id"]), scene) and (
                not CLEAN.get() or _clear_tails(scene, layer, op["dx"], op["dy"])
            ):
                return op
        return None
    if kind == "resize":
        for _ in range(20):
            percent = rng.choice((55, 60, 65, 70, 75, 80, 125, 130, 140, 150, 160, 170))
            op = {"op": "resize", "id": layer["id"], "percent": percent}
            resized = get_layer(apply_ops(scene, [op]), layer["id"])
            if _on_canvas(resized, scene) and (not CLEAN.get() or _on_canvas(resized, scene, 1.0)):
                return op  # clean builds: the whole new box on the canvas, so a box or corner marks drawn at it show
        return None
    if kind == "remove":
        return (
            {"op": "remove", "id": layer["id"]}
            if layer["width"] * layer["height"] <= 0.3 * scene["width"] * scene["height"]
            else None
        )
    partners = [
        other
        for other in pool
        if other is not layer
        and other["kind"] == layer["kind"]
        and 0.33 <= (layer["width"] * layer["height"]) / (other["width"] * other["height"]) <= 3
        and ((_center(layer)[0] - _center(other)[0]) ** 2 + (_center(layer)[1] - _center(other)[1]) ** 2) ** 0.5
        >= 0.15 * long_side
    ]
    if not partners:
        return None
    op = {"op": "swap", "id": layer["id"], "with": rng.choice(partners)["id"]}
    swapped = apply_ops(scene, [op])
    if _on_canvas(get_layer(swapped, op["id"]), scene) and _on_canvas(get_layer(swapped, op["with"]), scene):
        return op
    return None


# Generator versions. v1 made the E07-E19 training data and the frozen test set; v2 (E17) draws tighter boxes, more
# multi-gesture requests and more swaps, and its plans state where each gesture starts and ends.
GENERATORS = {
    1: {"counts": (4, 4, 3), "kinds": (30, 27, 18, 25), "box_jitter": 1.2, "plan_points": False},
    2: {"counts": (3, 4, 4), "kinds": (30, 27, 12, 31), "box_jitter": 0.5, "plan_points": True},
    3: {
        "counts": (2, 3, 3, 2, 1),
        "kinds": (28, 27, 15, 30),
        "box_jitter": 0.5,
        "plan_points": True,
        "messy": True,
        "group_share": 0.3,
    },
    # v4 adds text, colour and style edits and text added on empty spots, on rich designs, under tool API 2 (markup).
    4: {
        "counts": (2, 3, 3, 2, 1),
        "kinds": (28, 27, 15, 30),
        "box_jitter": 0.5,
        "plan_points": True,
        "messy": True,
        "group_share": 0.35,
        "markup_share": 0.55,
        "add_share": 0.15,
        "api": 2,
        "markup_kinds": (20, 16, 12, 6, 6, 4, 6, 12),
    },
}
# v5, for v4.1's extra rows: v4's marks with the weights moved to what v4 got wrong most on fresh items (E27: swaps
# 67%, word edits 61%, a colour name alone 64%, italic notes 82%): swaps 42 of 100 layer edits (v4: 30), and word
# deletions, insertions, colour and italic up among the markup kinds. The test sets stay on v4.
GENERATORS[5] = {**GENERATORS[4], "kinds": (24, 22, 12, 42), "markup_kinds": (30, 14, 20, 4, 4, 6, 4, 14)}
# v6 (v4.2), after E16's human drawings: v4's marks, and on most layers grammar.py's referent-plus-action marks (an "X"
# with an arrow to the layer, "↓75%" by a circled layer, short arrows around it, a hex code by a boxed text, ...).
# actions weights remove, resize, color, style, move, swap; contrast_share adds a bare move arrow to a request that
# has an arrow meaning something else, when it has no move yet.
GENERATORS[6] = {**GENERATORS[4], "grammar_share": 0.7, "actions": (18, 30, 16, 16, 10, 10), "contrast_share": 0.8}


def _draw(scene: dict, ops: list[dict], rng: Random, version: int = 1):
    """Draw one gesture per edit over the composed design; return the image, the gesture notes, and each gesture's
    drawn points in image pixels (an arrow's tail and head, a box's corners, a swap's two ends)."""
    long_side = max(scene["width"], scene["height"])
    layer_img, pen = strokes.overlay((scene["width"], scene["height"]))
    color, width = strokes.pen(rng, long_side)
    notes, marks = [], []
    for op in ops:
        layer = get_layer(scene, op["id"])
        if rng.random() < 0.25:
            color, width = strokes.pen(rng, long_side)
        if op["op"] == "move":
            margin_x, margin_y = layer["width"] * 0.2, layer["height"] * 0.2
            tail = (
                rng.uniform(layer["x"] + margin_x, layer["x"] + layer["width"] - margin_x),
                rng.uniform(layer["y"] + margin_y, layer["y"] + layer["height"] - margin_y),
            )
            head = (tail[0] + op["dx"], tail[1] + op["dy"])
            strokes.arrow(pen, tail, head, color, width, rng)
            notes.append(f"arrow from {layer['label']} ({op['id']})")
            marks.append({"tail": tail, "head": head})
        elif op["op"] == "resize":
            target = get_layer(apply_ops(scene, [op]), op["id"])
            strokes.box(pen, _box(target), color, width, rng, GENERATORS[version]["box_jitter"])
            notes.append(f"box over {layer['label']} ({op['id']})")
            marks.append({"box": _box(target)})
        elif op["op"] == "remove":
            strokes.cross(pen, _box(layer), color, width, rng)
            notes.append(f"cross over {layer['label']} ({op['id']})")
            marks.append({})
        else:
            other = get_layer(scene, op["with"])
            strokes.swap(pen, _center(layer), _center(other), color, width, rng, (_box(layer), _box(other)))
            notes.append(f"two-headed arrow between {layer['label']} ({op['id']}) and {other['label']} ({op['with']})")
            marks.append({"ends": (_center(layer), _center(other))})
    image = compose(scene).convert("RGBA")
    image.alpha_composite(layer_img)
    return image.convert("RGB"), notes, marks


INSTRUCTIONS_V3 = INSTRUCTIONS + (
    "can you do these edits",
    "Follow my notes on the design.",
    "fix it like I marked pls",
    "Make the changes I drew, thanks!",
    "Apply my markup.",
    "Here are my edits.",
)
REMOVE_NOTES = ("delete", "remove", "del", "delete!")


def _inside_share(layer: dict, box) -> float:
    """The share of layer's area inside box."""
    x0, y0, x1, y1 = _box(layer)
    ix = max(0, min(x1, box[2]) - max(x0, box[0]))
    iy = max(0, min(y1, box[3]) - max(y0, box[1]))
    return ix * iy / max(1, (x1 - x0) * (y1 - y0))


def _union(layers: list[dict]) -> tuple[float, float, float, float]:
    boxes = [_box(layer) for layer in layers]
    return min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)


def expand(step: dict, scene: dict) -> list[dict]:
    """The per-layer edits of one gesture. A group gesture (generator v3) applies to each circled layer: the same move,
    removal, or a scale about the group's center (each layer resized, and its center moved away from the group's)."""
    if step["op"] in ("markup", "mark"):
        return step["edits"]
    if step["op"] != "group":
        return [step]
    if step["kind"] == "move":
        return [{"op": "move", "id": i, "dx": step["dx"], "dy": step["dy"]} for i in step["ids"]]
    if step["kind"] == "remove":
        return [{"op": "remove", "id": i} for i in step["ids"]]
    members = [get_layer(scene, i) for i in step["ids"]]
    x0, y0, x1, y1 = _union(members)
    gx, gy = (x0 + x1) / 2, (y0 + y1) / 2
    factor = step["percent"] / 100 - 1
    ops = []
    for layer in members:
        cx, cy = _center(layer)
        ops.append({"op": "resize", "id": layer["id"], "percent": step["percent"]})
        dx, dy = round((cx - gx) * factor), round((cy - gy) * factor)
        if dx or dy:
            ops.append({"op": "move", "id": layer["id"], "dx": dx, "dy": dy})
    return ops


GROUP_RING = (1.4, 1.48)  # v4's group circles: radii as multiples of the group's half sides


def _share_in_ellipse(box, center, rx: float, ry: float, steps: int = 8) -> float:
    """The share of box (sampled on a grid) inside the ellipse."""
    x0, y0, x1, y1 = box
    inside = 0
    for i in range(steps):
        for j in range(steps):
            x, y = x0 + (x1 - x0) * (i + 0.5) / steps, y0 + (y1 - y0) * (j + 0.5) / steps
            inside += ((x - center[0]) / max(rx, 1)) ** 2 + ((y - center[1]) / max(ry, 1)) ** 2 <= 1
    return inside / steps**2


def _ring_holds(scene: dict, group: list[dict]) -> bool:
    """v4: whatever circle GROUP_RING draws, every member is (90%) inside it and no other editable layer is (10%)
    inside it. Slack covers the pen's wobble, a lifted-and-restarted stroke and the stroke's own width."""
    x0, y0, x1, y1 = _union(group)
    center, hw, hh = ((x0 + x1) / 2, (y0 + y1) / 2), (x1 - x0) / 2, (y1 - y0) / 2
    slack = 3 * round(max(scene["width"], scene["height"]) * 0.011)
    low, high = GROUP_RING
    if any(_share_in_ellipse(_box(m), center, hw * low + 6 - slack, hh * low + 6 - slack) < 0.9 for m in group):
        return False
    return not any(
        _share_in_ellipse(_box(other), center, hw * high + 6 + slack, hh * high + 6 + slack) > 0.1
        for other in scene["layers"]
        if other["editable"] and all(other["id"] != m["id"] for m in group)
    )


def _sample_group(
    scene: dict, seed: dict, pool: list[dict], kind: str, rng: Random, strict: bool = False
) -> dict | None:
    """A group gesture: seed and its nearest free layers (2 to 4 in all), circled together, with no other editable
    layer inside the circle; the edit keeps every member on the canvas."""
    area = scene["width"] * scene["height"]
    editable = [layer for layer in scene["layers"] if layer["editable"]]
    near = sorted(
        (layer for layer in pool if layer is not seed), key=lambda layer: math.dist(_center(layer), _center(seed))
    )
    want = rng.choice((2, 3)) if kind == "resize" else rng.choice((2, 2, 3, 3, 4))
    group = [seed]
    for layer in near[:6]:
        if len(group) == want:
            break
        trial = group + [layer]
        x0, y0, x1, y1 = box = _union(trial)
        if (x1 - x0) * (y1 - y0) > 0.4 * area:
            continue
        if any(other not in trial and _inside_share(other, box) > 0.1 for other in editable):
            continue
        group = trial
    if len(group) < 2 or (strict and not _ring_holds(scene, group)):
        return None
    ids = [layer["id"] for layer in group]
    long_side = max(scene["width"], scene["height"])

    def fits(step):
        edited = apply_ops(scene, expand(step, scene))
        return all(_on_canvas(get_layer(edited, i), scene) for i in ids)

    if kind == "remove":
        x0, y0, x1, y1 = _union(group)
        return {"op": "group", "kind": "remove", "ids": ids} if (x1 - x0) * (y1 - y0) <= 0.35 * area else None
    for _ in range(30):
        if kind == "move":
            length, angle = rng.uniform(0.1, 0.3) * long_side, rng.uniform(0, math.tau)
            step = {"op": "group", "kind": "move", "ids": ids, "dx": round(length * math.cos(angle)),
                    "dy": round(length * math.sin(angle))}  # fmt: skip
        else:
            step = {
                "op": "group",
                "kind": "resize",
                "ids": ids,
                "percent": rng.choice((60, 70, 75, 80, 125, 130, 150)),
            }
        if fits(step):
            return step
    return None


def _percent_note(percent: int, rng: Random) -> str:
    """A resize written as a person would: the new size, the change, or a factor."""
    forms = [f"{percent}%", f"+{percent - 100}%" if percent > 100 else f"-{100 - percent}%"]
    if percent == 150:
        forms.append("x1.5")
    return rng.choice(forms)


def _write_note(pen, scene: dict, rect, text: str, style: tuple, rng: Random, avoid: list) -> None:
    """Handwrite text beside rect; style is (text height, font, pen color, pen width)."""
    height, font, color, width = style
    spot = _note_spot(scene, rect, strokes.text_width(text, height, font), height, avoid)
    strokes.write(pen, text, spot, height, color, width, rng, font)


def _draw_group(pen, scene: dict, op: dict, style: tuple, rng: Random, avoid: list) -> dict:
    """A circle around the group, then an arrow leaving it (move), the size written beside it (resize), or a cross over
    it or "delete" written beside it (remove). Returns the gesture's mark."""
    _, _, color, width = style
    box = _union([get_layer(scene, i) for i in op["ids"]])
    gx, gy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    rx, ry = strokes.circle(pen, box, color, width, rng, op.get("ring"))
    ring = (gx - rx, gy - ry, gx + rx, gy + ry)
    if op["kind"] == "move":
        angle = math.atan2(op["dy"], op["dx"])
        tail = (gx + rx * math.cos(angle), gy + ry * math.sin(angle))
        head = (tail[0] + op["dx"], tail[1] + op["dy"])
        if not (0 <= head[0] <= scene["width"] and 0 <= head[1] <= scene["height"]):
            tail = (gx, gy)  # an arrow from the middle of the circle when one from its edge would leave the canvas
            head = (gx + op["dx"], gy + op["dy"])
        strokes.arrow_v3(pen, tail, head, color, width, rng)
        return {"shape": "group circle and arrow", "tail": tail, "head": head}
    if op["kind"] == "resize":
        text = _percent_note(op["percent"], rng)
        _write_note(pen, scene, ring, text, style, rng, avoid)
        return {"shape": "group circle and note", "note": text}
    if rng.random() < 0.5:
        strokes.cross(pen, ring, color, width, rng)
        return {"shape": "group circle and cross"}
    text = rng.choice(REMOVE_NOTES)
    _write_note(pen, scene, ring, text, style, rng, avoid)
    return {"shape": "group circle and note", "note": text}


class NoInk(ValueError):
    """A gesture left no ink on the canvas (v4 checks each one), so its edit can't be read from the image."""


def _inked(overlay, before: int) -> int:
    now = sum(overlay.getchannel("A").histogram()[1:])
    if now <= before:
        raise NoInk("a gesture drew nothing on the canvas")
    return now


def _draw_v3(scene: dict, ops: list[dict], rng: Random, check_ink: bool = False):
    """Generator v3: the same exact edits, drawn the many ways people mark them up. Moves are straight or strongly
    curved arrows, or a circle around the layer with an arrow leaving it; resizes are boxes, corner marks, or a circle
    with the size written beside it; removes are crosses, lines through, scribbles, or a circle with "delete" written;
    swaps are a two-headed arrow, two arrows, or two circles with "swap" written. Strokes are sometimes lifted and
    restarted or traced twice. Arrows keep v1's meaning: the layer moves by head minus tail."""
    long_side = max(scene["width"], scene["height"])
    layer_img, pen = strokes.overlay((scene["width"], scene["height"]))
    pen_color, width = strokes.pen(rng, long_side)
    feet = [_footprint(scene, op) for op in ops]
    notes, marks = [], []
    inked = 0
    clean = CLEAN.get()
    backdrop = compose(scene) if clean else None
    for number, op in enumerate(ops):
        if check_ink and number:
            inked = _inked(layer_img, inked)  # the previous gesture's ink
        avoid = feet[:number] + feet[number + 1 :]
        if rng.random() < 0.25:
            pen_color, width = strokes.pen(rng, long_side)
        color = pen_color
        if clean and op["op"] != "mark":  # grammar.draw picks its own; the others now stand out too
            color = grammar.contrast_pen(backdrop, feet[number], color, rng)
        font = rng.choice(("futural", "scripts"))
        text_height = rng.uniform(0.035, 0.06) * long_side
        if op["op"] == "markup":
            notes.append(f"{op['kind'].replace('_', ' ')} on {op.get('id', 'an empty spot')}")
            marks.append(markup.draw(pen, scene, op, (text_height, font, color, width), rng, avoid))
            continue
        if op["op"] == "mark":  # v6: a referent and an action (grammar.py)
            notes.append(f"{op['action']} mark on {op['id']}")
            if backdrop is None:
                backdrop = compose(scene)  # v6 picks a pen that stands out from what lies under each mark
            marks.append(grammar.draw(pen, scene, op, (text_height, font, color, width), rng, backdrop))
            continue
        if op["op"] == "group":
            notes.append(f"circle around {len(op['ids'])} layers ({', '.join(op['ids'])}): {op['kind']} them")
            marks.append(_draw_group(pen, scene, op, (text_height, font, color, width), rng, avoid))
            continue
        layer = get_layer(scene, op["id"])
        cx, cy = _center(layer)

        if op["op"] == "move":
            shape = rng.choices(("arrow", "curved arrow", "circle and arrow"), weights=(4, 3, 3))[0]
            tail = None
            if shape == "circle and arrow":
                _, rx, ry = strokes.lasso_path(_box(layer), Random(rng.random()))
                angle = math.atan2(op["dy"], op["dx"])
                tail = (cx + rx * math.cos(angle), cy + ry * math.sin(angle))
                head = (tail[0] + op["dx"], tail[1] + op["dy"])
                pad = 0.01 * long_side
                if not (0 <= head[0] <= scene["width"] and 0 <= head[1] <= scene["height"]) or (
                    clean and any(grammar._inside(head, box, pad) for box in art_boxes(scene, (layer["id"],)))  # noqa: SLF001
                ):
                    shape, tail = "arrow", None
                else:
                    strokes.circle(pen, _box(layer), color, width, rng)
            if tail is None and clean and (tails := _clear_tails(scene, layer, op["dx"], op["dy"])):
                tail = rng.choice(tails)
            if tail is None:
                mx, my = layer["width"] * 0.2, layer["height"] * 0.2
                tail = (rng.uniform(layer["x"] + mx, layer["x"] + layer["width"] - mx),
                        rng.uniform(layer["y"] + my, layer["y"] + layer["height"] - my))  # fmt: skip
            head = (tail[0] + op["dx"], tail[1] + op["dy"])
            bend = rng.choice((-1, 1)) * rng.uniform(0.25, 0.45) if shape == "curved arrow" else None
            strokes.arrow_v3(pen, tail, head, color, width, rng, bend)
            notes.append(f"{shape} from {layer['label']} ({op['id']})")
            marks.append({"shape": shape, "tail": tail, "head": head})
        elif op["op"] == "resize":
            target = _box(get_layer(apply_ops(scene, [op]), op["id"]))
            shape = rng.choices(("box", "corner marks", "circle and note"), weights=(35, 30, 35))[0]
            if shape == "circle and note":
                text = _percent_note(op["percent"], rng)
                rx, ry = strokes.circle(pen, _box(layer), color, width, rng)
                _write_note(
                    pen,
                    scene,
                    (cx - rx, cy - ry, cx + rx, cy + ry),
                    text,
                    (text_height, font, color, width),
                    rng,
                    avoid,
                )
                marks.append({"shape": shape, "note": text})
            else:
                if shape == "box":
                    strokes.box(pen, target, color, width, rng, 0.5)
                else:
                    strokes.brackets(pen, target, color, width, rng)
                marks.append({"shape": shape, "box": target})
            notes.append(f"{shape} over {layer['label']} ({op['id']})")
        elif op["op"] == "remove":
            shape = rng.choices(("cross", "line through", "scribble", "circle and note"), weights=(4, 2, 2, 2))[0]
            if shape == "circle and note":
                text = rng.choice(REMOVE_NOTES)
                rx, ry = strokes.circle(pen, _box(layer), color, width, rng)
                _write_note(
                    pen,
                    scene,
                    (cx - rx, cy - ry, cx + rx, cy + ry),
                    text,
                    (text_height, font, color, width),
                    rng,
                    avoid,
                )
                marks.append({"shape": shape, "note": text})
            else:
                {"cross": strokes.cross, "line through": strokes.strike, "scribble": strokes.scribble}[shape](
                    pen, _box(layer), color, width, rng
                )
                marks.append({"shape": shape})
            notes.append(f"{shape} over {layer['label']} ({op['id']})")
        else:
            other = get_layer(scene, op["with"])
            first, second = _center(layer), _center(other)
            shape = rng.choices(("two-headed arrow", "two arrows", "circles and note"), weights=(5, 2.5, 2.5))[0]
            if shape == "two-headed arrow":
                strokes.swap(pen, first, second, color, width, rng, (_box(layer), _box(other)))
                marks.append({"shape": shape, "ends": (first, second)})
            elif shape == "two arrows":
                bend = rng.uniform(0.2, 0.4)
                strokes.arrow_v3(pen, first, second, color, width, rng, bend)
                strokes.arrow_v3(pen, second, first, color, width, rng, bend)
                marks.append({"shape": shape, "ends": (first, second)})
            else:
                strokes.circle(pen, _box(layer), color, width, rng)
                strokes.circle(pen, _box(other), color, width, rng)
                if rng.random() < 0.5:
                    strokes.hand(
                        pen, strokes._wobble(strokes._line(first, second), rng, width * 0.6), color, width, rng
                    )  # noqa: SLF001
                mid = ((first[0] + second[0]) / 2, (first[1] + second[1]) / 2)
                w = strokes.text_width("swap", text_height, font)
                spot = (min(max(4, mid[0] - w / 2), scene["width"] - w - 4),
                        min(max(4, mid[1] - text_height * 1.6), scene["height"] - text_height - 4))  # fmt: skip
                if clean:  # by the middle of the pair, off every other layer
                    spot = _note_spot(scene, (mid[0] - 1, mid[1] - 1, mid[0] + 1, mid[1] + 1), w, text_height, avoid,
                                      rng, (op["id"], op["with"]))  # fmt: skip
                strokes.write(pen, "swap", spot, text_height, color, width, rng, font)
                marks.append({"shape": shape, "note": "swap"})
            notes.append(f"{shape} between {layer['label']} ({op['id']}) and {other['label']} ({op['with']})")
    if check_ink and ops:
        _inked(layer_img, inked)
    image = (backdrop if backdrop is not None else compose(scene)).convert("RGBA")
    image.alpha_composite(layer_img)
    return image.convert("RGB"), notes, marks


def _footprint(scene: dict, op: dict) -> tuple[float, float, float, float]:
    """The area a gesture's strokes cover, so two gestures in one request never cross."""
    if op["op"] == "markup":
        return markup.footprint(scene, op)
    if op["op"] == "mark":
        return grammar.footprint(scene, op)
    if op["op"] == "group":
        feet = [_footprint(scene, each) for each in expand(op, scene)]
        x0, y0 = min(f[0] for f in feet), min(f[1] for f in feet)
        x1, y1 = max(f[2] for f in feet), max(f[3] for f in feet)
        mx, my = (x1 - x0) * 0.15, (y1 - y0) * 0.15  # the circle around the group
        return x0 - mx, y0 - my, x1 + mx, y1 + my
    layer = get_layer(scene, op["id"])
    x0, y0, x1, y1 = _box(layer)
    if op["op"] == "move":
        x0, y0 = min(x0, x0 + op["dx"]), min(y0, y0 + op["dy"])
        x1, y1 = max(x1, x1 + op["dx"]), max(y1, y1 + op["dy"])
    elif op["op"] == "resize":
        nx0, ny0, nx1, ny1 = _box(get_layer(apply_ops(scene, [op]), op["id"]))
        x0, y0, x1, y1 = min(x0, nx0), min(y0, ny0), max(x1, nx1), max(y1, ny1)
    elif op["op"] == "swap":
        ox0, oy0, ox1, oy1 = _box(get_layer(scene, op["with"]))
        x0, y0, x1, y1 = min(x0, ox0), min(y0, oy0), max(x1, ox1), max(y1, oy1)
    pad = 0.01 * max(scene["width"], scene["height"])
    return x0 - pad, y0 - pad, x1 + pad, y1 + pad


def build_episode(
    design: dict,
    index: int,
    seed: int,
    edits: int | None = None,
    version: int = 1,
    exact: bool = False,
    clean: bool = False,
) -> dict | None:
    """One request on one design (_episode); clean turns on the generator fixes of 9 December 2026 (scene.CLEAN)."""
    token = CLEAN.set(clean)
    try:
        if not clean:
            return _episode(design, index, seed, edits, version, exact, clean)
        for retry in range(4):  # a request whose note finds no clear spot gives way to another on the same design
            try:
                return _episode(design, index, seed, edits, version, exact, clean, retry)
            except NoRoom:
                continue
        return None
    finally:
        CLEAN.reset(token)


def _episode(
    design: dict, index: int, seed: int, edits: int | None, version: int, exact: bool, clean: bool, retry: int = 0
) -> dict | None:
    """One request on one design: 1 to 3 gestures (1 to 5 in generator v3) on distinct layers, an image, and the reference edits.
    exact (generator v6's test files) leaves out the marks that don't fix their edit: resizes with no size written."""
    gen = GENERATORS[version]
    # clean: each generator its own stream (v4.2's mix held 787 rows that generators 4 and 6 drew alike from one seed)
    rng = Random(
        f"{seed}/{design['id']}/{index}" + (f"/g{version}" if clean else "") + (f"/r{retry}" if retry else "")
    )
    count = edits or rng.choices(range(1, len(gen["counts"]) + 1), weights=gen["counts"])[0]
    pool = _candidates(design)
    rng.shuffle(pool)
    if gen.get("markup_share"):  # text edits also reach texts that overlap other layers; only markup applies to them
        extra = [
            layer for layer in design["layers"] if layer["editable"] and layer["kind"] == "text" and layer not in pool
            and (not clean or _clear_target(design, layer))
        ]  # fmt: skip
        rng.shuffle(extra)
        pool = pool + [{**layer, "_markup_only": True} for layer in extra]
    ops, used = [], set()
    if gen.get("api") == 2 and not design.get("rich"):
        raise ValueError("generator v4 needs rich designs: crello.iter_designs(..., rich=True)")
    if gen.get("add_share") and rng.random() < gen["add_share"]:
        step = markup.sample_add(design, rng)
        if step is not None:
            ops.append(step)
    for layer in pool:
        if len(ops) == count:
            break
        if layer["id"] in used:
            continue
        op = None
        if gen.get("grammar_share") and not layer.get("_markup_only") and rng.random() < gen["grammar_share"]:
            op = _sample_mark(design, layer, ops, pool, used, gen, rng, exact)
            if op is not None:
                ops.append(op)
                used |= {op["id"], op.get("with", op["id"])}
                _add_contrast(design, ops, pool, used, gen, rng, exact)
                continue
        if gen.get("markup_share") and rng.random() < gen["markup_share"]:
            for _ in range(3):  # word edits need a text Tesseract could place: try other kinds before giving up
                kind = rng.choices(markup.TEXT_KINDS, weights=gen["markup_kinds"])[0]
                op = markup.sample(design, layer, kind, rng)
                if op is not None:
                    break
            if op is not None and (
                any(_crosses(_footprint(design, op), _footprint(design, other)) for other in ops)
                or sum(len(expand(each, design)) for each in [*ops, op]) > 8
            ):
                op = None
            if op is not None:
                ops.append(op)
                used |= {op["id"], op.get("source", op["id"])}
                continue
        if layer.get("_markup_only"):
            continue
        if gen.get("group_share") and rng.random() < gen["group_share"]:  # v1 and v2 draw no number here
            kind = rng.choices(("move", "resize", "remove"), weights=(4, 3, 3))[0]
            strict = gen.get("api") == 2  # v4: the drawn circle must hold the group and nothing else
            op = _sample_group(
                design,
                layer,
                [p for p in pool if p["id"] not in used and not p.get("_markup_only")],
                kind,
                rng,
                strict,
            )
            if op is not None and strict:
                op["ring"] = GROUP_RING
            if op is not None and (
                any(_crosses(_footprint(design, op), _footprint(design, other)) for other in ops)
                or sum(len(expand(each, design)) for each in [*ops, op]) > 8
            ):
                op = None
            if op is not None:
                ops.append(op)
                used |= set(op["ids"])
                continue
        for _ in range(3 if gen.get("messy") else 1):  # v3 tries other kinds before giving a layer up
            kind = rng.choices(("move", "resize", "remove", "swap"), weights=gen["kinds"])[0]
            op = _sample_op(
                design, layer, kind, [p for p in pool if p["id"] not in used and not p.get("_markup_only")], rng
            )
            if op is not None and not any(
                _crosses(_footprint(design, op), _footprint(design, other)) for other in ops
            ):
                break
            op = None
        if op is None:
            continue
        if sum(len(expand(each, design)) for each in [*ops, op]) > 8:
            continue
        ops.append(op)
        used |= {op["id"], op.get("with", op["id"])}
    if not ops:
        return None  # a design with no editable layer that fits a gesture
    if gen.get("messy"):
        try:
            image, notes, marks = _draw_v3(design, ops, rng, check_ink=gen.get("api") == 2)
        except NoInk:
            return None  # v4: a mark fell off the canvas
    else:
        image, notes, marks = _draw(design, ops, rng, version)
    instruction = rng.choice(INSTRUCTIONS_V3 if gen.get("messy") else INSTRUCTIONS)
    return {
        "id": f"{design['id']}-{index}",
        "design": design["id"],
        "title": design["title"],
        "scene": design,
        "image": image,
        "instruction": instruction,
        "edits": [edit for op in ops for edit in expand(op, design)],
        "steps": ops if gen.get("messy") else None,  # v3: one item per gesture; a group gesture holds several edits
        "api": gen.get("api", 1),
        "gestures": notes,
        "marks": marks if gen["plan_points"] else None,
    }


def _fits(design: dict, op: dict, ops: list[dict]) -> bool:
    """A new gesture's ink stays clear of the others', and the request keeps to apply_patches' 8 edits."""
    return not any(_crosses(_footprint(design, op), _footprint(design, other)) for other in ops) and (
        sum(len(expand(each, design)) for each in [*ops, op]) <= 8
    )


def _add_contrast(design: dict, ops: list, pool: list, used: set, gen: dict, rng: Random, exact: bool) -> None:
    """v6: when a gesture's arrow means something other than a move and the request has no move yet, add (at
    contrast_share) a bare move arrow on another layer, so the model must read both ends of every arrow."""
    if (
        not grammar.has_arrow(ops[-1])
        or any(grammar.is_move(op) for op in ops)
        or rng.random() >= gen["contrast_share"]
    ):
        return
    feet = [_footprint(design, other) for other in ops]
    for layer in pool:
        if layer["id"] in used or layer.get("_markup_only"):
            continue
        op = grammar.sample(design, layer, "move", [], rng, feet, exact, {"move": "bare"})
        if op is not None and _fits(design, op, ops):
            ops.append(op)
            used.add(op["id"])
            return


def _sample_mark(design: dict, layer: dict, ops: list, pool: list, used: set, gen: dict, rng: Random, exact: bool):
    """A v6 gesture (grammar.py) on layer: up to three actions tried, each laid out clear of the request's others."""
    free = [p for p in pool if p["id"] not in used and not p.get("_markup_only")]
    feet = [_footprint(design, other) for other in ops]
    for _ in range(3):
        action = rng.choices(grammar.ACTIONS, weights=gen["actions"])[0]
        op = grammar.sample(design, layer, action, free, rng, feet, exact)
        if op is not None and _fits(design, op, ops):
            return op
    return None


def grade(episode: dict, scene: dict | None) -> dict:
    """Each edit within tolerance, and every other layer exactly as it was; an edit may land on a stacked twin of its
    layer instead (scene.grade_with_twins)."""
    if episode.get("api", 1) == 2:
        return markup.grade(episode, scene)
    return grade_with_twins(_grade_v1, episode, scene)


def _grade_v1(episode: dict, scene: dict | None) -> dict:
    """API 1: each edit within tolerance, and every other layer exactly as it was."""
    expected = apply_ops(episode["scene"], episode["edits"])
    original = episode["scene"]
    tolerance = POSITION_TOLERANCE * max(original["width"], original["height"])
    targets = {op["id"] for op in episode["edits"]} | {op["with"] for op in episode["edits"] if "with" in op}
    results = []
    for op in episode["edits"]:
        ids = [op["id"]] + ([op["with"]] if "with" in op else [])
        ok = scene is not None
        for layer_id in ids:
            want, got = get_layer(expected, layer_id), get_layer(scene, layer_id) if scene else None
            if want is None:
                ok = ok and got is None
                continue
            if got is None:
                ok = False
                continue
            (wx, wy), (gx, gy) = _center(want), _center(got)
            ok = ok and ((wx - gx) ** 2 + (wy - gy) ** 2) ** 0.5 <= tolerance
            ok = ok and all(abs(got[k] - want[k]) <= SIZE_TOLERANCE * want[k] + 2 for k in ("width", "height"))
        results.append(ok)
    untouched = scene is not None and [
        {k: v for k, v in layer.items() if k != "image"} for layer in scene["layers"] if layer["id"] not in targets
    ] == [
        {k: v for k, v in layer.items() if k != "image"} for layer in original["layers"] if layer["id"] not in targets
    ]
    return {"success": all(results) and untouched, "edits": results, "unrelated_unchanged": untouched}


def image_data_url(image) -> str:
    """JPEG at quality 90, the same encoding for training rows, evaluation and the demo."""
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def user_message(episode: dict) -> dict:
    return {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": episode.get("image_url") or image_data_url(episode["image"])}},
            {"type": "text", "text": episode["instruction"]},
        ],
    }


def _api(episode: dict, prompt: int | None = None) -> tuple:
    """The system prompt, tools, inspect_scene and apply_ops an episode is played with: API 1, or markup's API 2. The
    prompt version (markup.PROMPTS: 4, API 2's first, or 6, which reads each mark by its context) is prompt, else the
    episode's own "prompt", else API 2's first."""
    version = prompt or episode.get("prompt")
    if episode.get("api", 1) == 2:
        return markup.system_prompt(version), markup.TOOLS, markup.inspect_scene, markup.apply_ops
    if version is not None:
        raise ValueError(f"prompt {version} is an API 2 prompt; this episode is under API 1")
    return SYSTEM_PROMPT, TOOLS, inspect_scene, apply_ops


def play(episode: dict, policy, max_calls: int = 6, prompt: int | None = None) -> dict:
    """Run a policy: inspect_scene and apply_patches act on a draft; a reply ends the request and keeps it. prompt
    picks API 2's system prompt version (default: the episode's own, else API 2's first)."""
    prompt, tools, inspect, apply = _api(episode, prompt)
    messages = [{"role": "system", "content": prompt}, user_message(episode)]
    draft, calls, errors = episode["scene"], 0, 0
    final = None
    for _ in range(max_calls):
        message = policy(messages, tools)
        messages.append(message)
        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            final = draft
            break
        for call in tool_calls:
            calls += 1
            name = call["function"]["name"]
            try:
                arguments = json.loads(call["function"].get("arguments") or "{}")
                if len(tool_calls) > 1:
                    raise ValueError("Make one tool call per message.")
                if name == "inspect_scene":
                    observation = inspect(draft)
                elif name == "apply_patches":
                    if not isinstance(arguments, dict) or set(arguments) != {"ops"}:
                        raise ValueError('Pass {"ops": [...]}.')
                    draft = apply(draft, arguments["ops"])
                    observation = {"ok": True, "applied": len(arguments["ops"])}
                else:
                    raise ValueError("Use inspect_scene or apply_patches.")
            except (ValueError, json.JSONDecodeError) as error:
                observation = {"error": str(error)}
                errors += 1
            messages.append(
                {"role": "tool", "tool_call_id": call["id"], "name": name, "content": json.dumps(observation)}
            )
    return {"messages": messages, "scene": final, "calls": calls, "errors": errors}


def _call(name: str, arguments: dict, call_id: str, content: str | None = None) -> dict:
    return {
        "role": "assistant",
        "content": content,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments, separators=(",", ":"))},
            }
        ],
    }


def _describe(op: dict, scene: dict, mark: dict | None = None) -> str:
    """One gesture of the plan. With its drawn points (generator v2), the plan says where the gesture starts and ends,
    in image pixels, before the edit it reads (I15)."""
    if op["op"] == "markup":
        return markup.describe(op, scene, mark)
    if op["op"] == "mark":
        return grammar.describe(op, scene, mark)
    if op["op"] == "group":
        names = ", ".join(f"the {get_layer(scene, i)['label']} ({i})" for i in op["ids"])
        note = mark.get("note")
        if op["kind"] == "move":
            return (f"Circle around {names}, and an arrow from {_xy(mark['tail'])} to {_xy(mark['head'])}: "
                    f"move each by ({op['dx']}, {op['dy']}).")  # fmt: skip
        if op["kind"] == "remove":
            how = f'with "{note}" written' if note else "crossed out"
            return f"Circle around {names}, {how}: remove each."
        x0, y0, x1, y1 = _union([get_layer(scene, i) for i in op["ids"]])
        moves = ", ".join(f"{e['id']} by ({e['dx']}, {e['dy']})" for e in expand(op, scene) if e["op"] == "move")
        return (f'Circle around {names} with "{note}" written: scale the group to {op["percent"]}% about its center '
                f"{_xy(((x0 + x1) / 2, (y0 + y1) / 2))}: resize each to {op['percent']}%"
                + (f" and move {moves}." if moves else "."))  # fmt: skip
    label = get_layer(scene, op["id"])["label"]
    shape = (mark or {}).get("shape")
    if shape:
        name, note = shape[0].upper() + shape[1:], mark.get("note")
        if op["op"] == "move":
            return (f"{name} from {_xy(mark['tail'])} to {_xy(mark['head'])} on the {label} ({op['id']}): "
                    f"move by ({op['dx']}, {op['dy']}).")  # fmt: skip
        if op["op"] == "resize":
            if note:
                return f'Circle around the {label} ({op["id"]}) with "{note}" written: resize to {op["percent"]}%.'
            x0, y0, x1, y1 = mark["box"]
            return (f"{name} from {_xy((x0, y0))} to {_xy((x1, y1))} over the {label} ({op['id']}): "
                    f"resize to {op['percent']}%.")  # fmt: skip
        if op["op"] == "remove":
            if note:
                return f'Circle around the {label} ({op["id"]}) with "{note}" written: remove.'
            return f"{name} over the {label} ({op['id']}): remove."
        other = get_layer(scene, op["with"])["label"]
        if note:
            return (f'Circles around the {label} ({op["id"]}) and the {other} ({op["with"]}) with "swap" written: '
                    "swap.")  # fmt: skip
        return (f"{name} from {_xy(mark['ends'][0])} to {_xy(mark['ends'][1])} between the {label} ({op['id']}) "
                f"and the {other} ({op['with']}): swap.")  # fmt: skip
    if op["op"] == "move":
        where = f" from {_xy(mark['tail'])} to {_xy(mark['head'])}" if mark else ""
        return f"Arrow{where} on the {label} ({op['id']}): move by ({op['dx']}, {op['dy']})."
    if op["op"] == "resize":
        if mark:
            x0, y0, x1, y1 = mark["box"]
            return (f"Box from {_xy((x0, y0))} to {_xy((x1, y1))} over the {label} ({op['id']}): "
                    f"resize to {op['percent']}%.")  # fmt: skip
        return f"Box over the {label} ({op['id']}): resize to {op['percent']}%."
    if op["op"] == "remove":
        return f"Cross over the {label} ({op['id']}): remove."
    other = get_layer(scene, op["with"])["label"]
    where = f" from {_xy(mark['ends'][0])} to {_xy(mark['ends'][1])}" if mark else ""
    return f"Two-headed arrow{where} between the {label} ({op['id']}) and the {other} ({op['with']}): swap."


def planned_policy(episode: dict):
    """The reference trajectory: inspect, apply every gesture in one call with a short plan, reply."""
    verbs = {"move": "moved", "resize": "resized", "remove": "removed", "swap": "swapped"}

    def respond(messages, _tools):
        step = sum(1 for message in messages if message["role"] == "assistant")
        if step == 0:
            return _call("inspect_scene", {}, "call_0")
        if step == 1:
            steps = episode.get("steps") or episode["edits"]
            marks = episode.get("marks") or [None] * len(steps)
            plan = " ".join(_describe(op, episode["scene"], mark) for op, mark in zip(steps, marks, strict=True))
            return _call("apply_patches", {"ops": episode["edits"]}, "call_1", plan)

        def labels(op):
            ids = op["ids"] if op["op"] == "group" else [op["id"]]
            return " and the ".join(get_layer(episode["scene"], i)["label"] for i in ids)

        def said(op):
            if op["op"] == "mark":
                return grammar.said(op, episode["scene"])
            if op["op"] == "markup":
                return f'added "{op["text"]}"' if op["kind"] == "add_text" else f"edited the {labels(op)}"
            return f"{verbs[op.get('kind', op['op'])]} the {labels(op)}"

        done = ", ".join(said(op) for op in episode.get("steps") or episode["edits"])
        return {"role": "assistant", "content": f"Done: {done}."}

    return respond


def _without_pixels(scene: dict) -> dict:
    return {**scene, "layers": [{k: v for k, v in layer.items() if k != "image"} for layer in scene["layers"]]}


def eval_record(episode: dict) -> dict:
    """An episode as JSON: the request image as a data URL, and layer geometry without the layers' own pixels."""
    return {
        "id": episode["id"],
        "instruction": episode["instruction"],
        "image_url": image_data_url(episode["image"]),
        "scene": _without_pixels(episode["scene"]),
        "edits": episode["edits"],
        **({"api": 2} if episode.get("api", 1) == 2 else {}),
        **({"prompt": episode["prompt"]} if episode.get("prompt") else {}),
    }


def training_row(episode: dict) -> dict:
    """Halo's VLM SFT row: messages and tools as JSON strings, with the image part in the user turn."""
    played = play(episode, planned_policy(episode))
    if not grade(episode, played["scene"])["success"]:
        raise ValueError(f"Reference trajectory failed on {episode['id']}.")
    messages = []
    for message in played["messages"]:
        if isinstance(message.get("content"), list):
            content = [
                {"type": "image", "image": part["image_url"]["url"]} if part["type"] == "image_url" else part
                for part in message["content"]
            ]
            message = {**message, "content": content}
        messages.append(message)
    return {"id": episode["id"], "messages": json.dumps(messages), "tools": json.dumps(_api(episode)[1])}
