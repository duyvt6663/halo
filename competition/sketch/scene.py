"""Layered scenes and API 1's edits on them: layer lookup and geometry, apply_patches (move, resize, remove, swap),
inspect_scene, the grading tolerances, and where a handwritten note fits beside a mark. tasks.py (episodes) and
markup.py (tool API 2) both build on it."""

from contextvars import ContextVar
from copy import deepcopy
from itertools import islice, product
from random import Random

FIELDS = {
    "move": {"op", "id", "dx", "dy"},
    "resize": {"op", "id", "percent"},
    "remove": {"op", "id"},
    "swap": {"op", "id", "with"},
}


POSITION_TOLERANCE = 0.03  # of the canvas's long side


SIZE_TOLERANCE = 0.12


def get_layer(scene: dict, layer_id: str) -> dict | None:
    return next((layer for layer in scene["layers"] if layer["id"] == layer_id), None)


def _center(layer: dict) -> tuple[float, float]:
    return layer["x"] + layer["width"] / 2, layer["y"] + layer["height"] / 2


def apply_ops(scene: dict, ops: object) -> dict:
    """Return the edited scene, or raise ValueError and leave it unchanged."""
    if not isinstance(ops, list) or not 1 <= len(ops) <= 8:
        raise ValueError("Pass ops as a list of 1 to 8 edits.")
    result = deepcopy(scene)
    for number, op in enumerate(ops, start=1):
        try:
            if (
                not isinstance(op, dict)
                or not isinstance(op.get("op"), str)
                or op["op"] not in FIELDS
                or set(op) != FIELDS[op["op"]]
            ):
                raise ValueError("use exactly the fields of one move, resize, remove or swap")
            layer = get_layer(result, op["id"])
            if layer is None or not layer["editable"]:
                raise ValueError(f"{op['id']} is not an editable layer; call inspect_scene")
            if any(type(op[key]) is not int for key in ("dx", "dy", "percent") if key in op):
                raise ValueError("use integers")
            if op["op"] == "move":
                layer["x"] += op["dx"]
                layer["y"] += op["dy"]
            elif op["op"] == "resize":
                if not 20 <= op["percent"] <= 400:
                    raise ValueError("resize percent must be 20 to 400")
                cx, cy = _center(layer)
                layer["width"] = max(1, round(layer["width"] * op["percent"] / 100))
                layer["height"] = max(1, round(layer["height"] * op["percent"] / 100))
                layer["x"], layer["y"] = round(cx - layer["width"] / 2), round(cy - layer["height"] / 2)
            elif op["op"] == "remove":
                result["layers"].remove(layer)
            else:
                other = get_layer(result, op["with"])
                if other is None or not other["editable"] or other is layer:
                    raise ValueError(f"{op['with']} is not another editable layer")
                (ax, ay), (bx, by) = _center(layer), _center(other)
                layer["x"], layer["y"] = round(bx - layer["width"] / 2), round(by - layer["height"] / 2)
                other["x"], other["y"] = round(ax - other["width"] / 2), round(ay - other["height"] / 2)
        except ValueError as error:
            raise ValueError(f"Edit {number}: {error}. No edit was applied.") from None
    return result


def inspect_scene(scene: dict) -> dict:
    return {
        "width": scene["width"],
        "height": scene["height"],
        "layers": [
            {key: layer[key] for key in ("id", "kind", "label", "x", "y", "width", "height")}
            for layer in scene["layers"]
            if layer["editable"]
        ],
    }


def _box(layer: dict) -> tuple[int, int, int, int]:
    return layer["x"], layer["y"], layer["x"] + layer["width"], layer["y"] + layer["height"]


def _overlap(a: dict, b: dict) -> float:
    ax0, ay0, ax1, ay1 = _box(a)
    bx0, by0, bx1, by1 = _box(b)
    inter = max(0, min(ax1, bx1) - max(ax0, bx0)) * max(0, min(ay1, by1) - max(ay0, by0))
    return inter / max(1, min(a["width"] * a["height"], b["width"] * b["height"]))


def _iou(a: dict, b: dict) -> float:
    ax0, ay0, ax1, ay1 = _box(a)
    bx0, by0, bx1, by1 = _box(b)
    inter = max(0, min(ax1, bx1) - max(ax0, bx0)) * max(0, min(ay1, by1) - max(ay0, by0))
    return inter / max(1, a["width"] * a["height"] + b["width"] * b["height"] - inter)


TWIN_IOU = 0.8  # box overlap (intersection over union) above which two layers of one kind read as one


def twins(scene: dict, layer_id: str) -> list[str]:
    """The layers stacked on layer_id that the eye can't tell from it: the same kind at nearly the same box (a title
    and its shadow copy, say). A mark on the spot picks either, so the answer key takes an edit on any of them."""
    layer = get_layer(scene, layer_id)
    if layer is None:
        return []
    return [
        other["id"] for other in scene["layers"]
        if other is not layer and other["kind"] == layer["kind"] and _iou(layer, other) > TWIN_IOU
    ]  # fmt: skip


def twin_variants(scene: dict, edits: list[dict], limit: int = 64) -> list[list[dict]]:
    """The edits with their target ids ("id", "with") swapped for stacked twins (twins), every combination except
    the edits as given, at most limit of them; [] when no target has a twin."""
    slots = [(i, key) for i, op in enumerate(edits) for key in ("id", "with") if key in op and twins(scene, op[key])]
    choices = [[edits[i][key], *twins(scene, edits[i][key])] for i, key in slots]
    variants = []
    for combo in islice(product(*choices), 1, limit + 1):
        variant = deepcopy(edits)
        for (i, key), layer_id in zip(slots, combo, strict=True):
            variant[i][key] = layer_id
        variants.append(variant)
    return variants


def grade_with_twins(grade_one, episode: dict, scene: dict | None) -> dict:
    """grade_one's result, or, when it fails, the first passing result with an edit moved to a stacked twin of its
    layer (marked "twin": True). On 9 December 2026 the owner chose to keep requests on stacked copies and accept
    either copy, instead of the clean build dropping them (decisions/v43-fixes)."""
    result = grade_one(episode, scene)
    if result["success"] or scene is None:
        return result
    for edits in twin_variants(episode["scene"], episode["edits"]):
        try:
            other = grade_one({**episode, "edits": edits}, scene)
        except ValueError:  # the twin can't take the edit (not editable, or a swap with itself)
            continue
        if other["success"]:
            return {**other, "twin": True}
    return result


def _on_canvas(layer: dict, scene: dict, share: float = 0.9) -> bool:
    x0, y0, x1, y1 = _box(layer)
    inside = max(0, min(x1, scene["width"]) - max(x0, 0)) * max(0, min(y1, scene["height"]) - max(y0, 0))
    return inside >= share * layer["width"] * layer["height"]


# Generator fixes of 9 December 2026 (E30's bug review), on for a build with clean=True (build_data --clean) and off for
# every older file, so those still rebuild byte for byte: notes stay off graphics and photos as well as texts, swap and
# move arrows end clear of other layers, invisible and stacked-twin layers are never edited, every pen stands out from
# what lies under it, and each generator draws from its own random stream.
CLEAN: ContextVar[bool] = ContextVar("clean", default=False)


class NoRoom(ValueError):
    """A clean build found no spot for a handwritten note clear of every other layer; the request is dropped."""


def art_boxes(scene: dict, skip=()) -> list:
    """Boxes of what a mark's head or note must stay off: every editable layer, every text, and every other layer but
    backgrounds and big pictures (layers in skip left out)."""
    return [_box(layer) for layer in art_layers(scene, skip)]


def note_blocks(scene: dict, rect, about=None) -> list:
    """Clean builds: the boxes a note beside rect must stay off: every art layer but those it is about (about, or
    without it those inside rect and a text that holds rect, as a word's own text)."""
    if about is not None:
        return art_boxes(scene, about)
    return [
        _box(layer)
        for layer in art_layers(scene)
        if _share(_box(layer), rect) < 0.9 and not (layer["kind"] == "text" and _share(rect, _box(layer)) >= 0.5)
    ]


def art_layers(scene: dict, skip=()) -> list:
    area = scene["width"] * scene["height"]
    return [
        layer
        for layer in scene["layers"]
        if layer["id"] not in skip
        and (
            layer["editable"]
            or layer["kind"] == "text"
            or (layer["kind"] != "background" and layer["width"] * layer["height"] < 0.3 * area)
        )
    ]


def _note_spot(
    scene: dict, rect, width: float, height: float, avoid: list, rng: Random | None = None, about=None
) -> tuple[float, float]:
    """The top-left corner for a handwritten note beside rect (right, left, below or above), on the canvas and clear of
    the other gestures (and of text layers) when it can be."""
    x0, y0, x1, y1 = rect
    gap = 0.012 * max(scene["width"], scene["height"])
    spots = [(x1 + gap, (y0 + y1 - height) / 2), (x0 - gap - width, (y0 + y1 - height) / 2),
             ((x0 + x1 - width) / 2, y1 + gap), ((x0 + x1 - width) / 2, y0 - gap - height)]  # fmt: skip
    if rng is not None:  # v4 writes notes on any side; v3 always tried the right first
        rng.shuffle(spots)
    text = [_box(layer) for layer in scene["layers"] if layer["kind"] == "text"]
    tiers = (avoid + text, avoid)
    if CLEAN.get():  # also off graphics and photos, a little farther out when the near spots are taken
        spots = spots + [
            spot
            for far in (3 * gap, 6 * gap)
            for spot in ((x1 + far, (y0 + y1 - height) / 2), (x0 - far - width, (y0 + y1 - height) / 2),
                         ((x0 + x1 - width) / 2, y1 + far), ((x0 + x1 - width) / 2, y0 - far - height))
        ]  # fmt: skip
        tiers = (avoid + note_blocks(scene, rect, about),)
    for blocked in tiers:
        for x, y in spots:
            on_canvas = x >= 4 and y >= 4 and x + width <= scene["width"] - 4 and y + height <= scene["height"] - 4
            if on_canvas and not any(_crosses((x, y, x + width, y + height), other) for other in blocked):
                return x, y
    if CLEAN.get():
        raise NoRoom("no spot for a note clear of the other layers")
    x, y = spots[0]
    return min(max(4, x), scene["width"] - width - 4), min(max(4, y), scene["height"] - height - 4)


def _share(box, rect) -> float:
    """The share of box that lies inside rect."""
    ix = max(0, min(box[2], rect[2]) - max(box[0], rect[0]))
    iy = max(0, min(box[3], rect[3]) - max(box[1], rect[1]))
    return ix * iy / max(1, (box[2] - box[0]) * (box[3] - box[1]))


def _crosses(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _xy(point) -> str:
    return f"({round(point[0])}, {round(point[1])})"
