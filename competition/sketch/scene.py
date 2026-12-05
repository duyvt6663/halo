"""Layered scenes and API 1's edits on them: layer lookup and geometry, apply_patches (move, resize, remove, swap),
inspect_scene, the grading tolerances, and where a handwritten note fits beside a mark. tasks.py (episodes) and
markup.py (tool API 2) both build on it."""

from copy import deepcopy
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


def _on_canvas(layer: dict, scene: dict, share: float = 0.9) -> bool:
    x0, y0, x1, y1 = _box(layer)
    inside = max(0, min(x1, scene["width"]) - max(x0, 0)) * max(0, min(y1, scene["height"]) - max(y0, 0))
    return inside >= share * layer["width"] * layer["height"]


def _note_spot(
    scene: dict, rect, width: float, height: float, avoid: list, rng: Random | None = None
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
    for blocked in (avoid + text, avoid):
        for x, y in spots:
            on_canvas = x >= 4 and y >= 4 and x + width <= scene["width"] - 4 and y + height <= scene["height"] - 4
            if on_canvas and not any(_crosses((x, y, x + width, y + height), other) for other in blocked):
                return x, y
    x, y = spots[0]
    return min(max(4, x), scene["width"] - width - 4), min(max(4, y), scene["height"] - height - 4)


def _crosses(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _xy(point) -> str:
    return f"({round(point[0])}, {round(point[1])})"
