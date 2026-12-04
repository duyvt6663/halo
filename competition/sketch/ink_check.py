"""Does the drawn ink match the edit it was drawn from? A perfect reader of the pen paths, graded like a model.

The generator draws each gesture from a reference edit, with hand-drawn wobble, jitter and overshoot. This reads the
actual drawn paths (not pixels): an arrow's drawn tail and head, and a rectangle fitted to a drawn box. It turns them
into edits and grades them with the unchanged grader. Gestures without geometry (remove, swap) are taken as read.

    python -m competition.sketch.ink_check --parquet <crello test shard> --count 200 --seed 1042 [--sft <eval-*.jsonl>]
"""

import argparse
import json
import statistics
import sys
from collections import defaultdict

from . import strokes
from .crello import iter_designs
from .tasks import apply_ops, build_episode, get_layer, grade

GESTURES = ("arrow", "box", "cross", "swap")


class Recorder:
    """Keeps every drawn path grouped by gesture, in drawing order, without touching the random stream."""

    def __init__(self):
        self.gestures: list[list[list[tuple[float, float]]]] = []
        self._originals = {name: getattr(strokes, name) for name in ("_stroke", *GESTURES)}

    def __enter__(self):
        def record(draw, points, color, width, rng):
            self.gestures[-1].append([(float(x), float(y)) for x, y in points])
            return self._originals["_stroke"](draw, points, color, width, rng)

        def gesture(name):
            def wrapped(*args, **kwargs):
                self.gestures.append([])
                return self._originals[name](*args, **kwargs)

            return wrapped

        strokes._stroke = record
        for name in GESTURES:
            setattr(strokes, name, gesture(name))
        return self

    def __exit__(self, *_):
        for name, original in self._originals.items():
            setattr(strokes, name, original)


def _fit_box(points):
    """A rectangle fitted to a drawn box: each side at the median of the points nearest to it."""
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    sides = defaultdict(list)
    for x, y in points:
        distances = {"left": abs(x - x0), "right": abs(x - x1), "top": abs(y - y0), "bottom": abs(y - y1)}
        side = min(distances, key=distances.get)
        sides[side].append(x if side in ("left", "right") else y)
    pick = lambda side, default: statistics.median(sides[side]) if sides[side] else default  # noqa: E731
    return pick("left", x0), pick("top", y0), pick("right", x1), pick("bottom", y1)


def read_ink(episode: dict, gestures: list) -> tuple[list[dict], list[dict]]:
    """The edits a perfect reader of the drawn paths would make, and each gesture's geometry error."""
    if len(gestures) != len(episode["edits"]):
        raise ValueError(f"{episode['id']}: {len(gestures)} gestures drawn for {len(episode['edits'])} edits")
    ops, details = [], []
    for op, drawn in zip(episode["edits"], gestures, strict=True):
        layer = get_layer(episode["scene"], op["id"])
        if op["op"] == "move":
            (tx, ty), (hx, hy) = drawn[0][0], drawn[0][-1]
            dx, dy = round(hx - tx), round(hy - ty)
            ops.append({"op": "move", "id": op["id"], "dx": dx, "dy": dy})
            details.append({"op": "move", "error_px": ((dx - op["dx"]) ** 2 + (dy - op["dy"]) ** 2) ** 0.5})
        elif op["op"] == "resize":
            x0, y0, x1, y1 = _fit_box(drawn[0])
            scale = ((x1 - x0) / layer["width"] + (y1 - y0) / layer["height"]) / 2
            percent = max(20, min(400, round(scale * 100)))
            ops.append({"op": "resize", "id": op["id"], "percent": percent})
            details.append(
                {
                    "op": "resize",
                    "error_points": abs(percent - op["percent"]),
                    "layer_area": layer["width"] * layer["height"],
                }
            )
        else:
            ops.append(op)  # remove and swap carry no geometry: a reader that finds the layers gets them exactly
            details.append({"op": op["op"]})
    return ops, details


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", required=True)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1042, help="prepare's evaluation seed (seed + 1000)")
    parser.add_argument("--sft", nargs="*", default=[], help="eval-*.jsonl transcripts to cross with")
    parser.add_argument("--version", type=int, default=1, choices=(1, 2), help="generator version to check")
    args = parser.parse_args()
    sft = defaultdict(list)
    for path in args.sft:
        with open(path, encoding="utf-8") as transcripts:
            for line in transcripts:
                row = json.loads(line)
                sft[row["id"]].append(row)
    rows = []
    for design in iter_designs(args.parquet):
        with Recorder() as recorder:
            episode = build_episode(design, 0, args.seed, version=args.version)
        if episode is None:
            continue
        ops, details = read_ink(episode, recorder.gestures)
        result = grade(episode, apply_ops(episode["scene"], ops))
        rows.append(
            {"id": episode["id"], "ink_pass": result["success"], "ink_edits": result["edits"], "details": details}
        )
        if len(rows) >= args.count:
            break
    out = {"episodes": len(rows), "ink_pass": sum(r["ink_pass"] for r in rows)}
    per_op = defaultdict(lambda: [0, 0])
    move_err, resize_err = [], []
    for r in rows:
        for d, ok in zip(r["details"], r["ink_edits"], strict=True):
            per_op[d["op"]][0] += ok
            per_op[d["op"]][1] += 1
            if d["op"] == "move":
                move_err.append(d["error_px"])
            if d["op"] == "resize":
                resize_err.append(d["error_points"])
    q = lambda v, p: round(sorted(v)[min(len(v) - 1, int(p * len(v)))], 1) if v else None  # noqa: E731
    out["ink_per_gesture"] = {op: f"{a}/{b}" for op, (a, b) in per_op.items()}
    out["move_ink_error_px"] = {
        "median": q(move_err, 0.5),
        "p75": q(move_err, 0.75),
        "p90": q(move_err, 0.9),
        "max": q(move_err, 1.0),
    }
    out["resize_ink_error_points"] = {
        "median": q(resize_err, 0.5),
        "p75": q(resize_err, 0.75),
        "p90": q(resize_err, 0.9),
        "max": q(resize_err, 1.0),
    }
    if sft:
        cross = defaultdict(lambda: [0, 0])
        for r in rows:
            for s in sft.get(r["id"], []):
                key = "ink fails" if not r["ink_pass"] else "ink passes"
                cross[key][0] += s["success"]
                cross[key][1] += 1
        out["sft_pass_by_ink"] = {k: f"{a}/{b} ({100 * a / max(1, b):.0f}%)" for k, (a, b) in cross.items()}
    sys.stdout.write(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
