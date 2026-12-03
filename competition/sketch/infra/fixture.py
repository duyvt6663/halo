"""Write a small image + tool-call SFT fixture for the Qwen3-VL go/no-go gate.

Each row is one sketch-edit episode on a 768x768 canvas with 4-6 coloured, labelled boxes and one red
freehand stroke (arrow = move, circle = enlarge, cross = remove) over one of them. The conversation is
system, user (image + text), assistant inspect_scene call, tool result, assistant apply_patches call,
tool result, final assistant reply. Columns follow competition/poster's text rows: ``messages`` and
``tools`` are JSON strings; the image rides inside the user turn as a ``data:image/png;base64`` part.

    python competition/sketch/infra/fixture.py --out /tmp/sketch-fixture.jsonl --rows 64
"""

import argparse
import base64
import io
import json
import math
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from competition.poster.episode import BATCH_TOOLS  # noqa: E402  (inspect_scene, apply_patch(es), check_layout, commit_edit)

CANVAS = 768
LABELS = ("headline", "photo", "logo", "button", "caption", "badge", "date", "price")
COLOURS = ((66, 133, 244), (52, 168, 83), (251, 188, 5), (142, 68, 173), (0, 150, 136), (255, 112, 67), (96, 125, 139))
RED = (220, 20, 30)
SYSTEM_PROMPT = (
    "You are revising a layered poster. The user's red sketch marks one edit on the canvas: an arrow moves the "
    "layer it starts on by the arrow's displacement, a circle around a layer enlarges it, and a cross over a layer "
    "removes it. Coordinates are pixels from the top left. Call inspect_scene to read the layer IDs and bounds, "
    "apply the edit with apply_patches using layer IDs exactly as inspect_scene returns them, then reply to the user. "
    "Make one tool call per message."
)
USER_TEXTS = (
    "Apply my sketch to the poster.",
    "Please make the change I drew in red.",
    "Do what the red mark says.",
    "Here is my markup. Update the layout.",
)


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def _place_layers(rng: random.Random) -> list[dict]:
    """4-6 non-overlapping boxes, each with a gap so a move or a 130% resize has room."""
    count = rng.randint(4, 6)
    labels = rng.sample(LABELS, count)
    layers: list[dict] = []
    for index, label in enumerate(labels):
        for _ in range(500):
            w, h = rng.randrange(120, 241, 8), rng.randrange(72, 177, 8)
            x, y = rng.randrange(24, CANVAS - w - 24, 8), rng.randrange(24, CANVAS - h - 24, 8)
            if all(
                x + w + 24 <= o["x"]
                or o["x"] + o["width"] + 24 <= x
                or y + h + 24 <= o["y"]
                or o["y"] + o["height"] + 24 <= y
                for o in layers
            ):
                layers.append(
                    {"id": f"layer_{index + 1:02d}", "label": label, "x": x, "y": y, "width": w, "height": h}
                )
                break
    return layers


def _jitter(points, rng: random.Random, amount: float = 3.0):
    return [(x + rng.uniform(-amount, amount), y + rng.uniform(-amount, amount)) for x, y in points]


def _line(a, b, steps: int = 12):
    return [(a[0] + (b[0] - a[0]) * t / steps, a[1] + (b[1] - a[1]) * t / steps) for t in range(steps + 1)]


def _stroke(draw: ImageDraw.ImageDraw, points, rng: random.Random) -> None:
    draw.line(_jitter(points, rng), fill=RED, width=rng.randint(5, 8), joint="curve")


def _draw_mark(draw, rng: random.Random, kind: str, layer: dict, layers: list[dict]) -> dict:
    """Draw the mark and return the patch it asks for."""
    cx, cy = layer["x"] + layer["width"] / 2, layer["y"] + layer["height"] / 2
    if kind == "cross":
        half = min(layer["width"], layer["height"]) * 0.4
        _stroke(draw, _line((cx - half, cy - half), (cx + half, cy + half)), rng)
        _stroke(draw, _line((cx - half, cy + half), (cx + half, cy - half)), rng)
        return {"id": layer["id"], "op": "remove"}
    if kind == "circle":
        rx, ry = layer["width"] * 0.72, layer["height"] * 0.8
        start = rng.uniform(0, 2 * math.pi)
        ring = [
            (
                cx + rx * (1 + rng.uniform(-0.04, 0.04)) * math.cos(start + t * 2.15 * math.pi / 40),
                cy + ry * (1 + rng.uniform(-0.04, 0.04)) * math.sin(start + t * 2.15 * math.pi / 40),
            )
            for t in range(41)
        ]
        _stroke(draw, ring, rng)
        return {"id": layer["id"], "op": "resize", "percent": 130}
    # Arrow: a displacement that keeps the moved box on the canvas.
    for _ in range(200):
        dx, dy = rng.randrange(-240, 241, 8), rng.randrange(-240, 241, 8)
        if abs(dx) + abs(dy) < 96:
            continue
        nx, ny = layer["x"] + dx, layer["y"] + dy
        if nx >= 0 and nx + layer["width"] <= CANVAS and ny >= 0 and ny + layer["height"] <= CANVAS:
            break
    else:
        return _draw_mark(draw, rng, "cross", layer, layers)
    start, end = (cx, cy), (cx + dx, cy + dy)
    _stroke(draw, _line(start, end, 16), rng)
    angle = math.atan2(dy, dx)
    for side in (+1, -1):
        head = (end[0] - 26 * math.cos(angle + side * 0.5), end[1] - 26 * math.sin(angle + side * 0.5))
        _stroke(draw, _line(end, head, 4), rng)
    return {"id": layer["id"], "op": "move", "dx": dx, "dy": dy}


def render(layers: list[dict], rng: random.Random, kind: str, target: dict) -> tuple[Image.Image, dict]:
    image = Image.new("RGB", (CANVAS, CANVAS), (248, 246, 240))
    draw = ImageDraw.Draw(image)
    font = _font(26)
    for layer, colour in zip(layers, rng.sample(COLOURS, len(layers)), strict=True):
        box = (layer["x"], layer["y"], layer["x"] + layer["width"], layer["y"] + layer["height"])
        draw.rectangle(box, fill=colour, outline=(40, 40, 40), width=2)
        draw.text((box[0] + 10, box[1] + 8), layer["label"], fill=(255, 255, 255), font=font)
    patch = _draw_mark(draw, rng, kind, target, layers)
    return image, patch


def _data_uri(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def _call(call_id: str, name: str, arguments: dict) -> dict:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments, separators=(",", ":"))},
            }
        ],
    }


def _describe(patch: dict, label: str) -> str:
    if patch["op"] == "remove":
        return f"removed the {label}"
    if patch["op"] == "resize":
        return f"enlarged the {label} to {patch['percent']}%"
    return f"moved the {label} by ({patch['dx']}, {patch['dy']}) px"


def make_row(seed: int) -> dict:
    rng = random.Random(seed)
    layers = _place_layers(rng)
    target = rng.choice(layers)
    kind = ("arrow", "circle", "cross")[seed % 3]
    image, patch = render(layers, rng, kind, target)
    scene = {"width": CANVAS, "height": CANVAS, "layers": layers}
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": _data_uri(image)},
                {"type": "text", "text": rng.choice(USER_TEXTS)},
            ],
        },
        _call("call_1", "inspect_scene", {}),
        {"role": "tool", "tool_call_id": "call_1", "name": "inspect_scene", "content": json.dumps(scene)},
        _call("call_2", "apply_patches", {"ops": [patch]}),
        {
            "role": "tool",
            "tool_call_id": "call_2",
            "name": "apply_patches",
            "content": json.dumps({"ok": True, "applied": 1}),
        },
        {
            "role": "assistant",
            "content": f"Done: I {_describe(patch, target['label'])}. Everything else is unchanged.",
        },
    ]
    return {"id": f"sketch-{seed:04d}", "messages": json.dumps(messages), "tools": json.dumps(BATCH_TOOLS)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--preview", type=Path, help="Also save the first row's image here.")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as handle:
        for index in range(args.rows):
            row = make_row(args.seed + index)
            handle.write(json.dumps(row) + "\n")
            if index == 0 and args.preview:
                uri = json.loads(row["messages"])[1]["content"][0]["image"]
                args.preview.write_bytes(base64.b64decode(uri.split(",", 1)[1]))
    print(f"wrote {args.rows} rows to {args.out}")


if __name__ == "__main__":
    main()
