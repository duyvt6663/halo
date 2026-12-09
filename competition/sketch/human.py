"""Real people's marks on the test designs: push a Research Crafter decision request whose items people answer by
drawing (a sketch item, research-crafter ADR-0754), then turn the strokes they drew into test episodes.

Each item shows one test request's design as it is ("before") with the same design after its reference edits beside it
("after"), so a person draws what they would ask a designer for. The edits are the frozen test's (v4/eval-v4.jsonl), so
the model is scored on the same requests twice: once with the generator's marks and once with a person's.

    python -m competition.sketch.human request --episodes competition/sketch/data/v4/eval-v4.jsonl \
        --count 25 --part 1 --out runs/human/part1          # then: crafter decisions push runs/human/part1/spec.json --assets runs/human/part1/assets
    crafter decisions show human-marks-1 --json > runs/human/part1/answers.json
    python -m competition.sketch.human episodes --request runs/human/part1 --out competition/sketch/data/human/human-v1.jsonl
    bash competition/sketch/eval.sh --episodes competition/sketch/data/human/human-v1.jsonl [--adapter ...]

Images are JPEG at most SHOWN_MAX pixels on the long side, so a part of 25 items stays under the request's asset
limits (80 files, 12 MiB). Strokes come back in the shown image's pixels and are drawn onto the design at its own size.
"""

import argparse
import io
import json
import sys
from pathlib import Path
from random import Random

from PIL import Image, ImageDraw

SHOWN_MAX = 1024  # the long side of the images people draw on; the design is scaled back up for the episode
PART_MAX = 30  # items in one request: 60 images, well inside the request's 80 files and 12 MiB
JPEG_QUALITY = 85
DEFAULT_PENS = ("#e5484d", "#1f6feb", "#111111")  # Research Crafter's own pens (web/src/lib/sketch.ts)
PALETTE = ("#ffa500", "#2da44e", "#ffd700", "#8250df", "#ec407a", "#a52a2a", "#ffffff")  # orange, green, ..., white
KIND_WORDS = {
    "move": "move {label} {where}",
    "resize": "resize {label} to {percent}%",
    "remove": "remove {label}",
    "swap": "swap {label} with {other}",
    "text": 'change the words of {label} to "{text}"',
    "add_text": 'add the text "{text}"',
    "color": "recolour {label} to {color}",
    "style": "restyle {label} ({style})",
}


def _jpeg(image: Image.Image) -> tuple[bytes, float]:
    """The image scaled to SHOWN_MAX on its long side (never up), as JPEG, and the design pixels per shown pixel."""
    scale = max(1.0, max(image.size) / SHOWN_MAX)
    shown = image.convert("RGB").resize((round(image.width / scale), round(image.height / scale)), Image.LANCZOS)
    buffer = io.BytesIO()
    shown.save(buffer, format="JPEG", quality=JPEG_QUALITY)
    return buffer.getvalue(), scale


def _color_name(color: str) -> str:
    """A plain colour word by hue, lightness and saturation, e.g. "blue" for #46b9e9 and "pink" for #ec407a. The
    nearest of markup.CSS_COLORS' 14 colours named that light blue "teal"."""
    import colorsys  # noqa: PLC0415

    r, g, b = (int(color.lstrip("#")[i : i + 2], 16) / 255 for i in (0, 2, 4))
    hue, sat, val = colorsys.rgb_to_hsv(r, g, b)
    if sat < 0.15 or val < 0.12:
        return "black" if val < 0.2 else "white" if val > 0.9 else "gray"
    degrees = hue * 360
    hues = ((15, "red"), (45, "orange"), (70, "yellow"), (165, "green"), (190, "teal"), (255, "blue"), (290, "purple"),
            (345, "pink"), (361, "red"))  # fmt: skip
    name = next(word for limit, word in hues if degrees < limit)
    if name in ("red", "orange") and val < 0.7:
        return "brown"
    return f"light {name}" if val > 0.85 and sat < 0.45 and name not in ("yellow", "pink") else name


def _color_words(color: str | None) -> str:
    """A hex colour with its name, "brown (#a52a2a)", or the nearest name, "#ec407a (a pink)", so a person who
    reads no hex codes still knows the colour."""
    from .markup import CSS_COLORS  # noqa: PLC0415

    if not color:
        return "a colour"
    exact = next((name for name, value in CSS_COLORS.items() if value == color.lower()), None)
    name = _color_name(color)
    return f"{exact} ({color})" if exact else f"{color} ({'an' if name[0] in 'aeiou' else 'a'} {name})"


def _label(scene: dict, layer_id: str | None) -> str:
    """A text layer by its words; any other layer by its colour, its shape when square, and the text it lies behind
    or nearest to, e.g. 'the blue square graphic behind "Free Exam and Consultation"'. Crello labels every graphic
    just "graphic", which left people guessing which one an edit meant. A layer behind no text also gets its place on
    the page: 'the red graphic at the right, near "FREE DELIVERY FOR ALL ORDERS"'."""
    layers = scene["layers"]
    index = next((i for i, x in enumerate(layers) if x["id"] == layer_id), None)
    if index is None:
        return "a layer"
    layer = layers[index]
    if layer["kind"] == "text":
        return layer["label"]
    colors = layer.get("colors") or []
    square = 0.8 <= layer["width"] / max(1, layer["height"]) <= 1.25
    words = " ".join(
        w for w in ("the", _color_name(colors[0]) if colors else "", "square" if square else "", layer["kind"]) if w
    )

    def center(x: dict) -> tuple[float, float]:
        return x["x"] + x["width"] / 2, x["y"] + x["height"] / 2

    texts = [(i, x) for i, x in enumerate(layers) if x["kind"] == "text" and " ".join((x.get("text") or "").split())]
    if not texts:
        return words
    inside = [(i, x) for i, x in texts if layer["x"] <= center(x)[0] <= layer["x"] + layer["width"]
              and layer["y"] <= center(x)[1] <= layer["y"] + layer["height"]]  # fmt: skip
    cx, cy = center(layer)
    i, text = max(inside, key=lambda t: t[1]["width"] * t[1]["height"]) if inside else min(
        texts, key=lambda t: (center(t[1])[0] - cx) ** 2 + (center(t[1])[1] - cy) ** 2)  # fmt: skip
    quoted = '"' + " ".join(text["text"].split())[:32] + '"'
    if inside:
        return f"{words} {'behind' if index < i else 'over'} {quoted}"
    column = ("left", "center", "right")[min(2, int(cx / scene["width"] * 3))]
    row = ("top", "middle", "bottom")[min(2, int(cy / scene["height"] * 3))]
    spot = "in the center" if (row, column) == ("middle", "center") else "at the " + (
        column if row == "middle" else row if column == "center" else f"{row} {column}")  # fmt: skip
    return f"{words} {spot}, near {quoted}"


def _where(op: dict) -> str:
    """A move's direction and distance in words, e.g. "120 px right and 40 px up"."""
    dx, dy = op.get("dx", 0), op.get("dy", 0)
    parts = [
        f"{abs(dx)} px {'right' if dx > 0 else 'left'}" if dx else "",
        f"{abs(dy)} px {'down' if dy > 0 else 'up'}" if dy else "",
    ]
    return " and ".join(p for p in parts if p)


def pens(edits: list[dict]) -> list[str]:
    """The pens an item offers: Research Crafter's three, each colour the edits recolour to (so a swatch can match it
    exactly), then a palette. With only red, blue and black, an orange recolour could not be drawn (p4-14)."""
    return list(dict.fromkeys([*DEFAULT_PENS, *(op["color"] for op in edits if op["op"] == "color"), *PALETTE]))


def changes(scene: dict, edits: list[dict]) -> list[str]:
    """The reference edits in words, one line each, for the item's page (the "after" image is the main cue)."""
    lines = []
    for op in edits:
        style = ", ".join(
            {"bold": "bold" if op.get("bold") else "not bold", "italic": "italic" if op.get("italic") else "not italic",
             "align": f"align {op.get('align')}", "case": "capitals" if op.get("case") == "upper" else "lower case"}[k]
            for k in ("bold", "italic", "align", "case") if k in op
        )  # fmt: skip
        text = " / ".join(str(op.get("text", "")).split("\n"))[:120]
        words = KIND_WORDS[op["op"]].format(label=_label(scene, op.get("id")), other=_label(scene, op.get("with")),
                                            text=text, style=style, where=_where(op), percent=op.get("percent"),
                                            color=_color_words(op.get("color")))  # fmt: skip
        lines.append(f"- {words[0].upper()}{words[1:]}")
    return lines


def _designs(wanted: set[str]) -> dict[str, dict]:
    """The test designs with their pixels, by id, from the Crello test shards the test episodes came from."""
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    from .build_data import TEST_SHARDS  # noqa: PLC0415
    from .crello import iter_designs  # noqa: PLC0415

    found = {}
    for shard in TEST_SHARDS:
        path = hf_hub_download("cyberagent/crello", f"data/test-{shard:05d}-of-00004.parquet", repo_type="dataset")
        for design in iter_designs(path, rich=True):
            if design["id"] in wanted:
                found[design["id"]] = design
        if len(found) == len(wanted):
            break
    return found


def request(args: argparse.Namespace) -> None:
    from . import markup  # noqa: PLC0415
    from .crello import compose  # noqa: PLC0415
    from .showcase import _shown  # noqa: PLC0415

    records = [json.loads(line) for line in args.episodes.open(encoding="utf-8") if line.strip()]
    Random(args.seed).shuffle(records)
    start = (args.part - 1) * args.count
    picked = records[start : start + args.count]
    if not picked or args.count > PART_MAX:
        sys.exit(f"part {args.part} of {args.count} items is empty or over {PART_MAX} items")
    designs = _designs({r["id"].rsplit("-", 1)[0] for r in picked})
    assets = args.out / "assets"
    (assets / "d").mkdir(parents=True, exist_ok=True)
    items, manifest = [], {}
    for number, record in enumerate(picked, start=1):
        design = designs.get(record["id"].rsplit("-", 1)[0])
        if design is None:
            continue
        before, scale = _jpeg(compose(design))
        after, _ = _jpeg(compose(_shown(design, markup.apply_ops(design, record["edits"]))))
        item_id = f"p{args.part}-{number:02d}"
        (assets / "d" / f"{item_id}-before.jpg").write_bytes(before)
        (assets / "d" / f"{item_id}-after.jpg").write_bytes(after)
        items.append({
            "id": item_id, "num": str(number), "kind": "sketch",
            "title": f"Mark up design {number} so it becomes the one on the right",
            "summary": "Draw on the left image the way you would ask a designer for the change; the right is the goal.",
            "details": "**What changed:**\n" + "\n".join(changes(design, record["edits"])),
            "image": f"d/{item_id}-before.jpg", "pens": pens(record["edits"]),
            "reference": [{"src": f"d/{item_id}-after.jpg", "caption": "After the edit"}],
        })  # fmt: skip
        manifest[item_id] = {"episode": record["id"], "scale": scale}
    spec = {
        "id": f"human-marks-{args.part}",
        "title": f"Draw edit requests on {len(items)} designs (part {args.part})",
        "context": {
            "why": "A model learns to turn pen marks on a design into exact edits. Every request it has seen was drawn "
                   "by a program; yours tell us whether it reads real people's marks.",
            "where": "Each item: the design on the left, the goal on the right. Mark the left one with arrows, crosses, "
                     "circles, words, whatever you would naturally draw, then Save. A few seconds each is fine.",
            "after": "The agent reads your strokes back, draws them onto the design, and scores the model on them.",
        },
        "sections": [{"id": "draw", "title": "Designs", "items": items}],
    }  # fmt: skip
    (args.out / "spec.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps({"items": len(items), "spec": str(args.out / "spec.json")}) + "\n")


def draw_strokes(image: Image.Image, strokes: list[dict], scale: float) -> Image.Image:
    """The person's strokes drawn onto the design at its own size: each stroke a round-jointed line in its pen colour,
    its width scaled with the image. Points outside the image are clipped by the canvas."""
    out = image.convert("RGB").copy()
    pen = ImageDraw.Draw(out)
    for stroke in strokes:
        points = [(x * scale, y * scale) for x, y, _t, _p in stroke["points"]]
        width = max(1, round(stroke["width"] * scale))
        if len(points) > 1:
            pen.line(points, fill=stroke["pen"], width=width, joint="curve")
        for x, y in (points[0], points[-1]):
            pen.ellipse((x - width / 2, y - width / 2, x + width / 2, y + width / 2), fill=stroke["pen"])
    return out


def episodes(args: argparse.Namespace) -> None:
    from .crello import compose  # noqa: PLC0415
    from .tasks import image_data_url  # noqa: PLC0415

    manifest = json.loads((args.request / "manifest.json").read_text(encoding="utf-8"))
    view = json.loads((args.request / "answers.json").read_text(encoding="utf-8"))
    records = {
        json.loads(line)["id"]: json.loads(line) for line in args.episodes.open(encoding="utf-8") if line.strip()
    }
    drawn = [a for a in view.get("answers") or [] if a.get("strokes") and not a["stale"] and a["item_id"] in manifest]
    designs = _designs({manifest[a["item_id"]]["episode"].rsplit("-", 1)[0] for a in drawn})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    made = 0
    with args.out.open("a", encoding="utf-8") as handle:
        for answer in drawn:
            entry = manifest[answer["item_id"]]
            record = records[entry["episode"]]
            design = designs[entry["episode"].rsplit("-", 1)[0]]
            image = draw_strokes(compose(design), answer["strokes"], entry["scale"])
            episode = {**record, "id": f"{record['id']}-{answer['item_id']}", "image_url": image_data_url(image),
                       "source": "human"}  # fmt: skip
            handle.write(json.dumps(episode) + "\n")
            made += 1
    sys.stdout.write(
        json.dumps({"episodes": made, "answers": len(view.get("answers") or []), "out": str(args.out)}) + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    ask = sub.add_parser("request", help="write a decision request spec and its images for one part")
    ask.add_argument("--episodes", type=Path, default=Path("competition/sketch/data/v4/eval-v4.jsonl"))
    ask.add_argument("--count", type=int, default=25)
    ask.add_argument("--part", type=int, default=1, help="1-based: part N takes items (N-1)*count to N*count")
    ask.add_argument("--seed", type=int, default=7)
    ask.add_argument("--out", type=Path, required=True)
    read = sub.add_parser("episodes", help="turn a part's answers.json into test episodes (appended to --out)")
    read.add_argument("--request", type=Path, required=True, help="the part's folder: manifest.json and answers.json")
    read.add_argument("--episodes", type=Path, default=Path("competition/sketch/data/v4/eval-v4.jsonl"))
    read.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    request(args) if args.command == "request" else episodes(args)


if __name__ == "__main__":
    main()
