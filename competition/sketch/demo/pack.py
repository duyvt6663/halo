"""Pick the demo's posters: Crello test designs the sketch test uses, with their pixels, as one gzipped JSON file.

    python -m competition.sketch.demo.pack --episodes competition/sketch/data/v4/eval-v4.jsonl --count 30 \
        --out competition/sketch/demo/designs.json.gz

Each design keeps the scene the model edits (layers with ids, boxes, words and styles) and every layer's image as
base64, so the demo can draw it, apply the model's edits and draw it again. Picked: designs with at least one text and
one picture layer, 4 to 14 editable layers and a portrait, square or landscape shape no thinner than 1:2.2.
"""

import argparse
import base64
import gzip
import json
import sys
from pathlib import Path
from random import Random

from ..human import _designs


def _keep(design: dict) -> bool:
    editable = [layer for layer in design["layers"] if layer["editable"]]
    kinds = {layer["kind"] for layer in editable}
    ratio = max(design["width"], design["height"]) / min(design["width"], design["height"])
    return "text" in kinds and len(kinds) > 1 and 4 <= len(editable) <= 14 and ratio <= 2.2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=Path, default=Path("competition/sketch/data/v4/eval-v4.jsonl"))
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ids = sorted({json.loads(line)["id"].rsplit("-", 1)[0] for line in args.episodes.open(encoding="utf-8") if line.strip()})
    designs = [d for d in _designs(set(ids)).values() if _keep(d)]
    Random(args.seed).shuffle(designs)
    picked = sorted(designs[: args.count], key=lambda d: d["id"])
    for design in picked:
        for layer in design["layers"]:
            layer["image"] = base64.b64encode(layer["image"]).decode()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8") as handle:
        json.dump(picked, handle)
    sys.stdout.write(json.dumps({"designs": len(picked), "of": len(ids), "out": str(args.out)}) + "\n")


if __name__ == "__main__":
    main()
