"""Shuffle training files into one mix, deterministically: the same files and seed give the same file byte for byte.

v4.1's mix (E28) is v4's (train-v4-mix.jsonl: generator v4's Muse rows, generator v2's requests under API 2 and the
v2 replay rows), generator 5's rows that hold a swap or a word edit, and the v4.1 replay rows:

    python -m competition.sketch.mix --seed 42 --out competition/sketch/data/v41/train-v41-mix.jsonl \
        competition/sketch/data/v4/train-v4-mix.jsonl competition/sketch/data/v41/train-muse-v5-focus.jsonl \
        competition/sketch/data/v41/replay-v41.jsonl
"""

import argparse
import json
import sys
from pathlib import Path
from random import Random

from .build_data import _publish, _sha


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows, counts = [], {}
    for path in args.files:
        lines = [line.strip() + "\n" for line in path.open(encoding="utf-8") if line.strip()]
        for line in lines:
            row = json.loads(line)
            if not isinstance(json.loads(row["messages"]), list):
                raise ValueError(f"{path}: a row without a message list")
        counts[path.name] = len(lines)
        rows += lines
    Random(args.seed).shuffle(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    _publish(args.out, rows)
    sys.stdout.write(json.dumps({"rows": len(rows), **counts, args.out.name: _sha(args.out)}) + "\n")


if __name__ == "__main__":
    main()
