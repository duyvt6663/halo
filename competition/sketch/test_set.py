"""The single test set (eval-300.jsonl): 300 requests on 300 held-out designs, 100 with each generator's marks.

Built from three clean test builds of the same held-out designs (build_data --eval-only --clean --eval-count 330, with
generator 1 under API 2, generator 4 and generator 6). Designs are taken in the order generator 6's file lists them, then
4's, then 1's; each design gives one request, from the style with the fewest picked so far among those that built one
for it (ties: 1, 4, 6), until each style has 100. Each request keeps its own fields and gains "marks" (v1, v4 or v6).

    python -m competition.sketch.test_set <eval-v1-api2-330.jsonl> <eval-v4-330.jsonl> <eval-v6-330.jsonl> <out.jsonl>
"""

import hashlib
import json
import sys
from pathlib import Path

STYLES = ("v1", "v4", "v6")
PER_STYLE = 100


def merge(paths: dict[str, str], per_style: int = PER_STYLE) -> list[dict]:
    episodes = {
        k: [json.loads(line) for line in Path(p).read_text(encoding="utf-8").splitlines() if line.strip()]
        for k, p in paths.items()
    }
    by_design = {k: {e["id"].split("-")[0]: e for e in v} for k, v in episodes.items()}
    order = []
    for style in ("v6", "v4", "v1"):
        for episode in episodes[style]:
            design = episode["id"].split("-")[0]
            if design not in order:
                order.append(design)
    count, picked = dict.fromkeys(STYLES, 0), []
    for design in order:
        room = [s for s in STYLES if count[s] < per_style and design in by_design[s]]
        if not room:
            continue
        style = min(room, key=lambda s: (count[s], STYLES.index(s)))
        count[style] += 1
        picked.append({**by_design[style][design], "marks": style})
        if sum(count.values()) == per_style * len(STYLES):
            break
    return picked


def main() -> None:
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    picked = merge(dict(zip(STYLES, sys.argv[1:4], strict=True)))
    with open(sys.argv[4], "w", encoding="utf-8") as handle:
        for episode in picked:
            handle.write(json.dumps(episode) + "\n")
    with open(sys.argv[4], "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    sys.stdout.write(json.dumps({"episodes": len(picked), "sha256": digest}) + "\n")


if __name__ == "__main__":
    main()
