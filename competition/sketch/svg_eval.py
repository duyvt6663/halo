"""Score a model on the sketch-to-SVG test requests behind an OpenAI-compatible endpoint.

    python -m competition.sketch.svg_eval --episodes eval-svg.jsonl --base-url http://127.0.0.1:8000/v1 --model <name> --out <file>

The last line printed is the summary: strict pass rate, render rate, mean shape score, box, colour and style rates,
by split (unseen object families, seen ones).
"""

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import svg_task
from .http_policy import HTTPPolicy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    episodes = [json.loads(line) for line in args.episodes.open(encoding="utf-8")][: args.count]

    def one(episode):
        policy = HTTPPolicy(args.base_url, args.model, args.temperature, args.top_p, args.seed, args.max_tokens)
        started = time.monotonic()
        try:
            played = svg_task.play(episode, policy)
            graded, error = svg_task.grade(episode, played["objects"]), None
        except Exception as exc:  # noqa: BLE001 - a failed request scores as a failed episode
            played, graded, error = (
                {"objects": [], "calls": 0, "errors": 1, "messages": []},
                svg_task.grade(episode, []),
                repr(exc)[:300],
            )
        return {"id": episode["id"], "split": episode.get("split", ""), "style": episode["edits"][0]["style"],
                "icon": episode["edits"][0]["icon"], **graded, "calls": played["calls"], "errors": played["errors"],
                "tokens": policy.completion_tokens, "seconds": round(time.monotonic() - started, 2), "error": error,
                "objects_out": played["objects"][:2]}  # fmt: skip

    with ThreadPoolExecutor(args.concurrency) as pool:
        rows = list(pool.map(one, episodes))
    with args.out.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")

    def summary(part: list[dict]) -> dict:
        n = max(1, len(part))
        shapes = [r["shape_f1"] for r in part if r["shape_f1"] is not None]
        return {
            "n": len(part),
            "pass": round(sum(r["success"] for r in part) / n, 4),
            "renders": round(sum(r["valid"] for r in part) / n, 4),
            "shape_mean": round(sum(shapes) / len(shapes), 4) if shapes else None,
            "shape_pass": round(sum((r["shape_f1"] or 0) >= svg_task.SHAPE_F1_PASS for r in part) / n, 4),
            "box_pass": round(sum(r["box_iou"] >= svg_task.BOX_IOU_PASS for r in part) / n, 4),
            "color_pass": round(
                sum(r["color_delta"] is not None and r["color_delta"] <= svg_task.COLOR_DELTA_PASS for r in part) / n,
                4,
            ),  # fmt: skip
            "style_pass": round(sum(r["style_ok"] for r in part) / n, 4),
            "mean_tokens": round(sum(r["tokens"] for r in part) / n, 1),
            "request_errors": sum(1 for r in part if r["error"]),
        }

    report = {"model": args.model, "seed": args.seed, "all": summary(rows)}
    for split in sorted({r["split"] for r in rows if r["split"]}):
        report[split] = summary([r for r in rows if r["split"] == split])
    sys.stdout.write(json.dumps(report) + "\n")


if __name__ == "__main__":
    main()
