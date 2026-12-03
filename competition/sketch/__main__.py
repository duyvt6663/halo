"""Command line for the sketch task: preview episodes and score a policy."""

import argparse
import json
import sys
import time
from pathlib import Path

from .crello import iter_designs
from .figures import gallery_svg, pick_gallery
from .showcase import render_demo
from .tasks import build_episode, grade, planned_policy, play


def _replay(episode: dict, record: dict) -> tuple:
    replies = iter(message for message in record["messages"] if message["role"] == "assistant")
    played = play(episode, lambda _messages, _tools: next(replies, {"role": "assistant", "content": "Done."}))
    return played["scene"], record["messages"], played["calls"]


def episodes(parquet: str, count: int, seed: int, skip: int = 0):
    made = 0
    for number, design in enumerate(iter_designs(parquet)):
        if number < skip:
            continue
        episode = build_episode(design, 0, seed)
        if episode is None:
            continue
        yield episode
        made += 1
        if made >= count:
            return


def _strip_images(messages: list[dict]) -> list[dict]:
    out = []
    for message in messages:
        if isinstance(message.get("content"), list):
            message = {
                **message,
                "content": [
                    p if p["type"] != "image_url" else {"type": "image_url", "image_url": {"url": "<image>"}}
                    for p in message["content"]
                ],
            }
        out.append(message)
    return out


def score(args: argparse.Namespace) -> None:
    if args.policy == "mlx":
        from .local_mlx import MLXPolicy  # noqa: PLC0415 - needs mlx-vlm, Apple silicon only

        model = MLXPolicy(args.model)
    rows = []
    for episode in episodes(args.parquet, args.count, args.seed, args.skip):
        policy = planned_policy(episode) if args.policy == "planned" else model
        started = time.monotonic()
        played = play(episode, policy)
        result = grade(episode, played["scene"])
        row = {
            "id": episode["id"],
            "reference": episode["edits"],
            "seconds": round(time.monotonic() - started, 1),
            "calls": played["calls"],
            "errors": played["errors"],
            **result,
        }
        rows.append(row)
        if args.transcripts:
            with args.transcripts.open("a", encoding="utf-8") as out:
                out.write(json.dumps({**row, "messages": _strip_images(played["messages"])}) + "\n")
        if args.images:
            args.images.mkdir(parents=True, exist_ok=True)
            episode["image"].save(args.images / f"{episode['id']}.png")
        sys.stderr.write(
            json.dumps({k: row[k] for k in ("id", "success", "edits", "calls", "errors", "seconds")}) + "\n"
        )
    passed = sum(row["success"] for row in rows)
    sys.stdout.write(
        json.dumps(
            {
                "policy": args.policy,
                "episodes": len(rows),
                "passed": passed,
                "pass_rate": passed / max(1, len(rows)),
                "unrelated_unchanged": sum(r["unrelated_unchanged"] for r in rows),
                "invalid_calls": sum(r["errors"] for r in rows),
                "mean_seconds": round(sum(r["seconds"] for r in rows) / max(1, len(rows)), 1),
            }
        )
        + "\n"
    )


def gallery(args: argparse.Namespace) -> None:
    designs = iter_designs(args.parquet)
    for _ in range(args.skip):
        next(designs)
    episodes = pick_gallery(designs, args.count, args.seed)
    note = "Generated from held-out Crello designs; every gesture comes from the edit it stands for."
    args.out.write_text(gallery_svg(episodes, args.title, note), encoding="utf-8")
    sys.stdout.write(json.dumps([{"id": e["id"], "edits": e["edits"]} for e in episodes]) + "\n")


def showcase(args: argparse.Namespace) -> None:
    """Draw the demo screen for one evaluation episode from recorded base and adapter runs."""
    design_id = args.id.rsplit("-", 1)[0]
    design = next(d for d in iter_designs(args.parquet) if d["id"] == design_id)
    episode = build_episode(design, int(args.id.rsplit("-", 1)[1]), args.seed)
    base = next(json.loads(line) for line in args.base.open(encoding="utf-8") if json.loads(line)["id"] == args.id)
    if args.adapter:
        record = next(
            json.loads(line) for line in args.adapter.open(encoding="utf-8") if json.loads(line)["id"] == args.id
        )
        other, title, sub = _replay(episode, record), "Our adapter", args.adapter_note
    else:
        played = play(episode, planned_policy(episode))
        other, title, sub = (
            (played["scene"], played["messages"], played["calls"]),
            "Our adapter",
            "reference result until the adapter runs",
        )
    args.out.write_text(render_demo(episode, _replay(episode, base), other, title, sub, args.note), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("score")
    command.add_argument("--parquet", required=True, help="a Crello parquet shard")
    command.add_argument("--policy", choices=("planned", "mlx"), required=True)
    command.add_argument("--model", default="mlx-community/Qwen3-VL-4B-Instruct-8bit")
    command.add_argument("--count", type=int, default=20)
    command.add_argument("--skip", type=int, default=0, help="designs to skip from the start of the shard")
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--transcripts", type=Path)
    command.add_argument("--images", type=Path)
    command.set_defaults(action=score)
    command = commands.add_parser("gallery")
    command.add_argument("--parquet", required=True)
    command.add_argument("--count", type=int, default=4)
    command.add_argument("--skip", type=int, default=0)
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--title", default="Freehand requests the model learns to read")
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(action=gallery)
    command = commands.add_parser("showcase")
    command.add_argument("--parquet", required=True, help="the Crello test shard the episode came from")
    command.add_argument("--id", required=True, help="an evaluation episode id")
    command.add_argument("--seed", type=int, default=1042, help="the seed prepare used for evaluation episodes")
    command.add_argument("--base", type=Path, required=True, help="the base model's eval-*.jsonl")
    command.add_argument("--adapter", type=Path, help="the adapter's eval-*.jsonl")
    command.add_argument("--adapter-note", default="LoRA SFT, recorded run")
    command.add_argument("--note", default="Drawn from recorded runs on Crello's test split.")
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(action=showcase)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
