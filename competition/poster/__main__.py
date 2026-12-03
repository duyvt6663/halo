"""Command line for generating and scoring Halo poster revisions."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

from .corpus import (
    LAYOUT_FAMILIES,
    MULTI_MARKS,
    NAMINGS,
    STYLES,
    build_episode,
    build_multi_episode,
    build_multi_mix,
    demonstrate,
    planned_policy,
)
from .episode import apply_patches, grade_episode, play_episode, scripted_policy, turn_patches
from .model import ChatModel
from .scene import render_svg
from .showcase import render_demo


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def generate(args: argparse.Namespace) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    build = build_multi_mix if args.task == "multi" else build_episode
    train = [build("train", index, args.seed) for index in range(args.train_count)]
    screening = [build("eval", index, args.seed) for index in range(args.eval_count)]
    if args.task == "multi":
        write_jsonl(args.out / "train.jsonl", (demonstrate(episode, planned_policy()) for episode in train))
    else:
        write_jsonl(args.out / "train.jsonl", map(demonstrate, train))
    write_jsonl(args.out / "screening.jsonl", screening)
    sys.stdout.write(
        json.dumps({"demonstrations": len(train), "screening": len(screening), "output": str(args.out)}) + "\n"
    )


def load_episode(args: argparse.Namespace, index: int) -> dict:
    if args.task == "multi":
        return build_multi_episode(args.split, index, args.seed, args.marks, args.naming, args.style)
    return build_episode(args.split, index, args.seed)


def score(args: argparse.Namespace) -> None:
    if args.policy == "model" and not args.model:
        raise SystemExit("--model is required for model evaluation")
    grades = []
    for index in range(args.count):
        episode = load_episode(args, index)
        if args.policy == "oracle":
            policy = scripted_policy(episode["edits"])
        elif args.policy == "planned":
            if args.task != "multi":
                raise SystemExit("--policy planned reads multi-mark requests; use --task multi")
            policy = planned_policy()
        else:
            policy = ChatModel(args.base_url, args.model, os.getenv("OPENAI_API_KEY"), args.sampling_seed + index)
        started = time.monotonic()
        played = play_episode(episode, policy)
        seconds = round(time.monotonic() - started, 2)
        grade = grade_episode(episode, played)
        grades.append(dict(id=episode["id"], family=episode["family"], seconds=seconds, **grade))
        if args.transcripts:
            with args.transcripts.open("a", encoding="utf-8") as output:
                output.write(json.dumps({"id": episode["id"], "grade": grade, "messages": played["messages"]}) + "\n")
    if args.results:
        write_jsonl(args.results, grades)
    succeeded = sum(row["success"] for row in grades)
    tool_counts: dict[str, int] = {}
    for row in grades:
        for name, count in row["tool_counts"].items():
            tool_counts[name] = tool_counts.get(name, 0) + count
    sys.stdout.write(
        json.dumps(
            {
                "task": args.task,
                **({"marks": args.marks, "naming": args.naming, "style": args.style} if args.task == "multi" else {}),
                "policy": args.policy,
                "dataset_seed": args.seed,
                "sampling_seed": args.sampling_seed,
                "episodes": len(grades),
                "successes": succeeded,
                "pass_rate": succeeded / len(grades),
                "requested_edits": sum(sum(row["requested_edits"]) for row in grades),
                "preserved_revisions": sum(sum(row["preserved_layers"]) for row in grades),
                "mean_calls_on_success": (
                    sum(row["calls"] for row in grades if row["success"]) / succeeded if succeeded else None
                ),
                "invalid_calls": sum(row["errors"] for row in grades),
                "total_edits": sum(len(row["requested_edits"]) for row in grades),
                "tool_counts": tool_counts,
                "mean_seconds": round(sum(row["seconds"] for row in grades) / len(grades), 2),
            }
        )
        + "\n"
    )


def preview(args: argparse.Namespace) -> None:
    episode = load_episode(args, args.index)
    args.out.mkdir(parents=True, exist_ok=True)
    scene = episode["scene"]
    (args.out / "start.svg").write_text(render_svg(scene), encoding="utf-8")
    for turn, edit in enumerate(episode["edits"], start=1):
        scene = apply_patches(scene, turn_patches(edit))
        (args.out / f"revision-{turn}.svg").write_text(render_svg(scene), encoding="utf-8")
    write_jsonl(args.out / "briefs.jsonl", episode["requests"])


def showcase(args: argparse.Namespace) -> None:
    """Draw the demo screen for one recorded multi-mark episode: its marks, the recorded result and the target."""
    record = next(
        (json.loads(line) for line in args.transcripts.open(encoding="utf-8") if json.loads(line)["id"] == args.id),
        None,
    )
    if record is None:
        raise SystemExit(f"{args.id} is not in {args.transcripts}")
    head, naming, split, index = args.id.split("-")
    style = "loose" if head.startswith("loose") else "exact"
    episode = build_multi_episode(split, int(index), args.seed, int(head[5:]), naming, style)
    replies = iter(message for message in record["messages"] if message["role"] == "assistant")
    played = play_episode(episode, lambda _messages, _tools: next(replies))
    base = played["snapshots"][0] or episode["scene"]
    target_run = play_episode(episode, planned_policy())
    target = apply_patches(episode["scene"], turn_patches(episode["edits"][0]))
    svg = render_demo(episode, base, target, record["messages"], target_run["messages"])
    if args.font_dir:
        import base64

        faces = "".join(
            f"@font-face{{font-family:'{family}';src:url(data:font/woff2;base64,"
            f"{base64.b64encode((args.font_dir / name).read_bytes()).decode()}) format('woff2');}}"
            for family, name in (("Geist", "geist-latin.woff2"), ("Geist Mono", "geist-mono-latin.woff2"))
        )
        svg = svg.replace(">", f"><defs><style>{faces}</style></defs>", 1)
    args.out.write_text(svg, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, action in (("generate", generate), ("score", score), ("preview", preview), ("showcase", showcase)):
        command = commands.add_parser(name, description=action.__doc__)
        command.add_argument("--seed", type=int, default=42)
        command.set_defaults(action=action)
        if name != "generate":
            command.add_argument("--split", choices=LAYOUT_FAMILIES, default="eval")
            command.add_argument("--task", choices=("pairs", "multi"), default="pairs")
            command.add_argument(
                "--marks", type=int, choices=MULTI_MARKS, default=2, help="multi task: marks in turn one"
            )
            command.add_argument(
                "--naming", choices=NAMINGS, default="marks", help="multi task: name each layer or not"
            )
            command.add_argument(
                "--style",
                choices=STYLES,
                default="exact",
                help="multi task: marks inside layers, or nearest-layer marks",
            )
        if name == "generate":
            command.add_argument("--out", type=Path, required=True)
            command.add_argument(
                "--task", choices=("pairs", "multi"), default="pairs", help="multi: mixed mark counts and styles"
            )
            command.add_argument("--train-count", type=positive_int, default=192)
            command.add_argument("--eval-count", type=positive_int, default=36)
        elif name == "score":
            command.add_argument("--policy", choices=("oracle", "planned", "model"), required=True)
            command.add_argument("--count", type=positive_int, default=36)
            command.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
            command.add_argument("--model")
            command.add_argument("--sampling-seed", type=int, default=42)
            command.add_argument("--results", type=Path)
            command.add_argument("--transcripts", type=Path, help="append each episode's messages and grade")
        elif name == "showcase":
            command.add_argument("--transcripts", type=Path, required=True, help="score --transcripts output")
            command.add_argument("--id", required=True, help="a multi-mark episode id from that file")
            command.add_argument("--out", type=Path, required=True)
            command.add_argument("--font-dir", type=Path, help="embed Geist from this folder's woff2 files")
        else:
            command.add_argument("--out", type=Path, required=True)
            command.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
