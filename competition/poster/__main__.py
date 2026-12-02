"""Command line for generating and scoring Halo poster revisions."""

import argparse
import json
import os
import sys
from pathlib import Path

from .corpus import LAYOUT_FAMILIES, build_episode, demonstrate
from .episode import apply_patch, grade_episode, play_episode, scripted_policy
from .model import ChatModel
from .scene import render_svg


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
    train = [build_episode("train", index, args.seed) for index in range(args.train_count)]
    screening = [build_episode("eval", index, args.seed) for index in range(args.eval_count)]
    write_jsonl(args.out / "train.jsonl", map(demonstrate, train))
    write_jsonl(args.out / "screening.jsonl", screening)
    sys.stdout.write(
        json.dumps({"demonstrations": len(train), "screening": len(screening), "output": str(args.out)}) + "\n"
    )


def score(args: argparse.Namespace) -> None:
    if args.policy == "model" and not args.model:
        raise SystemExit("--model is required for model evaluation")
    grades = []
    for index in range(args.count):
        episode = build_episode(args.split, index, args.seed)
        policy = (
            scripted_policy(episode["edits"])
            if args.policy == "oracle"
            else ChatModel(args.base_url, args.model, os.getenv("OPENAI_API_KEY"), args.sampling_seed + index)
        )
        played = play_episode(episode, policy)
        grades.append(dict(id=episode["id"], family=episode["family"], **grade_episode(episode, played)))
    if args.results:
        write_jsonl(args.results, grades)
    succeeded = sum(row["success"] for row in grades)
    sys.stdout.write(
        json.dumps(
            {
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
            }
        )
        + "\n"
    )


def preview(args: argparse.Namespace) -> None:
    episode = build_episode(args.split, args.index, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    scene = episode["scene"]
    (args.out / "start.svg").write_text(render_svg(scene), encoding="utf-8")
    for turn, edit in enumerate(episode["edits"], start=1):
        scene = apply_patch(scene, edit)
        (args.out / f"revision-{turn}.svg").write_text(render_svg(scene), encoding="utf-8")
    write_jsonl(args.out / "briefs.jsonl", episode["requests"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, action in (("generate", generate), ("score", score), ("preview", preview)):
        command = commands.add_parser(name, description=action.__doc__)
        command.add_argument("--seed", type=int, default=42)
        command.set_defaults(action=action)
        if name != "generate":
            command.add_argument("--split", choices=LAYOUT_FAMILIES, default="eval")
        if name == "generate":
            command.add_argument("--out", type=Path, required=True)
            command.add_argument("--train-count", type=positive_int, default=192)
            command.add_argument("--eval-count", type=positive_int, default=36)
        elif name == "score":
            command.add_argument("--policy", choices=("oracle", "model"), required=True)
            command.add_argument("--count", type=positive_int, default=36)
            command.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
            command.add_argument("--model")
            command.add_argument("--sampling-seed", type=int, default=42)
            command.add_argument("--results", type=Path)
        else:
            command.add_argument("--out", type=Path, required=True)
            command.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
