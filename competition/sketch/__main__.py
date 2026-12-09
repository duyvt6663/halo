"""Command line for the sketch task: preview episodes and score a policy."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import markup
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
    if args.wordboxes:  # generator v4's word edits: the word positions the episode was built with
        from . import markup  # noqa: PLC0415

        markup.use_word_cache(args.wordboxes, args.out.with_suffix(".wordboxes.json"))
    designs = iter_designs(args.parquet, rich=args.version >= 4)
    design = next(d for d in designs if d["id"] == design_id)
    episode = build_episode(design, int(args.id.rsplit("-", 1)[1]), args.seed, version=args.version)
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
    page = render_demo(episode, _replay(episode, base), other, title, sub, args.note, base_title=args.base_title)
    args.out.write_text(page, encoding="utf-8")


def score_endpoint(args: argparse.Namespace) -> None:
    """Score a model behind any OpenAI-compatible endpoint on prepared evaluation episodes (eval.jsonl)."""
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415 - only this command runs episodes in threads

    from .http_policy import HTTPPolicy  # noqa: PLC0415 - keeps the local scorer free of network code

    episodes = [json.loads(line) for line in args.episodes.open(encoding="utf-8")][: args.count]
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    pixels = None
    if args.judge:
        from . import judge  # noqa: PLC0415 - only the judged evaluation renders options

        pixels = judge.load_pixels(str(args.judge))

    def one(episode):
        policy = HTTPPolicy(
            args.base_url,
            args.model,
            args.temperature,
            args.top_p,
            args.seed,
            args.max_tokens,
            api_key,
            args.seed_field,
        )
        started = time.monotonic()
        try:
            played = play(episode, policy, prompt=args.prompt)
            outcome, error = grade(episode, played["scene"]), None
            if pixels is not None and episode.get("api", 1) == 2:
                ops = judge.ops_of(played["messages"])
                picked = {"family": "none", "options": 0, "asked": 0}
                if ops and played["scene"] is not None:
                    try:
                        picked = judge.choose(judge.with_pixels(episode, pixels), ops, args.base_url, args.model,
                                              api_key, args.judge_margin, args.judge_mode)  # fmt: skip
                        judged = grade(episode, markup.apply_ops(episode["scene"], picked["ops"]))
                    except (KeyError, ValueError, RuntimeError, OSError) as exc:
                        picked, judged = {"family": "error", "error": repr(exc)[:200]}, outcome
                else:
                    judged = outcome
                outcome = {**judged, "own_success": outcome["success"], "judge": picked}
        except Exception as exc:  # noqa: BLE001 - a failed request scores as a failed episode
            played = {"calls": 0, "errors": 1, "messages": []}
            outcome = {"success": False, "edits": [False] * len(episode["edits"]), "unrelated_unchanged": False}
            error = repr(exc)[:300]
        return {
            "id": episode["id"],
            "ops": [op["op"] for op in episode["edits"]],
            **outcome,
            "calls": played["calls"],
            "errors": played["errors"],
            "prompt_tokens": policy.prompt_tokens,
            "completion_tokens": policy.completion_tokens,
            "seconds": round(time.monotonic() - started, 2),
            "error": error,
            "messages": [m for m in played["messages"] if m["role"] != "user"],
        }

    with ThreadPoolExecutor(args.concurrency) as pool:
        rows = list(pool.map(one, episodes))
    with args.out.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")
    by_op: dict[str, list[bool]] = {}
    for row in rows:
        for op, ok in zip(row["ops"], row["edits"], strict=True):
            by_op.setdefault(op, []).append(ok)
    sys.stdout.write(
        json.dumps(
            {
                "model": args.model,
                "seed": args.seed,
                "episodes": len(rows),
                "passed": sum(r["success"] for r in rows),
                "pass_rate": round(sum(r["success"] for r in rows) / max(1, len(rows)), 4),
                **(
                    {
                        "own_passed": sum(r.get("own_success", r["success"]) for r in rows),
                        "judge_changed": sum(
                            1 for r in rows if r.get("judge", {}).get("family") not in (None, "own", "none")
                        ),
                        "judge_errors": sum(1 for r in rows if r.get("judge", {}).get("family") == "error"),
                    }
                    if args.judge
                    else {}
                ),  # fmt: skip
                "edit_accuracy": {op: round(sum(v) / len(v), 4) for op, v in by_op.items()},
                "unrelated_unchanged": sum(r["unrelated_unchanged"] for r in rows),
                "invalid_calls": sum(r["errors"] for r in rows),
                "request_errors": sum(1 for r in rows if r["error"]),
                "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
                "completion_tokens": sum(r["completion_tokens"] for r in rows),
                "mean_seconds": round(sum(r["seconds"] for r in rows) / max(1, len(rows)), 2),
            }
        )
        + "\n"
    )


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
    command.add_argument("--version", type=int, default=1, choices=(1, 2, 3, 4), help="the episodes' generator")
    command.add_argument("--wordboxes", type=Path, help="generator v4: the word-box cache (data/v4/wordboxes.json)")
    command.add_argument("--base", type=Path, required=True, help="the base model's eval-*.jsonl")
    command.add_argument("--adapter", type=Path, help="the adapter's eval-*.jsonl")
    command.add_argument("--adapter-note", default="LoRA SFT, recorded run")
    command.add_argument("--base-title", default="Base Qwen3-VL-4B", help="the base panel's title")
    command.add_argument("--note", default="Drawn from recorded runs on Crello's test split.")
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(action=showcase)
    command = commands.add_parser("score-endpoint")
    command.add_argument("--episodes", type=Path, required=True, help="eval.jsonl from the prepare stage")
    command.add_argument("--judge", type=Path, help="layer pictures (judge.py pixels): pick among rendered readings")
    command.add_argument("--judge-mode", choices=("letter", "think"), default="letter")
    command.add_argument("--judge-margin", type=float, default=0.0, help="lead an option needs over the own answer")
    command.add_argument("--base-url", required=True, help="an OpenAI-compatible base URL ending in /v1")
    command.add_argument("--model", required=True)
    command.add_argument("--api-key-env", help="name of the environment variable holding the API key")
    command.add_argument("--count", type=int, default=200)
    command.add_argument("--seed", type=int, default=0)
    command.add_argument("--temperature", type=float, default=0.7)
    command.add_argument("--top-p", type=float, default=0.8)
    command.add_argument("--max-tokens", type=int, default=2048)
    command.add_argument("--concurrency", type=int, default=6)
    command.add_argument(
        "--seed-field", default="seed", help="the request field for the seed; Mistral uses random_seed"
    )
    command.add_argument(
        "--prompt",
        type=int,
        choices=(4, 6),
        default=None,
        help="API 2 system prompt version (markup.PROMPTS); default: the episode's own, else 4",
    )
    command.add_argument("--out", type=Path, required=True)
    command.set_defaults(action=score_endpoint)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
