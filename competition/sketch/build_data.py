"""Regenerate the sketch-edit training rows and test episodes from Crello (cyberagent/crello, CDLA-Permissive-2.0).

Deterministic: the same seed gives the same files byte for byte. Training designs come from Crello's train shards
0 and 2 to 10, test episodes from its test shards 0 and 1, so no design is in both.

    python -m competition.sketch.build_data --out competition/sketch/data

writes train.jsonl (the generic rows: plan text in the content of the apply_patches turn), train-muse.jsonl (the same
rows for Muse Glimmer, whose template drops the content of a tool-call turn, so the plan moves to reasoning_content)
and eval.jsonl (200 test episodes).
"""

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

TRAIN_SHARDS = (0, 2, 3, 4, 5, 6, 7, 8, 9, 10)  # shard 1 was held out for local previews
TEST_SHARDS = (0, 1)


def to_muse(row: dict) -> dict:
    """Move the text of an assistant turn that carries tool calls into reasoning_content."""
    messages = json.loads(row["messages"])
    for message in messages:
        if message["role"] == "assistant" and message.get("tool_calls") and message.get("content"):
            message["reasoning_content"] = message["content"]
            message["content"] = None
    return {**row, "messages": json.dumps(messages)}


def _shard(shard: int, per_design: int, seed: int, version: int = 1) -> list[str]:
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    from .crello import iter_designs  # noqa: PLC0415
    from .tasks import build_episode, training_row  # noqa: PLC0415

    path = hf_hub_download("cyberagent/crello", f"data/train-{shard:05d}-of-00031.parquet", repo_type="dataset")
    lines = []
    for design in iter_designs(path):
        for index in range(per_design):
            episode = build_episode(design, index, seed, version=version)
            if episode is not None:
                lines.append(json.dumps(training_row(episode)) + "\n")
    return lines


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("competition/sketch/data"))
    parser.add_argument("--per-design", type=int, default=3)
    parser.add_argument("--eval-count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--version", type=int, default=1, choices=(1, 2, 3),
                        help="generator version of the training rows; the test episodes are always generator v1")  # fmt: skip
    parser.add_argument("--eval-version", type=int, default=1, choices=(1, 2, 3),
                        help="generator of the test episodes: 1 is the frozen test set (eval.jsonl); 3 writes eval-v3.jsonl, "
                             "the same test designs with messier, human-like marks")  # fmt: skip
    parser.add_argument("--eval-only", action="store_true", help="write the test episodes only")
    args = parser.parse_args()
    suffix = "" if args.version == 1 else f"-v{args.version}"
    args.out.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    from .crello import iter_designs  # noqa: PLC0415
    from .tasks import build_episode, eval_record  # noqa: PLC0415

    parts = []
    if not args.eval_only:
        with ProcessPoolExecutor(len(TRAIN_SHARDS)) as pool:
            n = len(TRAIN_SHARDS)
            parts = list(pool.map(_shard, TRAIN_SHARDS, [args.per_design] * n, [args.seed] * n, [args.version] * n))
    rows = 0
    plain_path, muse_path = args.out / f"train{suffix}.jsonl", args.out / f"train-muse{suffix}.jsonl"
    if not args.eval_only:
        with plain_path.open("w", encoding="utf-8") as plain, muse_path.open("w", encoding="utf-8") as muse:
            for lines in parts:
                for line in lines:
                    plain.write(line)
                    muse.write(json.dumps(to_muse(json.loads(line))) + "\n")
                    rows += 1
    made = 0
    eval_path = args.out / ("eval.jsonl" if args.eval_version == 1 else f"eval-v{args.eval_version}.jsonl")
    with eval_path.open("w", encoding="utf-8") as out:
        for shard in TEST_SHARDS:
            path = hf_hub_download("cyberagent/crello", f"data/test-{shard:05d}-of-00004.parquet", repo_type="dataset")
            for design in iter_designs(path):
                episode = build_episode(design, 0, args.seed + 1000, version=args.eval_version)
                if episode is None:
                    continue
                out.write(json.dumps(eval_record(episode)) + "\n")
                made += 1
                if made >= args.eval_count:
                    break
            if made >= args.eval_count:
                break
    report = {"train_rows": rows, "eval_episodes": made}
    written = [eval_path] if args.eval_only else [plain_path, muse_path, eval_path]
    report.update({p.name: _sha(p) for p in written})
    sys.stdout.write(json.dumps(report) + "\n")


if __name__ == "__main__":
    main()
