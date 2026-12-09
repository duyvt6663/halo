"""Regenerate the sketch-edit training rows and test episodes from Crello (cyberagent/crello, CDLA-Permissive-2.0).

Deterministic: the same seed gives the same files byte for byte. Training designs come from Crello's train shards
0 and 2 to 10, test episodes from its test shards 0 and 1, so no design is in both.

    python -m competition.sketch.build_data --out competition/sketch/data

writes train.jsonl (the generic rows: plan text in the content of the apply_patches turn), train-muse.jsonl (the same
rows for Muse Glimmer, whose template drops the content of a tool-call turn, so the plan moves to reasoning_content)
and eval.jsonl (200 test episodes).

Generator v4 (text, colour and style edits) plays its requests under tool API 2 on rich designs (markup.py). Its word
edits need each text's word positions, which Tesseract reads once per text image; wordboxes.json in --out keeps them,
and a build that finds it there reuses it, so the same file gives the same rows without Tesseract:

    python -m competition.sketch.build_data --out competition/sketch/data --version 4 --eval-version 4 \
        --replay competition/sketch/data/replay.jsonl

writes train-v4.jsonl and train-muse-v4.jsonl, eval-v4.jsonl (the frozen test designs with v4 marks), and
train-v4-mix.jsonl: v4's Muse rows, generator v2's rows played under API 2 (one per design), and the replay rows,
shuffled with the seed.

Generator v6 (grammar.py: a referent such as an arrow pointing at a layer, plus an action written or drawn at its other
end or beside it) builds the same way:

    python -m competition.sketch.build_data --out competition/sketch/data/v42 --version 6 --eval-version 6 \
        --mix 6=0.6,4=0.4 --prompt 6 [--replay replay.jsonl]

writes train-v6.jsonl and train-muse-v6.jsonl, eval-v6.jsonl (the frozen test designs with v6 marks, no noteless
resizes), and train-v6-mix.jsonl: the sketch rows in the --mix shares (v6's rows and, for each other generator named,
rows of that generator on the same training designs, sampled to its share), as Muse rows, plus any replay rows, shuffled
with the seed. --prompt 6 plays every row (and the replay rows that carry the sketch prompt) under
markup.SYSTEM_PROMPT_V6, and writes "prompt": 6 into each test episode, so score-endpoint and eval.sh play it so.

v4.2's mix (train-v42-mix.jsonl): 13,300 sketch rows, v6 55%, v4 30% and generator 5's focus rows 15% (requests with
a swap or a word edit, seed 43, as v4.1's), plus every replay row v4.1 trained on (replay.jsonl, in train-v4-mix.jsonl,
and v41/replay-v41.jsonl), all under prompt 6 (the replay rows carry no sketch prompt, so they stay as they are):

    python -m competition.sketch.build_data --out competition/sketch/data/v42 --version 6 --train-only --prompt 6 \
        --mix 6=0.55,4=0.30,5=0.15 --sketch-rows 13300 --replay competition/sketch/data/replay.jsonl \
        --replay competition/sketch/data/v41/replay-v41.jsonl --mix-out competition/sketch/data/v42/train-v42-mix.jsonl
"""

import argparse
import hashlib
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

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


def _api(version: int, api: int | None) -> int:
    return api or (2 if version >= 4 else 1)


def _shard(
    shard: int,
    per_design: int,
    seed: int,
    version: int = 1,
    api: int = 1,
    cache: str | None = None,
    prompt: int | None = None,
    clean: bool = False,
) -> list[str]:
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    from .crello import iter_designs  # noqa: PLC0415
    from .tasks import build_episode, training_row  # noqa: PLC0415

    if api == 2:
        from . import markup  # noqa: PLC0415

        markup.use_word_cache(Path(cache), Path(cache).with_name(f"wordboxes-part-{shard}-v{version}.json"))
    path = hf_hub_download("cyberagent/crello", f"data/train-{shard:05d}-of-00031.parquet", repo_type="dataset")
    lines = []
    for design in iter_designs(path, rich=api == 2):
        for index in range(per_design):
            episode = build_episode(design, index, seed, version=version, clean=clean)
            if episode is not None:
                episode["api"] = api
                if prompt:
                    episode["prompt"] = prompt
                lines.append(json.dumps(training_row(episode)) + "\n")
    if api == 2:
        markup.save_word_cache()
    return lines


def _build(
    per_design: int, seed: int, version: int, api: int, cache: Path, prompt: int | None = None, clean: bool = False
) -> list[str]:
    with ProcessPoolExecutor(len(TRAIN_SHARDS)) as pool:
        n = len(TRAIN_SHARDS)
        parts = pool.map(
            _shard,
            TRAIN_SHARDS,
            [per_design] * n,
            [seed] * n,
            [version] * n,
            [api] * n,
            [str(cache)] * n,
            [prompt] * n,
            [clean] * n,
        )
        return [line for lines in parts for line in lines]


def _merge_caches(cache: Path) -> None:
    """Fold the per-shard word caches into cache, so the next build reads them all."""
    merged = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    for part in sorted(cache.parent.glob("wordboxes-part-*.json")):
        merged.update(json.loads(part.read_text(encoding="utf-8")))
        part.unlink()
    cache.write_text(json.dumps(merged, sort_keys=True), encoding="utf-8")


def _publish(path: Path, lines) -> None:
    """Write lines to a temporary sibling, then replace path with it, so a failed or overlapping build never leaves a
    truncated file where a finished one was."""
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            for line in lines:
                handle.write(line)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _replay_prompt(line: str, prompt: int | None) -> str:
    """A replay row under prompt version prompt: one whose system message is API 2's first sketch prompt gets the
    other version's; every other row (general chat, its own system message or none) is kept byte for byte."""
    if not prompt or prompt == 4:
        return line
    from . import markup  # noqa: PLC0415

    row = json.loads(line)
    messages = json.loads(row["messages"])
    if not messages or messages[0].get("role") != "system" or messages[0].get("content") != markup.SYSTEM_PROMPT:
        return line
    messages[0] = {**messages[0], "content": markup.system_prompt(prompt)}
    return json.dumps({**row, "messages": json.dumps(messages)})


def _mix(rows: list[str], replay: str, seed: int, prompt: int | None = None) -> list[str]:
    """The v4 mix: the generic rows as Muse rows, and every nonempty replay row (one per line, the last one too),
    shuffled with the seed. Replay rows that carry the sketch prompt take prompt version prompt."""
    mix = [json.dumps(to_muse(json.loads(line))) + "\n" for line in rows]
    mix += [_replay_prompt(line.strip(), prompt) + "\n" for line in replay.splitlines() if line.strip()]
    Random(seed).shuffle(mix)
    return mix


def _weights(text: str) -> dict[int, float]:
    """--mix "6=0.6,4=0.4": each generator's share of the mix's sketch rows."""
    weights = {}
    for part in text.split(","):
        version, _, share = part.partition("=")
        weights[int(version)] = float(share)
    if 6 not in weights or any(v < 4 or v > 6 or w <= 0 for v, w in weights.items()):
        raise ValueError("--mix names generator 6 and others of 4 to 6 (API 2), each with a positive share")
    return weights


# v4.1's generator-5 rows were its focus rows: requests holding a swap or a word edit, built with the training seed + 1
# (--seed 43); a v6 mix that names generator 5 takes the same.
FOCUS_SEED = {5: 1}


def _focus(line: str) -> bool:
    """A row whose reference edits hold a swap or a word edit (v4.1's generator-5 focus rows)."""
    for message in json.loads(json.loads(line)["messages"]):
        for call in message.get("tool_calls") or []:
            if call["function"]["name"] == "apply_patches":
                ops = json.loads(call["function"]["arguments"])["ops"]
                return any(op["op"] in ("swap", "text") for op in ops)
    return False


def _mix_v6(
    lines: list[str],
    weights: dict[int, float],
    per_design: int,
    seed: int,
    cache: Path,
    prompt: int | None = None,
    total: int | None = None,
    clean: bool = False,
) -> tuple[list, dict]:
    """The v6 mix's sketch rows. With total, each generator gets round(total x its share) rows (v6's sampled down from
    lines); without, v6 keeps every row and the others are sized to it. Another generator's rows are built on the same
    training designs (generator 5: its focus rows, seed + 1), at enough requests per design, and sampled down."""
    whole = sum(weights.values())
    if total:
        want6 = round(total * weights[6] / whole)
        if want6 > len(lines):
            raise ValueError(f"--sketch-rows {total} wants {want6} v6 rows; raise --per-design ({len(lines)} built)")
        lines = list(lines)
        Random(f"{seed}/mix/6").shuffle(lines)
        lines = lines[:want6]
    rows, counts = list(lines), {6: len(lines)}
    for version, share in sorted(weights.items()):
        if version == 6:
            continue
        want = round(total * share / whole) if total else round(len(lines) * share / weights[6])
        per = max(1, math.ceil(per_design * want / len(lines))) * (4 if version in FOCUS_SEED else 1)
        while True:
            other = _build(per, seed + FOCUS_SEED.get(version, 0), version, 2, cache, prompt, clean)
            if version in FOCUS_SEED:
                other = [line for line in other if _focus(line)]
            if len(other) >= want or per >= 16:
                break
            per *= 2
        Random(f"{seed}/mix/{version}").shuffle(other)
        rows += other[:want]
        counts[version] = min(want, len(other))
    return rows, counts


def _lines(path: Path) -> int:
    return sum(1 for line in path.open(encoding="utf-8") if line.strip())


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
    parser.add_argument(
        "--version",
        type=int,
        default=1,
        choices=(1, 2, 3, 4, 5, 6),
        help="generator version of the training rows (5: v4 weighted to swaps and word edits, for v4.1; 6: v4's marks "
        "and grammar.py's referent-plus-action marks, for v4.2)",
    )
    parser.add_argument("--api", type=int, default=None, choices=(1, 2),
                        help="tool API the training rows are played under (default: 2 for generator v4, else 1)")  # fmt: skip
    parser.add_argument("--eval-version", type=int, default=1, choices=(1, 2, 3, 4, 6),
                        help="generator of the test episodes: 1 is the frozen test set (eval.jsonl); 3, 4 and 6 write "
                             "eval-v3.jsonl, eval-v4.jsonl and eval-v6.jsonl, the same test designs with messier, "
                             "human-like marks (6: no noteless resizes, whose size the marks don't fix)")  # fmt: skip
    parser.add_argument("--eval-api", type=int, default=None, choices=(1, 2),
                        help="tool API of the test episodes (default: 2 for generator v4, else 1); "
                             "--eval-version 1 --eval-api 2 writes eval-v1-api2.jsonl, the frozen requests under API 2")  # fmt: skip
    parser.add_argument("--eval-only", action="store_true", help="write the test episodes only")
    parser.add_argument("--train-only", action="store_true", help="write the training rows only")
    parser.add_argument("--exclude", type=Path, action="append", default=[],
                        help="a test file whose designs to leave out: with a new --seed, fresh test items on designs that "
                             "test never used (competition/sketch/fresh_items.sh)")  # fmt: skip
    parser.add_argument("--eval-file", type=Path, default=None, help="where to write the test episodes")
    parser.add_argument("--replay", type=Path, action="append", default=[],
                        help="with --version 4: write train-v4-mix.jsonl with these general replay rows; with --version "
                             "6: add them to the v6 mix (repeat for several files)")  # fmt: skip
    parser.add_argument("--sketch-rows", type=int, default=None,
                        help="with --version 6: the mix's sketch rows in all, split by the --mix shares (default: every "
                             "v6 row, the others sized to it)")  # fmt: skip
    parser.add_argument("--mix-out", type=Path, default=None,
                        help="with --version 6: where to write the mix (default: --out/train-v6-mix.jsonl)")  # fmt: skip
    parser.add_argument("--prompt", type=int, default=None, choices=(4, 6),
                        help="API 2 system prompt version of every row built (the replay rows only if they carry the "
                             "sketch prompt) and of the test episodes: 4 (the default, markup.SYSTEM_PROMPT) or 6 "
                             "(markup.SYSTEM_PROMPT_V6, which reads each mark by its context)")  # fmt: skip
    parser.add_argument("--clean", action="store_true",
                        help="build with the generator fixes of 9 December 2026 (scene.CLEAN): every file named as "
                             "without, but its rows and test episodes are new")  # fmt: skip
    parser.add_argument("--mix", default="6=0.6,4=0.4",
                        help="with --version 6: each generator's share of train-v6-mix.jsonl's sketch rows, e.g. "
                             "6=0.6,4=0.4 (the default) or 6=0.6,4=0.25,5=0.15")  # fmt: skip
    args = parser.parse_args()
    api, eval_api = _api(args.version, args.api), _api(args.eval_version, args.eval_api)
    if (args.version >= 4 and api == 1 and not args.eval_only) or (args.eval_version >= 4 and eval_api == 1):
        parser.error("generator v4 needs tool API 2 (its text, colour and style edits don't exist in API 1)")
    if args.replay and args.version not in (4, 6):
        parser.error("--replay builds the v4 or v6 mix; use it with --version 4 or 6")
    prompt = None if args.prompt == 4 else args.prompt  # 4 is API 2's own prompt: rows and files as without --prompt
    if prompt and ((api == 1 and not args.eval_only) or (eval_api == 1 and not args.train_only)):
        parser.error("--prompt picks an API 2 prompt; the rows or test episodes asked for are under API 1")
    try:
        weights = _weights(args.mix) if args.version == 6 else None
    except ValueError as error:
        parser.error(str(error))
    suffix = ("" if args.version == 1 else f"-v{args.version}") + ("-api2" if api == 2 and args.version < 4 else "")
    if api == 2 and args.version < 4 and not suffix.startswith("-v"):
        suffix = "-v1" + suffix
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / "wordboxes.json"

    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    from .crello import iter_designs  # noqa: PLC0415
    from .tasks import build_episode, eval_record  # noqa: PLC0415

    rows, extra = 0, {}
    replay = "\n".join(path.read_text(encoding="utf-8").rstrip("\n") for path in args.replay)  # one file: as it was
    plain_path, muse_path = args.out / f"train{suffix}.jsonl", args.out / f"train-muse{suffix}.jsonl"
    written = []
    if not args.eval_only:
        lines = _build(args.per_design, args.seed, args.version, api, cache, prompt, args.clean)
        _publish(plain_path, lines)
        _publish(muse_path, (json.dumps(to_muse(json.loads(line))) + "\n" for line in lines))
        rows = len(lines)
        written += [plain_path, muse_path]
        if args.version == 4 and args.replay:
            old = _build(1, args.seed, 2, 2, cache, prompt, args.clean)  # generator v2's requests, played under API 2
            mix = _mix(lines + old, replay, args.seed, prompt)
            mix_path = args.out / "train-v4-mix.jsonl"
            _publish(mix_path, mix)
            written.append(mix_path)
        if args.version == 6:
            sketch, mixed = _mix_v6(
                lines, weights, args.per_design, args.seed, cache, prompt, args.sketch_rows, args.clean
            )
            mix = _mix(sketch, replay, args.seed, prompt)
            mix_path = args.mix_out or args.out / "train-v6-mix.jsonl"
            mix_path.parent.mkdir(parents=True, exist_ok=True)
            _publish(mix_path, mix)
            written.append(mix_path)
            extra["mix_rows"] = {f"v{v}": n for v, n in mixed.items()}
            extra["mix_rows"].update({path.name: _lines(path) for path in args.replay})
            extra["mix_rows"]["total"] = len(mix)
    if args.train_only:
        if api == 2:
            _merge_caches(cache)
            written.append(cache)
        sys.stdout.write(json.dumps({"train_rows": rows, **extra, **{p.name: _sha(p) for p in written}}) + "\n")
        return
    if eval_api == 2:
        from . import markup  # noqa: PLC0415

        markup.use_word_cache(cache, cache.with_name("wordboxes-part-eval.json"))
    name = "eval" if args.eval_version == 1 and eval_api == 1 else f"eval-v{args.eval_version}"
    eval_path = (
        args.eval_file or args.out / f"{name}{'-api2' if eval_api == 2 and args.eval_version < 4 else ''}.jsonl"
    )
    used = {json.loads(line)["id"].rsplit("-", 1)[0] for path in args.exclude for line in path.open() if line.strip()}
    records = []
    for shard in TEST_SHARDS:
        path = hf_hub_download("cyberagent/crello", f"data/test-{shard:05d}-of-00004.parquet", repo_type="dataset")
        for design in iter_designs(path, rich=eval_api == 2):
            if design["id"] in used:
                continue
            episode = build_episode(
                design, 0, args.seed + 1000, version=args.eval_version, exact=args.eval_version == 6, clean=args.clean
            )
            if episode is None:
                continue
            episode["api"] = eval_api
            if prompt:
                episode["prompt"] = prompt  # the record carries it, so score-endpoint plays it with that prompt
            records.append(json.dumps(eval_record(episode)) + "\n")
            if len(records) >= args.eval_count:
                break
        if len(records) >= args.eval_count:
            break
    _publish(eval_path, records)
    made = len(records)
    if eval_api == 2:
        markup.save_word_cache()
    if api == 2 or eval_api == 2:
        _merge_caches(cache)
        written.append(cache)
    report = {"train_rows": rows, **extra, "eval_episodes": made}
    report.update({p.name: _sha(p) for p in [*written, eval_path]})
    sys.stdout.write(json.dumps(report) + "\n")


if __name__ == "__main__":
    main()
