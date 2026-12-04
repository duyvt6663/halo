"""Build sketch-to-SVG training rows and test requests (svg_task.py) from Crello designs and Tabler icons.

    python -m competition.sketch.build_svg_data --out competition/sketch/data/svg [--replay competition/sketch/data/replay.jsonl]

Downloads @tabler/icons at a pinned version (MIT) from the npm registry. Training rows: icons from the train split of
name families, drawn on Crello's train shards 0 and 2 to 10. Test requests: Crello's test shards 0 and 1, half with
icons from held-out name families ("unseen"), half with train-split icons ("seen"). Writes train-svg.jsonl,
train-svg-mix.jsonl (with the general replay rows, shuffled with the seed) and eval-svg.jsonl.
"""

import argparse
import hashlib
import io
import json
import random
import sys
import tarfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

TABLER = "https://registry.npmjs.org/@tabler/icons/-/icons-3.55.0.tgz"
TRAIN_SHARDS = (0, 2, 3, 4, 5, 6, 7, 8, 9, 10)
TEST_SHARDS = (0, 1)


def fetch_icons(root: Path) -> Path:
    """Unpack @tabler/icons 3.55.0 under root/tabler (once)."""
    target = root / "tabler"
    if (target / "package" / "icons.json").exists():
        return root
    target.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(TABLER, headers={"User-Agent": "halo-sketch/1.0"})
    with urllib.request.urlopen(request, timeout=300) as response:  # noqa: S310 - a pinned npm tarball
        data = response.read()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        members = [
            m for m in tar.getmembers() if m.isfile() and not m.name.startswith(("/", "..")) and ".." not in m.name
        ]
        tar.extractall(target, members=members, filter="data")
    return root


def _shard(shard: int, icon_root: str, per_design: int, seed: int, composed_share: float = 0.0) -> list[str]:
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    from . import svg_task  # noqa: PLC0415
    from .crello import iter_designs  # noqa: PLC0415

    all_icons = svg_task.load_icons(Path(icon_root))
    splits = svg_task.assign_splits(all_icons)
    icons = [i for i in all_icons if splits[i.name] == "train"]
    path = hf_hub_download("cyberagent/crello", f"data/train-{shard:05d}-of-00031.parquet", repo_type="dataset")
    rng = random.Random(f"{seed}/{shard}")
    lines = []
    for design in iter_designs(path):
        for index in range(per_design):
            icon = svg_task.composed_icon(rng) if rng.random() < composed_share else rng.choice(icons)
            try:
                row = svg_task.training_row(svg_task.build_svg_episode(design, icon, index, seed))
            except ValueError:
                continue
            lines.append(json.dumps(row) + "\n")
    return lines


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("competition/sketch/data/svg"))
    parser.add_argument("--icons", type=Path, default=Path("/tmp/halo-icons"))
    parser.add_argument("--replay", type=Path, default=None, help="general replay rows to mix in")
    parser.add_argument("--per-design", type=int, default=2)
    parser.add_argument("--eval-count", type=int, default=300)
    parser.add_argument(
        "--composed-share", type=float, default=0.0, help="share of training rows with composed shapes"
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fetch_icons(args.icons)

    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    from . import svg_task  # noqa: PLC0415
    from .crello import iter_designs  # noqa: PLC0415

    n = len(TRAIN_SHARDS)
    with ProcessPoolExecutor(n) as pool:
        parts = list(pool.map(_shard, TRAIN_SHARDS, [str(args.icons)] * n, [args.per_design] * n, [args.seed] * n,
                              [args.composed_share] * n))  # fmt: skip
    train = [line for part in parts for line in part]
    (args.out / "train-svg.jsonl").write_text("".join(train), encoding="utf-8")
    mix = list(train)
    if args.replay:
        mix += args.replay.read_text(encoding="utf-8").splitlines(keepends=True)
    random.Random(args.seed).shuffle(mix)
    (args.out / "train-svg-mix.jsonl").write_text("".join(mix), encoding="utf-8")
    # The pilot (review F7): 1,000 sketch rows and a quarter as many replay rows, to measure before scaling.
    pilot_rng = random.Random(args.seed + 1)
    replay = args.replay.read_text(encoding="utf-8").splitlines(keepends=True) if args.replay else []
    pilot = pilot_rng.sample(train, min(1000, len(train))) + pilot_rng.sample(replay, min(250, len(replay)))
    pilot_rng.shuffle(pilot)
    (args.out / "train-svg-pilot.jsonl").write_text("".join(pilot), encoding="utf-8")

    icons = svg_task.load_icons(args.icons)
    splits = svg_task.assign_splits(icons)
    unseen = [i for i in icons if splits[i.name] == "test"]
    seen = [i for i in icons if splits[i.name] == "train"]
    rng = random.Random(args.seed + 1000)
    made = 0
    with (args.out / "eval-svg.jsonl").open("w", encoding="utf-8") as out:
        for shard in TEST_SHARDS:
            path = hf_hub_download("cyberagent/crello", f"data/test-{shard:05d}-of-00004.parquet", repo_type="dataset")
            for design in iter_designs(path):
                split = "unseen" if made % 2 == 0 else "seen"
                icon = rng.choice(unseen if split == "unseen" else seen)
                episode = svg_task.build_svg_episode(design, icon, 0, args.seed + 1000)
                record = svg_task.eval_record(episode)
                record["split"] = split
                out.write(json.dumps(record) + "\n")
                made += 1
                if made >= args.eval_count:
                    break
            if made >= args.eval_count:
                break
    report = {"train_rows": len(train), "mix_rows": len(mix), "eval": made, "icons": len(icons),
              "unseen_icons": len(unseen)}  # fmt: skip
    report.update({p.name: _sha(p) for p in sorted(args.out.glob("*.jsonl"))})
    sys.stdout.write(json.dumps(report) + "\n")


if __name__ == "__main__":
    main()
