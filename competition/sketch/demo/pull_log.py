"""Pull the demo's kept requests from the Modal volume and turn them into test episodes, so people's marks become a
test set.

    python -m competition.sketch.demo.pull_log --out runs/demo-log [--episodes competition/sketch/data/v4/eval-v4.jsonl]

Downloads halo-sketch-demo-log (Modal workspace duy-le) into <out>/raw. Each request folder holds request.json,
marked.jpg, after.jpg and, when the visitor answered "Did it do what you meant?", feedback.json. The script writes:

- <out>/demo-episodes.jsonl: requests where the visitor picked one of the model's readings (the distinct answers among
  the k it sampled) as what they meant. Their reference edits are that reading's ops. They test other models and later
  versions against an edit a person accepted; for the version that answered, the share of requests with a pick is its
  pass@k on people's intent, and the picked reading's share of the k samples estimates its pass@1.
- <out>/needs-label.jsonl: every other request ("none of these", or not answered) in the same shape, with empty
  `edits`. Each carries the visitor's "what did you mean" and the model's readings under `demo`. A person writes the
  `edits` (patch ops, as in eval-v4.jsonl), then the rows join the test set.

Every row is in eval-v4's shape (id, instruction, image_url, scene, edits, api), with the scene taken from that
design's eval-v4 record; the demo's posters all come from eval-v4 (pack.py). Requests that failed with an error are
counted and skipped.
"""

import argparse
import base64
import json
import os
import subprocess
import sys
from pathlib import Path

VOLUME = "halo-sketch-demo-log"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=Path, default=Path("competition/sketch/data/v4/eval-v4.jsonl"))
    parser.add_argument("--no-pull", action="store_true", help="use <out>/raw as it is")
    args = parser.parse_args()
    raw = args.out / "raw"
    if not args.no_pull:
        raw.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "MODAL_PROFILE": os.environ.get("MODAL_PROFILE", "duy-le")}
        subprocess.run(["uvx", "modal", "volume", "get", "--force", VOLUME, "/", str(raw)], check=True, env=env)  # noqa: S603, S607
    scenes: dict[str, dict] = {}
    for line in args.episodes.open(encoding="utf-8"):
        if line.strip():
            record = json.loads(line)
            scenes.setdefault(record["id"].rsplit("-", 1)[0], record)
    counts = {"labelled": 0, "needs_label": 0, "failed": 0, "unknown_design": 0}
    with (args.out / "demo-episodes.jsonl").open("w", encoding="utf-8") as good, \
         (args.out / "needs-label.jsonl").open("w", encoding="utf-8") as todo:  # fmt: skip
        for request_file in sorted(raw.glob("*/*/request.json")):
            folder = request_file.parent
            request = json.loads(request_file.read_text(encoding="utf-8"))
            if request.get("smoke"):
                continue
            if request.get("error") or not (folder / "marked.jpg").exists():
                counts["failed"] += 1
                continue
            base = scenes.get(request["design"])
            if base is None:
                counts["unknown_design"] += 1
                continue
            answer = json.loads((folder / "feedback.json").read_text(encoding="utf-8")) if (folder / "feedback.json").exists() else {}
            # pick: the reading (distinct answer) the visitor meant, or None for none of them
            pick = answer.get("pick")
            answers = request.get("answers") or [{"ops": request.get("ops", []), "samples": 1}]
            accepted = isinstance(pick, int) and 0 <= pick < len(answers)
            marked = "data:image/jpeg;base64," + base64.b64encode((folder / "marked.jpg").read_bytes()).decode()
            episode = {**{k: v for k, v in base.items() if k not in ("id", "image_url", "edits")},
                       "id": f"demo-{request['id']}", "instruction": "Edit the design as sketched.", "image_url": marked,
                       "edits": answers[pick]["ops"] if accepted else [], "source": "demo",
                       "demo": {"route": request.get("route"), "pick": pick if accepted else None, "meant": answer.get("meant", ""),
                                "answers": answers, "k": request.get("k", 1), "adapter_revision": request.get("adapter_revision")}}  # fmt: skip
            (good if accepted else todo).write(json.dumps(episode) + "\n")
            counts["labelled" if accepted else "needs_label"] += 1
    sys.stdout.write(json.dumps({**counts, "out": str(args.out)}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
