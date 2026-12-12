#!/usr/bin/env bash
# Download the sketch-edit data into competition/sketch/data (run from the root of this checkout):
#   bash competition/sketch/get_data.sh           # every test file and training set
#   bash competition/sketch/get_data.sh --eval    # the test files only (what eval.sh needs)
# Test files: v43/eval-300.jsonl (the entry's test: 300 held-out Crello designs, one request each, 100 drawn the way of
# each of generators 1, 4 and 6, built with build_data --clean; the field "marks" names the style), and the earlier
# tests v4/eval-v4.jsonl, v4/eval-v1-api2.jsonl and eval.jsonl (API 1), and human/eval-human.jsonl (86 requests drawn by
# hand by people, with the same answer key; human/README.md in the dataset repo). Training sets: v42/train-v42-mix.jsonl (v4.2,
# the entry), v41/train-v41-mix.jsonl (v4.1; its parts v41/replay-v41.jsonl and v41/train-muse-v5-focus.jsonl
# alongside), v4/train-v4-mix.jsonl (v4), train-v2-mix.jsonl (v2 and v3), train-muse.jsonl (v1). The sketch rows rebuild from Crello with python -m competition.sketch.build_data
# (--version 4 needs Tesseract, or the word-box cache v4/wordboxes.json); the general replay rows inside the mixes were
# sampled from the base model (competition/sketch/replay.py).
set -euo pipefail
REPO="${SKETCH_DATASET:-halo-sketch/halo-sketch-edits}"
python3 - "$REPO" "${1:-}" <<'PY'
import sys
from huggingface_hub import hf_hub_download

names = ["v43/eval-300.jsonl", "v4/eval-v4.jsonl", "v4/eval-v1-api2.jsonl", "eval.jsonl", "human/eval-human.jsonl"]
if sys.argv[2] != "--eval":
    names += ["v43/wordboxes.json", "v42/train-v42-mix.jsonl", "v42/wordboxes.json", "v41/train-v41-mix.jsonl", "v41/replay-v41.jsonl", "v41/train-muse-v5-focus.jsonl", "v41/wordboxes.json",
              "v4/train-v4-mix.jsonl", "v4/wordboxes.json", "train-v2-mix.jsonl", "train-muse.jsonl"]
for name in names:
    hf_hub_download(sys.argv[1], name, repo_type="dataset", local_dir="competition/sketch/data")
    print("competition/sketch/data/" + name)
PY
