#!/usr/bin/env bash
# Download the sketch-edit data into competition/sketch/data (run from the root of this checkout):
#   bash competition/sketch/get_data.sh           # every test file and training set
#   bash competition/sketch/get_data.sh --eval    # the test files only (what eval.sh needs)
# Test files: v4/eval-v4.jsonl (the entry's test: 200 held-out Crello designs with generator v4's marks, text, colour
# and style edits included, under tool API 2), v4/eval-v1-api2.jsonl (the original 200 requests under API 2) and
# eval.jsonl (the original requests under API 1). Training sets: v41/train-v41-mix.jsonl (v4.1, the entry; its parts
# v41/replay-v41.jsonl and v41/train-muse-v5-focus.jsonl alongside), v4/train-v4-mix.jsonl (v4), train-v2-mix.jsonl
# (v2 and v3), train-muse.jsonl (v1). The sketch rows rebuild from Crello with python -m competition.sketch.build_data
# (--version 4 needs Tesseract, or the word-box cache v4/wordboxes.json); the general replay rows inside the mixes were
# sampled from the base model (competition/sketch/replay.py).
set -euo pipefail
REPO="${SKETCH_DATASET:-obello-duy/halo-sketch-edits}"
python3 - "$REPO" "${1:-}" <<'PY'
import sys
from huggingface_hub import hf_hub_download

names = ["v4/eval-v4.jsonl", "v4/eval-v1-api2.jsonl", "eval.jsonl"]
if sys.argv[2] != "--eval":
    names += ["v41/train-v41-mix.jsonl", "v41/replay-v41.jsonl", "v41/train-muse-v5-focus.jsonl", "v41/wordboxes.json",
              "v4/train-v4-mix.jsonl", "v4/wordboxes.json", "train-v2-mix.jsonl", "train-muse.jsonl"]
for name in names:
    hf_hub_download(sys.argv[1], name, repo_type="dataset", local_dir="competition/sketch/data")
    print("competition/sketch/data/" + name)
PY
