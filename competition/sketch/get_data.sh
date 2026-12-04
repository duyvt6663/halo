#!/usr/bin/env bash
# Download the sketch-edit data into competition/sketch/data (run from the root of this checkout):
#   bash competition/sketch/get_data.sh            # eval.jsonl and train-muse.jsonl (the v1 rows)
# The files rebuild byte for byte from Crello with python -m competition.sketch.build_data.
set -euo pipefail
REPO="${SKETCH_DATASET:-obello-duy/halo-sketch-edits}"
python3 - "$REPO" <<'PY'
import sys
from huggingface_hub import hf_hub_download

for name in ("eval.jsonl", "train-muse.jsonl"):
    hf_hub_download(sys.argv[1], name, repo_type="dataset", local_dir="competition/sketch/data")
    print("competition/sketch/data/" + name)
PY
