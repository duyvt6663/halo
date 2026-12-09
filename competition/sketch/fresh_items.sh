#!/usr/bin/env bash
# Make fresh sketch-edit test items, as the judges' "fresh items" step does: generator v4's marks, with a new seed, on
# Crello test designs that no test file (v43/eval-300.jsonl, v4/eval-v4.jsonl, eval.jsonl) used. Run from the
# root of this checkout, in the public Halo image (vllm or hopper):
#
#   bash competition/sketch/fresh_items.sh                      # 200 items, seed 7, to competition/sketch/data/fresh/
#   bash competition/sketch/fresh_items.sh --seed 11 --count 100
#   bash competition/sketch/eval.sh --episodes competition/sketch/data/fresh/fresh-v4-seed7.jsonl [--adapter ...]
#
# Word edits (strike a word, insert at a caret) need each text's word positions, read with Tesseract OCR. The frozen
# test ships them in v4/wordboxes.json; new designs need Tesseract itself, so this installs it (apt) and pytesseract
# (pip) when they are missing. Without network access to apt, install tesseract-ocr in the image first.
set -euo pipefail
SEED=7
COUNT=200
OUT="competition/sketch/data/fresh"
while [ $# -gt 0 ]; do
  case "$1" in
    --seed) SEED="$2"; shift 2 ;;
    --count) COUNT="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
install_tesseract() {
  local sudo=""; [ "$(id -u)" -ne 0 ] && sudo="sudo"
  export DEBIAN_FRONTEND=noninteractive
  { $sudo apt-get update -qq || true; } && $sudo apt-get install -y -qq tesseract-ocr > /dev/null && return 0
  # Where plain-http mirrors are blocked (some sandboxes allow https only), retry through an https Ubuntu mirror.
  echo "apt over http failed; retrying through https://mirrors.edge.kernel.org" >&2
  $sudo sed -i -E 's#http://(archive|security)\.ubuntu\.com/ubuntu/?#https://mirrors.edge.kernel.org/ubuntu/#g' \
    /etc/apt/sources.list /etc/apt/sources.list.d/*.sources /etc/apt/sources.list.d/*.list 2> /dev/null || true
  { $sudo apt-get update -qq || true; } && $sudo apt-get install -y -qq tesseract-ocr > /dev/null
}
command -v tesseract > /dev/null || install_tesseract
python3 -c "import pytesseract, pyarrow" 2> /dev/null || python3 -m pip install -q pytesseract pyarrow  # the vllm image has neither
tesseract --version | head -1
[ -f competition/sketch/data/v43/eval-300.jsonl ] && [ -f competition/sketch/data/v4/eval-v4.jsonl ] && [ -f competition/sketch/data/eval.jsonl ] || bash competition/sketch/get_data.sh --eval
mkdir -p "$OUT"
# The frozen test's word boxes seed the cache; OCR fills in the new designs.
[ -f "$OUT/wordboxes.json" ] || { [ -f competition/sketch/data/v4/wordboxes.json ] && cp competition/sketch/data/v4/wordboxes.json "$OUT/"; } || true
python3 -m competition.sketch.build_data --out "$OUT" --eval-only --eval-version 4 --seed "$SEED" \
  --eval-count "$COUNT" --exclude competition/sketch/data/v43/eval-300.jsonl --exclude competition/sketch/data/v4/eval-v4.jsonl \
  --exclude competition/sketch/data/eval.jsonl \
  --eval-file "$OUT/fresh-v4-seed$SEED.jsonl"
echo "$OUT/fresh-v4-seed$SEED.jsonl"
