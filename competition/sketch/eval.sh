#!/usr/bin/env bash
# Score a model on the sketch-edit test: serve it with vLLM, play every test request, print the strict pass rate.
# Run from the root of this checkout inside public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 on one GPU
# (B200 measured; Muse Glimmer 30B in bf16 needs about 62 GB, so an 80 GB H100 also fits).
#
#   bash competition/sketch/eval.sh                                   # the base model, seed 0
#   bash competition/sketch/eval.sh --adapter <dir or HF repo> --seed 1
#
# Options: --model (default meta-models/Muse-Glimmer-30B), --revision, --adapter, --seed (default 0),
# --episodes (default competition/sketch/data/v43/eval-300.jsonl, the entry's test; files under competition/sketch/data are downloaded by
# competition/sketch/get_data.sh when missing; competition/sketch/data/eval.jsonl is v1 to v3's test under API 1),
# --count (default 300), --out (default outputs/sketch-eval), --prompt (API 2 system prompt version, 4 or 6; default:
# each episode's own, else 4: eval-v6.jsonl built with --prompt 6 carries 6), --judge (a layer-pictures file from
# python -m competition.sketch.judge pixels: after each request the model also picks among rendered readings of its
# answer, judge.py; JUDGE_MARGIN in the environment is the lead an option needs over its own answer). The last line printed is the result as JSON.
# MAX_TOKENS (default 2048, the test's budget per reply) and MAX_MODEL_LEN (default 8192) in the environment change the
# budget for diagnostics only, e.g. a base model that runs out of tokens while reasoning; scores use the defaults.
set -euo pipefail

MODEL="meta-models/Muse-Glimmer-30B"
REVISION="1297fd7dfeac4598948a5d15886968435c81c2b7"
ADAPTER=""
SEED=0
EPISODES="competition/sketch/data/v43/eval-300.jsonl"
COUNT=300
OUT="outputs/sketch-eval"
PROMPT=""
JUDGE=""
PORT="${PORT:-8000}"
while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --revision) REVISION="$2"; shift 2 ;;
    --adapter) ADAPTER="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --episodes) EPISODES="$2"; shift 2 ;;
    --count) COUNT="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --prompt) PROMPT="$2"; shift 2 ;;
    --judge) JUDGE="$2"; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
if [ ! -f "$EPISODES" ]; then
  case "$EPISODES" in competition/sketch/data/*) bash competition/sketch/get_data.sh --eval ;; esac
fi
[ -f "$EPISODES" ] || { echo "no $EPISODES: run bash competition/sketch/get_data.sh first" >&2; exit 2; }
mkdir -p "$OUT"

SERVED="$MODEL"
LORA=()
if [ -n "$ADAPTER" ]; then
  if [ ! -d "$ADAPTER" ]; then  # a Hugging Face repo id
    ADAPTER_DIR="$OUT/adapter"
    python3 -c "import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], local_dir=sys.argv[2])" "$ADAPTER" "$ADAPTER_DIR"
    ADAPTER="$ADAPTER_DIR"
  fi
  SERVED="sketch-adapter"
  LORA=(--enable-lora --max-lora-rank 64 --lora-modules "$SERVED=$ADAPTER")
fi
NAME="$( [ ${#LORA[@]} -gt 0 ] && echo adapter || echo base )-seed$SEED"

vllm serve "$MODEL" --revision "$REVISION" --max-model-len "${MAX_MODEL_LEN:-8192}" --max-num-seqs 32 \
  --limit-mm-per-prompt '{"image": 1, "video": 0}' \
  --chat-template jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja \
  --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
  --port "$PORT" "${LORA[@]}" > "$OUT/vllm-$NAME.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
healthy() { python3 -c "import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=5)" "http://127.0.0.1:$PORT/health" 2>/dev/null; }
for _ in $(seq 1 240); do
  healthy && break
  kill -0 $SERVER 2>/dev/null || { tail -50 "$OUT/vllm-$NAME.log" >&2; exit 1; }
  sleep 5
done
healthy || { echo "vLLM not healthy after 20 minutes" >&2; exit 1; }

python3 -m competition.sketch score-endpoint --episodes "$EPISODES" --base-url "http://127.0.0.1:$PORT/v1" \
  --model "$SERVED" --count "$COUNT" --seed "$SEED" --temperature 0.7 --top-p 0.8 --max-tokens "${MAX_TOKENS:-2048}" \
  --concurrency 32 ${PROMPT:+--prompt "$PROMPT"} ${JUDGE:+--judge "$JUDGE" --judge-margin "${JUDGE_MARGIN:-0}" --judge-mode "${JUDGE_MODE:-letter}"} --out "$OUT/$NAME.jsonl" | tee "$OUT/$NAME.summary.json"
