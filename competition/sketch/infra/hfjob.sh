#!/usr/bin/env bash
# Entry point for Hugging Face Jobs (the shared Halo HF account). Settings come as environment variables, since the
# hf CLI reads any dash flag after the image as its own option:
#   STAGE   check | train | eval | fresh | general | replay | svgbuild | svgeval
#   RUN     run name; outputs go to /mnt/halo/runs/$RUN (the private bucket obello-duy/halo-sketch, mounted rw)
#   RECIPE  (train) Halo SFT config, relative to the checkout; NPROC GPUs (default 1); MAX_STEPS optional override
#   ADAPTER (eval, general) adapter directory, default: the latest checkpoint of $RUN (eval: "base" scores the base
#   model); SEED (eval, default 0);
#   COUNT (eval, default 200 test requests); EPISODES (eval) another test file, e.g. competition/sketch/data/eval-v3.jsonl;
#   PROMPT (eval, fresh) API 2 system prompt version, 4 or 6 (default: each episode's own, else 4)
#   JUDGE (eval) a layer-pictures file (judge.py pixels): also pick among rendered readings of each answer;
#   JUDGE_MARGIN the lead an option needs over the model's own answer (default 0)
#   ADAPTERS (general) several adapters served at once as "name=dir name=dir …" in place of sketch-adapter=$ADAPTER, and
#   GENERAL_MODELS the served names to score (default: the base model and sketch-adapter), e.g. for adapter-strength sweeps;
#   with ADAPTERS set, ADAPTER is not needed
# On Lush, launch stages with infra/lush.sh (image, size, allowed hosts and the bucket bootstrap per stage).
# The checkout is /mnt/halo/code.tar.gz (git archive of halo-private work), unpacked to /work: one file reads fast
# through the bucket mount, where copying the 3,300-file tree took 11 minutes.
set -euo pipefail
: "${STAGE:?}" "${RUN:?}"
BUCKET="${BUCKET:-/mnt/halo}"  # lushjob.sh moves it under $HOME when the image runs without root
WORK="${WORK:-/work}"
OUT="$BUCKET/runs/$RUN"
mkdir -p "$OUT"
rm -rf "$WORK" && mkdir -p "$WORK"
if [ -f "$BUCKET/code.tar.gz" ]; then tar -xzf "$BUCKET/code.tar.gz" -C "$WORK"; else cp -r "$BUCKET/code/." "$WORK"; fi
cd "$WORK"
ln -sfn "$BUCKET/data" competition/sketch/data
ln -sfn "$OUT" outputs
export PYTHONPATH="$WORK" HF_HOME=/tmp/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_MAX_CONNECTIONS=1
log() { echo "[hfjob $STAGE $RUN] $*"; }

latest_adapter() {
  local found
  found=$(ls -d "$OUT"/*/checkpoint-* 2>/dev/null | awk -F'checkpoint-' '{print $NF" "$0}' | sort -n | tail -1 | cut -d' ' -f2) || true
  # Say why the stage stops: under set -e an empty answer used to end the job with no message.
  [ -n "$found" ] || { log "no checkpoint under $OUT: set ADAPTER (a checkpoint directory, or base for eval)" >&2; return 1; }
  echo "$found"
}
# A host the stage reads beyond pypi and Hugging Face. Lush sandboxes reach only the hosts the launch allows, and on
# 7 December 2026 a general run loaded for minutes, then died on a connection reset from raw.githubusercontent.com
# (IFEval's checker). Fail in seconds and name the host; infra/lush.sh adds it for this stage.
need_host() {
  python3 -c "import socket, sys; socket.create_connection((sys.argv[1], 443), timeout=10).close()" "$1" 2>/dev/null \
    || { log "cannot reach $1: on Lush, launch with --allow $1 (infra/lush.sh does it for STAGE=$STAGE)"; exit 5; }
}

case "$STAGE" in
  check)
    python3 -c "import torch; print('torch', torch.__version__, 'gpus', torch.cuda.device_count())"
    python3 -c "import vllm; print('vllm', vllm.__version__)" 2>/dev/null || python3 -c "import halo, transformers; print('halo ok, transformers', transformers.__version__)"
    ls "$BUCKET" "$BUCKET/data" | head -20
    date > "$OUT/check.txt" && log "bucket write ok"
    ;;
  train)
    : "${RECIPE:?}"
    NPROC="${NPROC:-1}"
    # Keep 8 rows per optimizer step: 2 per GPU, accumulation 8 / (2 x NPROC).
    ACC=$(( 8 / (2 * NPROC) )); [ "$ACC" -ge 1 ] || ACC=1
    sed -e "s/^gradient_accumulation_steps: .*/gradient_accumulation_steps: $ACC/" "$RECIPE" > /tmp/recipe.yaml
    if [ -n "${MAX_STEPS:-}" ]; then
      SAVE=$(( MAX_STEPS < 100 ? MAX_STEPS : 100 ))  # keep mid-run checkpoints (review F7)
      sed -i -e "s/^max_steps: .*/max_steps: $MAX_STEPS/" -e "s/^save_steps: .*/save_steps: $SAVE/" /tmp/recipe.yaml
    fi
    cp /tmp/recipe.yaml "$OUT/recipe.yaml"
    log "torchrun on $NPROC GPU(s), accumulation $ACC"
    start=$(date +%s)
    torchrun --nproc_per_node "$NPROC" scripts/training/sft.py /tmp/recipe.yaml 2>&1 | tee "$OUT/train.log"
    log "train done in $(( ($(date +%s) - start) / 60 )) min"
    ;;
  eval)
    ADAPTER="${ADAPTER:-$(latest_adapter)}"
    log "adapter $ADAPTER seed ${SEED:-0}"
    # ADAPTER=base scores the prompted base model
    [ "$ADAPTER" = base ] && LORA_ARGS=() || LORA_ARGS=(--adapter "$ADAPTER")
    bash competition/sketch/eval.sh "${LORA_ARGS[@]}" --seed "${SEED:-0}" --count "${COUNT:-200}" --out "$OUT/eval" \
      ${EPISODES:+--episodes "$EPISODES"} ${PROMPT:+--prompt "$PROMPT"} ${JUDGE:+--judge "$JUDGE"} \
      | tee "$OUT/eval-seed${SEED:-0}.log"
    ;;
  fresh)
    # Fresh test items on designs neither test file used (as the judges' fresh-items step), then the base model and
    # the adapter on them.
    ADAPTER="${ADAPTER:-$(latest_adapter)}"
    bash competition/sketch/fresh_items.sh --seed "${SEED:-7}" --out "$OUT/fresh" | tee "$OUT/fresh.log"
    for who in base "$ADAPTER"; do
      [ "$who" = base ] && LORA_ARGS=() || LORA_ARGS=(--adapter "$who")
      bash competition/sketch/eval.sh "${LORA_ARGS[@]}" --seed 0 --out "$OUT/eval" \
        --episodes "$OUT/fresh/fresh-v4-seed${SEED:-7}.jsonl" ${PROMPT:+--prompt "$PROMPT"} | tee -a "$OUT/fresh.log"
    done
    ;;
  general)
    # ADAPTERS names every adapter it serves, so ADAPTER (by default $RUN's latest checkpoint) is read only without it.
    [ -n "${ADAPTERS:-}" ] || ADAPTER="${ADAPTER:-$(latest_adapter)}"
    need_host raw.githubusercontent.com
    # IFEval's checker is Google's (google-research/instruction_following_eval); nltk 3.9 dropped the pickled punkt it reads.
    python3 -m pip install -q pyarrow langdetect absl-py immutabledict "nltk<3.9"
    mkdir -p /tmp/ifeval/instruction_following_eval && touch /tmp/ifeval/instruction_following_eval/__init__.py
    for f in instructions.py instructions_registry.py instructions_util.py; do
      python3 -c "import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])" \
        "https://raw.githubusercontent.com/google-research/google-research/master/instruction_following_eval/$f" \
        "/tmp/ifeval/instruction_following_eval/$f"
    done
    python3 -c "import nltk; nltk.download('punkt', quiet=True)"
    vllm serve meta-models/Muse-Glimmer-30B --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 --max-model-len 8192 \
      --max-num-seqs 64 --limit-mm-per-prompt '{"image": 1, "video": 0}' \
      --chat-template jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja --reasoning-parser muse_glimmer \
      --enable-auto-tool-choice --tool-call-parser muse_glimmer \
      --enable-lora --max-lora-rank 64 --lora-modules ${ADAPTERS:-"sketch-adapter=$ADAPTER"} --port 8000 > "$OUT/vllm-general.log" 2>&1 &
    for _ in $(seq 1 240); do python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" 2>/dev/null && break; sleep 5; done
    for m in ${GENERAL_MODELS:-meta-models/Muse-Glimmer-30B sketch-adapter}; do
      python3 -m competition.sketch.general --base-url http://127.0.0.1:8000/v1 --model "$m" --ifeval-lib /tmp/ifeval \
        ${GENERAL_BENCH:+--bench $GENERAL_BENCH} \
        --out "$OUT/general-$(basename "$m").jsonl" | tee -a "$OUT/general.log"
    done
    ;;
  replay)
    # General replay rows: the served base model's own correct answers (replay.py). REPLAY_ARGS picks the sources,
    # e.g. v4.1's: "--sources apigen,scienceqa,aokvqa,chartqa --seed 8 --skip competition/sketch/data/replay.jsonl".
    python3 -c "import pyarrow" 2> /dev/null || python3 -m pip install -q pyarrow
    vllm serve meta-models/Muse-Glimmer-30B --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 --max-model-len 8192 \
      --max-num-seqs 64 --limit-mm-per-prompt '{"image": 1, "video": 0}' \
      --chat-template jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja --reasoning-parser muse_glimmer \
      --enable-auto-tool-choice --tool-call-parser muse_glimmer --port 8000 > "$OUT/vllm-replay.log" 2>&1 &
    for _ in $(seq 1 240); do python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" 2>/dev/null && break; sleep 5; done
    # shellcheck disable=SC2086 # REPLAY_ARGS is a list of flags
    python3 -m competition.sketch.replay --base-url http://127.0.0.1:8000/v1 --model meta-models/Muse-Glimmer-30B \
      ${REPLAY_ARGS:-} --out "$OUT/replay.jsonl" | tee "$OUT/replay.log"
    ;;
  svgbuild)
    python3 -m pip install -q svgelements resvg-py scipy
    # SVG_DATA names the bucket folder (data/svg for v1); SVG_BUILD_ARGS passes builder options.
    # shellcheck disable=SC2086
    python3 -m competition.sketch.build_svg_data --out /tmp/svgdata --replay "$BUCKET/data/replay.jsonl" \
      ${SVG_BUILD_ARGS:-} | tee "$OUT/svgbuild.log"
    mkdir -p "$BUCKET/data/${SVG_DATA:-svg}" && cp /tmp/svgdata/*.jsonl "$BUCKET/data/${SVG_DATA:-svg}/"
    log "svg data copied to the bucket"
    ;;
  svgeval)
    python3 -m pip install -q svgelements resvg-py scipy
    LORA=()
    MODELS="meta-models/Muse-Glimmer-30B"
    if [ -n "${ADAPTER:-}" ] || ls -d "$OUT"/*/checkpoint-* > /dev/null 2>&1; then
      ADAPTER="${ADAPTER:-$(latest_adapter)}"
      LORA=(--enable-lora --max-lora-rank 64 --lora-modules "svg-adapter=$ADAPTER")
      MODELS="${SVG_MODELS:-meta-models/Muse-Glimmer-30B svg-adapter}"
    fi
    vllm serve meta-models/Muse-Glimmer-30B --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 --max-model-len 8192 \
      --max-num-seqs 64 --limit-mm-per-prompt '{"image": 1, "video": 0}' \
      --chat-template jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja \
      --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
      "${LORA[@]}" --port 8000 > "$OUT/vllm-svgeval.log" 2>&1 &
    for _ in $(seq 1 240); do python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" 2>/dev/null && break; sleep 5; done
    for m in $MODELS; do
      python3 -m competition.sketch.svg_eval --episodes competition/sketch/data/svg/eval-svg.jsonl \
        --base-url http://127.0.0.1:8000/v1 --model "$m" --seed "${SEED:-0}" --count "${COUNT:-300}" \
        --out "$OUT/svg-eval-$(basename "$m")-seed${SEED:-0}.jsonl" | tee -a "$OUT/svg-eval.log"
    done
    ;;
  *) echo "unknown STAGE $STAGE" >&2; exit 2 ;;
esac
