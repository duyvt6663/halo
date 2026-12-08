#!/usr/bin/env bash
# Launch one hfjob.sh stage in a Research Crafter Lush sandbox on the Halo project's Modal share, from this machine:
#
#   bash competition/sketch/infra/lush.sh STAGE=eval RUN=v41-s80 SEED=0 PACK=1 \
#     ADAPTER=/mnt/halo/runs/v41/…/checkpoint-3000 FETCH="runs/v41/…/checkpoint-3000/ data/v4/eval-v4.jsonl"
#
# Every NAME=value goes to the stage (hfjob.sh and lushjob.sh settings: STAGE, RUN, SEED, ADAPTER, ADAPTERS, FETCH,
# EPISODES, RECIPE, NPROC, …), except the launcher's own:
#   PACK=1       pack this checkout's HEAD as code-<sha>.tar.gz in the bucket (uploaded once per commit) and run it;
#                or CODE=<archive in the bucket> to run one packed before. One of the two is required.
#   ACCOUNT      the project's account share (default 9, Modal); SIZE, IMAGE, DEADLINE (defaults per stage below)
#   ALLOW        more hosts the sandbox may reach, space-separated (the stage's own are added: see hosts_for)
#   RESCUE=1     (train) also bring back the newest adapter if the bucket refuses uploads (--out out; lushjob.sh)
#   WAIT=0       fail at once when the share is full: it runs as many sandboxes as it allows, or their cost holds
#                leave no room under its cap for this one (default: retry every 2 min, for at most WAIT_MAX minutes, 90)
#   DRY=1        print the crafter command and start nothing
# Run it from the research checkout that holds .crafter.json (the project and your presence label), or set CRAFTER_DIR.
#
# Why it exists: from 5 to 7 December 2026 each Lush run was a hand-built command, and the same mistakes came back.
# A general run lost its minutes to a host left off the allow-list; a queue loop read the share-is-full refusal as a
# start because both say "is running"; runs started from whichever lushjob.sh the bucket held last. Here the stage
# decides the hosts, the refusal is matched exactly, and the sandbox runs the lushjob.sh and hfjob.sh of the commit it
# runs (taken from the code archive, not from a shared path in the bucket).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
HALO=$(cd "$HERE/../../.." && pwd)
BUCKET=hf://buckets/obello-duy/halo-sketch
HFCLI=${HFCLI:-$(command -v hf || echo 'uvx --from huggingface_hub>=1.3 hf')}

ACCOUNT=9 SIZE="" IMAGE="" DEADLINE="" ALLOW="" PACK="" CODE="" RESCUE="" WAIT=1 WAIT_MAX=90 DRY="" STAGE=""
stage_env=()
for arg in "$@"; do
  case "$arg" in
    ACCOUNT=*|SIZE=*|IMAGE=*|DEADLINE=*|ALLOW=*|PACK=*|RESCUE=*|WAIT=*|WAIT_MAX=*|DRY=*) declare "$arg" ;;
    CODE=*) declare "$arg" ;;
    [A-Z]*=*) stage_env+=("$arg"); [ "${arg%%=*}" = STAGE ] && STAGE="${arg#*=}" ;;
    *) echo "lush.sh: settings are NAME=value, got '$arg' (see the header of $0)" >&2; exit 2 ;;
  esac
done
[ -n "$STAGE" ] || { echo "lush.sh: set STAGE=…" >&2; exit 2; }
CRAFTER_DIR=${CRAFTER_DIR:-$PWD}
[ -f "$CRAFTER_DIR/.crafter.json" ] || { echo "lush.sh: run from the research checkout with .crafter.json, or set CRAFTER_DIR" >&2; exit 2; }

# The hosts each stage reaches beyond pypi and Hugging Face. general: IFEval's checker files and nltk's data come from
# raw.githubusercontent.com, and its pip installs fall back to the distribution mirrors.
hosts_for() {
  echo pypi huggingface.co '*.huggingface.co' '*.hf.co' '*.xethub.hf.co' mirrors.edge.kernel.org
  case "$1" in
    general) echo raw.githubusercontent.com archive.ubuntu.com security.ubuntu.com deb.debian.org ports.ubuntu.com ;;
    svgbuild|svgeval) echo raw.githubusercontent.com ;;
  esac
}
case "$STAGE" in
  train) : "${IMAGE:=halo-hopper}" "${SIZE:=gpu.h200x4}" "${DEADLINE:=3h}" ;;
  *) : "${IMAGE:=halo-vllm}" "${SIZE:=gpu.h200}" "${DEADLINE:=2h}" ;;
esac

if [ -n "$PACK" ]; then
  [ -z "$(git -C "$HALO" status --porcelain --untracked-files=no)" ] \
    || echo "lush.sh: warning: $HALO has uncommitted changes; the run gets HEAD without them" >&2
  sha=$(git -C "$HALO" rev-parse --short=8 HEAD)
  CODE="code-$sha.tar.gz"
  if $HFCLI buckets ls "$BUCKET/$CODE" 2>/dev/null | grep -q "$CODE"; then
    echo "lush.sh: $CODE is already in the bucket"
  elif [ -z "$DRY" ]; then
    tmp=$(mktemp -d) && git -C "$HALO" archive --format=tar.gz -o "$tmp/$CODE" HEAD
    $HFCLI buckets cp "$tmp/$CODE" "$BUCKET/$CODE" > /dev/null && rm -rf "$tmp"
    echo "lush.sh: packed HEAD $sha as $BUCKET/$CODE"
  fi
fi
[ -n "$CODE" ] || { echo "lush.sh: set PACK=1 (this checkout's HEAD) or CODE=<archive in the bucket>" >&2; exit 2; }

inner_env="CODE=$(printf %q "$CODE") CODE_TGZ=/tmp/code.tar.gz"
for kv in "${stage_env[@]}"; do inner_env+=" ${kv%%=*}=$(printf %q "${kv#*=}")"; done
out_flags=()
if [ -n "$RESCUE" ]; then out_flags=(--out out); inner_env+=' RESCUE="$PWD/out"'; fi
# The sandbox has no bucket mount (research-crafter#1762): fetch the code archive with the member's HF token, then run
# the lushjob.sh inside it.
inner='python3 -m venv /tmp/hfcli >/dev/null && /tmp/hfcli/bin/pip install -q huggingface_hub'
inner+=" && HF_TOKEN=\"\$HUGGINGFACE_ACCESS_TOKEN\" /tmp/hfcli/bin/hf buckets cp $BUCKET/$CODE /tmp/code.tar.gz >/dev/null"
inner+=' && tar -xzf /tmp/code.tar.gz -C /tmp competition/sketch/infra/lushjob.sh'
inner+=" && $inner_env bash /tmp/competition/sketch/infra/lushjob.sh"

cmd=(crafter lush run --account "$ACCOUNT" --size "$SIZE" --image "$IMAGE" --deadline "$DEADLINE"
     --secret HUGGINGFACE_ACCESS_TOKEN ${out_flags[@]+"${out_flags[@]}"})  # macOS bash 3.2: an empty array is unset
# shellcheck disable=SC2046 # one host per word; the globs are quoted in hosts_for and never expanded here
for host in $(set -f; hosts_for "$STAGE") $ALLOW; do cmd+=(--allow "$host"); done
cmd+=(--yes -- bash -c "$inner")
if [ -n "$DRY" ]; then printf '%q ' "${cmd[@]}"; echo; exit 0; fi

cd "$CRAFTER_DIR"
waited=0
while true; do
  status=0
  out=$("${cmd[@]}" 2>&1) || status=$?
  # A scratch run prints "✓ Sandbox <id> is running"; a job run (a halo image on a Hugging Face share) "✓ Job sandbox …".
  if [ "$status" -eq 0 ] && grep -qE '✓ (Job s|S)andbox [0-9a-f-]+ is running' <<< "$out"; then
    grep -E '✓ (Job s|S)andbox' <<< "$out"
    echo "lush.sh: $STAGE $(printf '%s ' "${stage_env[@]}")-> outputs at $BUCKET/runs/<RUN>; crafter lush logs <id>"
    exit 0
  fi
  # The share's cap on sandboxes at once (research-crafter lush/service.py SHARE_BUSY): wait for a slot. It exits 1
  # like any failure, so the sentence is matched; research-crafter#1841 asks for its own exit status and --wait.
  # The share's cost cap less the holds of the sandboxes running on it (each holds its size's price times its
  # deadline): room comes back when one ends. On 7 December 2026 three 2 h evals left no room for a fourth.
  if grep -q -e 'as many sandboxes as it allows' -e 'no room left under its cap' <<< "$out" \
     && [ "$WAIT" != 0 ] && [ "$waited" -lt "$WAIT_MAX" ]; then
    echo "lush.sh: account $ACCOUNT is full ($(grep -o -e 'as many sandboxes as it allows' -e 'no room left under its cap' <<< "$out" | head -1)); trying again in 2 minutes ($(date +%H:%M))"
    sleep 120
    waited=$((waited + 2))
    continue
  fi
  echo "$out" >&2
  echo "lush.sh: crafter lush run failed (exit $status)" >&2
  exit "$(( status == 0 ? 1 : status ))"
done
