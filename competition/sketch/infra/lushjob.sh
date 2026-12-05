#!/usr/bin/env bash
# Run one hfjob.sh stage in a Research Crafter Lush sandbox on a project account share (Modal share 9 for Halo), with
# the private bucket obello-duy/halo-sketch copied in and the run's outputs synced back. Lush runs get no bucket mount
# and no project data (research-crafter#1762), so the sandbox fetches what the stage reads with the member's HF token
# (crafter secrets add HUGGINGFACE_ACCESS_TOKEN; an obello-duy token with read and write on the bucket):
#   crafter lush run --account 9 --size gpu.h200x4 --image halo-hopper --deadline 2h --secret HUGGINGFACE_ACCESS_TOKEN \
#     --allow pypi --allow huggingface.co --allow '*.huggingface.co' --allow '*.hf.co' --allow '*.xethub.hf.co' --yes \
#     -- bash -c 'curl …/lushjob.sh | …'   (see below: the command fetches this script from the bucket first)
# Settings as for hfjob.sh (STAGE, RUN, RECIPE, NPROC, ACC, SCRIPT, BASE, ADAPTER, …), plus FETCH: bucket paths the stage
# reads, a trailing / for a folder (e.g. "models/svg-v1-merged/ data/svgrl/round1/groups.jsonl"); CODE: the bucket's
# checkout archive to run (default code.tar.gz).
set -euo pipefail
: "${STAGE:?}" "${RUN:?}"
export HF_TOKEN="${HF_TOKEN:-${HUGGINGFACE_ACCESS_TOKEN:-${HUGGINGFACE_TOKEN:?add the secret HUGGINGFACE_ACCESS_TOKEN to the run}}}"
B=hf://buckets/obello-duy/halo-sketch
# Its own venv: upgrading huggingface_hub in the image would move the version Halo's transformers pins.
[ -x /tmp/hfcli/bin/hf ] || { python3 -m venv /tmp/hfcli && /tmp/hfcli/bin/pip install -q huggingface_hub; }
HF=/tmp/hfcli/bin/hf
mkdir -p /mnt/halo/runs/"$RUN"
$HF buckets cp "$B/${CODE:-code.tar.gz}" /mnt/halo/code.tar.gz
mkdir -p /mnt/halo/code && tar -xzf /mnt/halo/code.tar.gz -C /mnt/halo/code competition/sketch/infra/hfjob.sh
for path in ${FETCH:-}; do
  start=$(date +%s)
  if [ "${path%/}" != "$path" ]; then
    $HF buckets sync "$B/${path%/}" "/mnt/halo/${path%/}" > /dev/null
  else
    mkdir -p "/mnt/halo/$(dirname "$path")" && $HF buckets cp "$B/$path" "/mnt/halo/$path" > /dev/null
  fi
  echo "[lushjob] fetched $path in $(( $(date +%s) - start )) s"
done
# Outputs go back to the bucket every 10 minutes while the stage runs (checkpoints outlive the sandbox) and at the end.
( while sleep 600; do $HF buckets sync "/mnt/halo/runs/$RUN" "$B/runs/$RUN" > /dev/null 2>&1 || true; done ) &
syncer=$!
status=0
bash /mnt/halo/code/competition/sketch/infra/hfjob.sh || status=$?
kill "$syncer" 2> /dev/null || true
$HF buckets sync "/mnt/halo/runs/$RUN" "$B/runs/$RUN" > /dev/null
echo "[lushjob] stage $STAGE exited $status; outputs at $B/runs/$RUN"
exit "$status"
