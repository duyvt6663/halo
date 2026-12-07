#!/usr/bin/env bash
# Run one hfjob.sh stage in a Research Crafter Lush sandbox on a project account share (Modal share 9 for Halo), with
# the private bucket obello-duy/halo-sketch copied in and the run's outputs synced back. Lush runs get no bucket mount
# and no project data (research-crafter#1762), so the sandbox fetches what the stage reads with the member's HF token
# (crafter secrets add HUGGINGFACE_ACCESS_TOKEN; an obello-duy token with read and write on the bucket):
#   crafter lush run --account 9 --size gpu.h200x4 --image halo-hopper --deadline 2h --secret HUGGINGFACE_ACCESS_TOKEN \
#     --allow pypi --allow huggingface.co --allow '*.huggingface.co' --allow '*.hf.co' --allow '*.xethub.hf.co' --yes \
#     -- bash -c '…'   (infra/lush.sh builds this command: it fetches the code archive and runs the copy of this script in it)
# Settings as for hfjob.sh (STAGE, RUN, RECIPE, NPROC, ACC, SCRIPT, BASE, ADAPTER, …), plus FETCH: bucket paths the stage
# reads, a trailing / for a folder (e.g. "models/svg-v1-merged/ data/svgrl/round1/groups.jsonl"); CODE: the bucket's
# checkout archive to run (default code.tar.gz).
set -euo pipefail
: "${STAGE:?}" "${RUN:?}"
export HF_TOKEN="${HF_TOKEN:-${HUGGINGFACE_ACCESS_TOKEN:-${HUGGINGFACE_TOKEN:?add the secret HUGGINGFACE_ACCESS_TOKEN to the run}}}"
B=hf://buckets/obello-duy/halo-sketch
# The bucket's copy lives at /mnt/halo, or under $HOME when the image runs without root (the Lush agent images that
# --out needs run as an unprivileged user); hfjob.sh reads it as BUCKET and unpacks the checkout to WORK.
M=/mnt/halo
mkdir -p "$M" 2> /dev/null || M="$HOME/halo"
export BUCKET="$M" WORK="${WORK:-$( [ "$M" = /mnt/halo ] && echo /work || echo "$HOME/halo-work" )}"
# Its own venv: upgrading huggingface_hub in the image would move the version Halo's transformers pins.
[ -x /tmp/hfcli/bin/hf ] || { python3 -m venv /tmp/hfcli && /tmp/hfcli/bin/pip install -q huggingface_hub; }
HF=/tmp/hfcli/bin/hf
mkdir -p "$M/runs/$RUN"
# CODE_TGZ: the archive lush.sh's bootstrap already fetched (it took this script from it).
if [ -f "${CODE_TGZ:-}" ]; then cp "$CODE_TGZ" "$M/code.tar.gz"; else $HF buckets cp "$B/${CODE:-code.tar.gz}" "$M/code.tar.gz"; fi
mkdir -p "$M/code" && tar -xzf "$M/code.tar.gz" -C "$M/code" competition/sketch/infra/hfjob.sh competition/sketch/infra/hopper-1.3.0.env
# Lush's agent runner (--out) drops the image's own environment; put the hopper image's back (CUDA, Triton, NCCL).
if [ -z "${CUDA_HOME:-}" ] && [ -f /usr/local/cuda/include/cuda.h ]; then
  # shellcheck disable=SC1091
  . "$M/code/competition/sketch/infra/hopper-1.3.0.env"
  echo "[lushjob] restored the image's environment (CUDA_HOME=$CUDA_HOME)"
fi
for path in ${FETCH:-}; do
  start=$(date +%s)
  if [ "${path%/}" != "$path" ]; then
    $HF buckets sync "$B/${path%/}" "$M/${path%/}" > /dev/null
  else
    mkdir -p "$M/$(dirname "$path")" && $HF buckets cp "$B/$path" "$M/$path" > /dev/null
  fi
  echo "[lushjob] fetched $path in $(( $(date +%s) - start )) s"
done
# The sandbox's disk goes when it stops, so an output that didn't reach the bucket is lost. On 6 December 2026 v4.1
# trained all 3,000 steps (lush a5e0430c, $45) while every upload after step 600 failed on the account's 100 GB private
# storage limit: this loop hid the errors, and the bucket kept every checkpoint ever uploaded. So the bucket now mirrors
# the sandbox's checkpoints (save_total_limit of them; older ones are removed from the bucket before each upload), the
# bucket must take a write before the stage starts, every failed upload is printed, and the last upload is retried for
# UPLOAD_GRACE minutes (default 40) so there is time to free space before the sandbox and its outputs go.
# Before that, the run degrades instead of losing everything: when an upload fails, rescue() copies the newest
# checkpoint's adapter and the run's small files (logs, eval outputs) into RESCUE, the run's Research Crafter --out
# folder (crafter lush run … --out out, RESCUE=$PWD/out; at most 1 GiB comes back, one 767 MB adapter fits), which
# `crafter lush pull <id>` brings back after the sandbox stops. Each later failure replaces it with the newer snapshot.
rescue() {
  [ -n "${RESCUE:-}" ] || { echo "[lushjob] no RESCUE folder set: nothing kept outside the bucket"; return 0; }
  local run="$M/runs/$RUN" tmp="$RESCUE/rescue.tmp" newest f
  newest=$(cd "$run" && find . -mindepth 1 -maxdepth 3 -type d -name 'checkpoint-*' \
           | awk -F'checkpoint-' '{print $NF " " $0}' | sort -n | tail -1 | cut -d' ' -f2- | sed 's|^\./||')
  rm -rf "$tmp" && mkdir -p "$tmp"
  (cd "$run" && find . -path '*/checkpoint-*' -prune -o -type f -size -50M -print) | while read -r f; do
    mkdir -p "$tmp/$(dirname "$f")" && cp "$run/$f" "$tmp/$f"
  done
  if [ -n "$newest" ]; then
    mkdir -p "$tmp/$newest"
    for f in adapter_config.json adapter_model.safetensors trainer_state.json README.md; do
      if [ -f "$run/$newest/$f" ]; then cp "$run/$newest/$f" "$tmp/$newest/$f"; fi
    done
  fi
  rm -rf "$RESCUE/rescue" && mv "$tmp" "$RESCUE/rescue"
  echo "[lushjob] rescued ${newest:-the small files} into $RESCUE/rescue ($(du -sh "$RESCUE/rescue" | cut -f1)); crafter lush pull brings it back"
}
uploaded=/tmp/lushjob-uploaded
touch "$uploaded"
sync_out() {
  local d keep=""
  while read -r d; do
    if [ -d "$M/runs/$RUN/$d" ]; then keep="$keep$d"$'\n'
    else $HF buckets rm -R -y "$B/runs/$RUN/$d" > /dev/null 2>&1 || keep="$keep$d"$'\n'; fi
  done < "$uploaded"
  printf '%s' "$keep" > "$uploaded"
  $HF buckets sync "$M/runs/$RUN" "$B/runs/$RUN" > /tmp/lushjob-sync.log 2>&1 || return 1
  (cd "$M/runs/$RUN" && find . -mindepth 1 -maxdepth 3 -type d -name 'checkpoint-*' | sed 's|^\./||') \
    | sort -u - "$uploaded" -o "$uploaded"
}
date -u > "$M/runs/$RUN/.lushjob-started"
sync_out || { echo "[lushjob] the bucket refused a write before the stage started:"; tail -5 /tmp/lushjob-sync.log; exit 3; }
( while sleep 600; do
    sync_out || { echo "[lushjob] UPLOAD FAILED to $B/runs/$RUN; the stage goes on, its newest outputs are only in the sandbox:"
                  tail -5 /tmp/lushjob-sync.log; rescue || true; }
  done ) &
syncer=$!
status=0
bash "$M/code/competition/sketch/infra/hfjob.sh" || status=$?
kill "$syncer" 2> /dev/null || true
tries=$(( ${UPLOAD_GRACE:-40} / 2 + 1 ))
rescued=""
until sync_out; do
  [ -n "$rescued" ] || { rescue || true; rescued=1; }
  tries=$((tries - 1))
  echo "[lushjob] UPLOAD FAILED at the end; retrying every 2 minutes ($tries left). Free space in the bucket now:"
  tail -5 /tmp/lushjob-sync.log
  if [ "$tries" -le 0 ]; then echo "[lushjob] gave up on the bucket; only the rescue copy (crafter lush pull) is left"; [ "$status" -ne 0 ] || status=4; break; fi
  sleep 120
done
echo "[lushjob] stage $STAGE exited $status; outputs at $B/runs/$RUN"
exit "$status"
