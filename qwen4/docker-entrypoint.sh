#!/usr/bin/env bash
# Entrypoint of qwen4/Dockerfile. The first argument says what to run:
#
#   serve     (the default) fetch what MODE needs if it is not there yet, then qwen4/serve.sh
#   prepare   only the fetch
#   anything else is run as a command (bash, python qwen4/bench/qa_eval.py, ...)
#
# MODE (conc when unset, mtp, dflash or agent) and serve.sh's other knobs come from the environment, and what follows
# "serve" goes to `vllm serve`. The server listens on every address of the container: publish the port only where
# it may be reached (-p 127.0.0.1:8000:8000), and set VLLM_API_KEY when that is more than this machine.
#
# The checkpoint is syvai/Qwen4-35B-A3B-HyperQwen: the converted weights with the MTP layer and the int4 sidecar,
# 43 GB, one directory for all three modes. MODE=dflash also takes the drafter RadixArk/Qwen4-35B-A3B-Dflash2
# (0.8 GB). Each is fetched once into /models, at the revision this series was measured with. A directory is
# complete when .hyperqwen-fetched in it names that revision: a start after that needs no network, and an image
# that pins another revision fetches again. Until then a start needs the Hub, also for a directory that has its
# files already: the Hub lists the files of the revision, and the mark is written when all of them are there.
# /models is where the directory of the host is mounted (compose: MODELS_DIR is that host directory). With MODEL
# (or DRAFT) set, that directory is served as it is and nothing is fetched or checked for it: mount a checkpoint
# you converted yourself, or one you copied to a machine without network, and point MODEL at it.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
MODELS=/models
HF_REPO=${HF_REPO:-syvai/Qwen4-35B-A3B-HyperQwen}
HF_REVISION=${HF_REVISION:-945a4c20f0fb1aeb0bf1be1557318544d7946e82}
DRAFT_REPO=${DRAFT_REPO:-RadixArk/Qwen4-35B-A3B-Dflash2}
DRAFT_REVISION=${DRAFT_REVISION:-162f0a55c9d0649a91eaf7d4514df15f6c5c95c8}

# bash is process 1 here unless the container has an init, and process 1 has no default action for a signal:
# without this a `docker stop` during the fetch waits out its grace period. serve.sh replaces this shell, and
# the server has its own handler.
pid=
trap '[ -z "$pid" ] || kill "$pid" 2> /dev/null; exit 143' TERM INT

# repository, revision: what the Hub has there. The first line is the size in kilobytes, the others are the
# files. When the Hub does not answer: a line that says why, and 1.
LIST='import sys
from huggingface_hub import model_info
try:
    files = model_info(sys.argv[1], revision=sys.argv[2], files_metadata=True).siblings
    print(sum(f.size or 0 for f in files) // 1024, *(f.rfilename for f in files), sep="\n")
except Exception as e:
    sys.exit(f"[qwen4] {type(e).__name__}: {e}")'

gb() {  # kilobytes, as du and df count them: GB of 10^9 bytes, to a tenth
  local t=$(( ($1 * 10 + 488281) / 976563 ))
  echo "$((t / 10)).$((t % 10))"
}

lacking() {  # directory, files: the first of them that is not there
  local f
  while IFS= read -r f; do
    [ -e "$1/$f" ] || { echo "$f"; return; }
  done <<< "$2"
}

fetch() {  # repository, revision, directory
  local list size files have free lack n=0
  [ "$(cat "$3/.hyperqwen-fetched" 2> /dev/null)" = "$2" ] && return 0
  # What the directory has to hold in the end. hf alone cannot say: without the Hub it takes a directory it has
  # no listing of as it is, whatever is in it, and ends with 0.
  if ! list=$(HF_HUB_OFFLINE=0 python -c "$LIST" "$1" "$2"); then
    echo "[qwen4] the Hub did not list the files of $1 at $2, so $3 can be neither fetched nor checked. A" \
         "directory that is complete is served as it is with MODEL (or DRAFT) set to it." >&2
    exit 1
  fi
  size=${list%%$'\n'*}; files=${list#*$'\n'}
  mkdir -p "$3"
  # hf writes a file under a name of its own process and renames it when it is whole. What an interrupted fetch
  # left is never continued: it only takes room, up to the 20 GB of the n-gram table.
  find "$3/.cache/huggingface/download" -name '*.incomplete' -delete 2> /dev/null || true
  if [ -n "$(lacking "$3" "$files")" ]; then
    # hf only warns when the disk is too small, fills it and fails, and a restart would do the same again
    have=$(du -sk "$3" | cut -f1); free=$(df -Pk "$3" | awk 'NR == 2 { print $4 }')
    if [ "$free" -ge 0 ] 2> /dev/null && [ $((have + free)) -lt $((size + 976563)) ]; then
      echo "[qwen4] $1 takes $(gb "$size") GB, and one to spare, in $3: it holds $(gb "$have") GB and the disk" \
           "has $(gb "$free") GB free. Free some, or mount another directory at /models." >&2
      exit 1
    fi
    echo "[qwen4] fetching $1 at $2 into $3 (once, $(gb "$size") GB; files that are whole are kept, a file that" \
         "was cut short starts again; a line a minute says how far it is)"
  else
    echo "[qwen4] $3 has its files but not the mark of $2: asking the Hub for what differs"
  fi
  HF_HUB_OFFLINE=0 hf download "$1" --revision "$2" --local-dir "$3" &
  pid=$!
  while kill -0 "$pid" 2> /dev/null; do  # in steps, so that the trap above runs within two seconds
    sleep 2; n=$((n + 1))
    [ $((n % 30)) -ne 0 ] || echo "[qwen4] ... $(gb "$(du -sk "$3" | cut -f1)") of $(gb "$size") GB"
  done
  if ! wait "$pid"; then
    echo "[qwen4] the fetch of $1 failed; the next start goes on with the files that are missing" >&2
    exit 1
  fi
  pid=
  lack=$(lacking "$3" "$files")
  if [ -n "$lack" ]; then
    echo "[qwen4] $3 is not complete after the fetch ($lack is missing): did the Hub stop answering?" >&2
    exit 1
  fi
  echo "$2" > "$3/.hyperqwen-fetched"
}

cmd=${1:-serve}; shift || true
case "$cmd" in
  serve|prepare)
    export MODE=${MODE:-conc}
    case "$MODE" in conc|mtp|dflash|agent) ;; *) echo "MODE must be conc, mtp, dflash or agent" >&2; exit 2 ;; esac
    if [ -z "${MODEL:-}" ]; then
      MODEL=$MODELS/${HF_REPO##*/}
      fetch "$HF_REPO" "$HF_REVISION" "$MODEL"
    fi
    [ -f "$MODEL/config.json" ] || { echo "[qwen4] MODEL=$MODEL holds no checkpoint (no config.json)" >&2; exit 1; }
    export MODEL
    if [ "$MODE" = dflash ]; then
      if [ -z "${DRAFT:-}" ]; then
        DRAFT=$MODELS/${DRAFT_REPO##*/}
        fetch "$DRAFT_REPO" "$DRAFT_REVISION" "$DRAFT"
      fi
      [ -f "$DRAFT/config.json" ] || { echo "[qwen4] DRAFT=$DRAFT holds no drafter (no config.json)" >&2; exit 1; }
      export DRAFT
    fi
    [ "$cmd" = prepare ] && exit 0
    exec bash "$HERE/serve.sh" --host 0.0.0.0 "$@" ;;
  *) exec "$cmd" "$@" ;;
esac
