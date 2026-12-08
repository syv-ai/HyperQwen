#!/usr/bin/env bash
# Entrypoint of qwen4/Dockerfile. The first argument says what to run:
#
#   serve     (the default) fetch what MODE needs if it is not there yet, then qwen4/serve.sh
#   prepare   only the fetch
#   anything else is run as a command (bash, python qwen4/bench/qa_eval.py, ...)
#
# MODE (conc when unset, mtp or dflash) and serve.sh's other knobs come from the environment, and what follows
# "serve" goes to `vllm serve`. The server listens on every address of the container: publish the port only where
# it may be reached (-p 127.0.0.1:8000:8000), and set VLLM_API_KEY when that is more than this machine.
#
# The checkpoint is syvai/Qwen4-35B-A3B-HyperQwen: the converted weights with the MTP layer and the int4 sidecar,
# 43 GB, one directory for all three modes. MODE=dflash also takes the drafter RadixArk/Qwen4-35B-A3B-Dflash2
# (0.8 GB). Each is fetched once into MODELS_DIR (/models), at the revision this series was measured with, and
# is complete when it holds .hyperqwen-fetched: a start after that needs no network. With MODEL (or DRAFT) set,
# that directory is served as it is and nothing is fetched for it: mount a checkpoint you converted yourself and
# point MODEL at it.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
MODELS=${MODELS_DIR:-/models}
HF_REPO=${HF_REPO:-syvai/Qwen4-35B-A3B-HyperQwen}
HF_REVISION=${HF_REVISION:-945a4c20f0fb1aeb0bf1be1557318544d7946e82}
DRAFT_REPO=${DRAFT_REPO:-RadixArk/Qwen4-35B-A3B-Dflash2}
DRAFT_REVISION=${DRAFT_REVISION:-162f0a55c9d0649a91eaf7d4514df15f6c5c95c8}

fetch() {  # repository, revision, directory
  [ -f "$3/.hyperqwen-fetched" ] && return 0
  echo "[qwen4] fetching $1 at $2 into $3 (once; an interrupted download continues where it stopped)"
  HF_HUB_OFFLINE=0 hf download "$1" --revision "$2" --local-dir "$3"
  touch "$3/.hyperqwen-fetched"
}

cmd=${1:-serve}; shift || true
case "$cmd" in
  serve|prepare)
    export MODE=${MODE:-conc}
    case "$MODE" in conc|mtp|dflash) ;; *) echo "MODE must be conc, mtp or dflash" >&2; exit 2 ;; esac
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
