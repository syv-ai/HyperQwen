#!/usr/bin/env bash
# which_switch.sh: for a machine on which a mode's answers are not text (the warm-up's WARNING line, issue #526).
# It starts the mode as it is and then once with each of the stack's switches off, or one setting changed, and
# prints what the warm-up said about each server's answers. A row that says "text" names what brings the text
# back on that machine. Put the table in the issue.
#
#   MODE=conc bash qwen4/bench/which_switch.sh                       # every row, 2 to 4 minutes each
#   MODE=conc bash qwen4/bench/which_switch.sh HQ_NORMS=0 MML=4096   # the first row and these
#   in the image:
#     docker run --rm --gpus all --ipc host -v "$PWD/models:/models" -e MODE=conc \
#       ghcr.io/syv-ai/hyperqwen-qwen4 bash qwen4/bench/which_switch.sh
#
# MODE (conc), MODEL, DRAFT and PORT are serve.sh's; in the image MODEL is the published checkpoint under /models
# when it is there. START_TIMEOUT (900): the seconds one start may take. The servers' logs go to LOGS
# (which_switch.logs). Nothing is changed on disk but those logs. bench/test_which_switch.sh is its CPU test.
set -u
set -m   # a server and what it starts are one process group, stopped together
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export MODE=${MODE:-conc}
LOGS=${LOGS:-which_switch.logs}
START_TIMEOUT=${START_TIMEOUT:-900}
POLL=${POLL:-5}   # seconds between two looks at a server's log
if [ -z "${MODEL:-}" ] && [ -f /models/Qwen4-35B-A3B-HyperQwen/config.json ]; then
  export MODEL=/models/Qwen4-35B-A3B-HyperQwen
fi
if [ "$MODE" = dflash ] && [ -z "${DRAFT:-}" ] && [ -f /models/Qwen4-35B-A3B-Dflash2/config.json ]; then
  export DRAFT=/models/Qwen4-35B-A3B-Dflash2
fi
mkdir -p "$LOGS" || exit 2

# One family of kernels, or one choice the stack makes, per row.
rows=(
  HQ_SMALL_LINEAR=0          # the int8 linear layers' kernels for steps of few rows
  HQ_W8_MID=0                # and for steps of up to 160 rows
  HQ_NORMS=0                 # the fused RMS norms
  HQ_MOE_FP4=0               # the experts' kernel for steps of few rows
  HQ_MOE_ALIGN=0             # the experts' routing tables
  HQ_LM_SCREEN=0             # the LM head's screen
  HQ_SAMPLER=0               # the sampler
  HQ_QSA_FUSED_PREPARE=0     # the sparse attention's fused prepare step
  HQ_QSA_TOPK_ORDER=0        # the order of the blocks the sparse attention selects
  HQ_MD_REUSE=0              # attention metadata kept from step to step
  HQ_UBT_BATCH=0             # block tables written in one batch
  HQ_KV_ALLOC_FAST=0         # the KV block allocator
  HQ_W4=                     # the GDN projections as int8, not 4 bits
  VLLM_TRITON_FORCE_FIRST_CONFIG=1   # Triton kernels that choose a variant by timing take their first
)
# The hyper-connections as bf16, and without their fused kernel: 0.5 GB more of the card, which MODE=conc takes
# from its KV cache (the row with KVM alone tells the two apart).
hc="HQ_HC_INT8=0" hcf="HQ_HC_FUSED=0"
case "$MODE" in
  conc) hc="$hc KVM=1000000000" hcf="$hcf KVM=1000000000"
        rows+=(KVM=1000000000 "$hc" "$hcf"
               HQ_GDN_STATE_INT8=0 MML=4096 SEQS=2) ;;   # the GDN state as bf16; a longer context; two streams
  mtp|dflash) rows+=("$hc" "$hcf" ADAPT=0 LOOKUP=0) ;;   # the same draft count in every step; no drafts from the text
esac
[ $# -gt 0 ] && rows=("$@")

free_card() {  # wait until the card's memory is given back: 60 s at most, 10 s where nvidia-smi does not say
  local i u
  for i in $(seq 1 30); do
    u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | sort -n | tail -1)
    case "$u" in ''|*[!0-9]*) sleep 10; return ;; esac
    [ "$u" -lt 1500 ] && return
    sleep 2
  done
}

one() {  # a row's setting ("" for the mode as it is): start, read the warm-up's lines, stop
  local set=$1 log=$2 pid said end=$((SECONDS + START_TIMEOUT))
  ( exec env $set WARMUP=1 bash "$HERE/../serve.sh" > "$log" 2>&1 ) &
  pid=$!
  while kill -0 $pid 2>/dev/null && [ $SECONDS -lt $end ] && ! grep -E -q '^\[qwen4 warm-up\] (done|the server)' "$log"; do
    sleep "$POLL"
  done
  if grep -q '^\[qwen4 warm-up\] WARNING' "$log"; then
    said="NOT TEXT: $(grep -m1 '^\[qwen4 warm-up\] WARNING' "$log" | sed 's/.*answer with text: //; s/\. The model.*//')"
  elif grep -q '^\[qwen4 warm-up\] done' "$log"; then
    said="text"
    grep -q 'request(s) failed' "$log" && said="text, but $(grep -m1 -o '[0-9]* request(s) failed' "$log")"
  elif kill -0 $pid 2>/dev/null; then
    said="no answer after $START_TIMEOUT s"
  else
    said="did not start: $(grep -a -E 'Error|error:|out of memory' "$log" | tail -1 | cut -c1-90)"
  fi
  # the server, its engine and the warm-up; then the card has to be free again
  kill -TERM -- -$pid 2>/dev/null
  for _ in $(seq 1 240); do kill -0 -- -$pid 2>/dev/null || break; sleep 0.25; done
  kill -KILL -- -$pid 2>/dev/null; wait $pid 2>/dev/null
  free_card
  printf '%-36s %s\n' "${set:-as it is}" "$said"
}

echo "MODE=$MODE on $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -1)"
n=0
one "" "$LOGS/0.log"
for set in "${rows[@]}"; do
  n=$((n + 1))
  one "$set" "$LOGS/$n.log"
done
echo "logs: $LOGS/<row>.log"
