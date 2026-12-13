#!/usr/bin/env bash
# 32K thinking runs, greedy and sampled, 1 and 2 streams, fixed seed and no per-run nonce (so a repeat is comparable),
# then the GPU step time per cell (steps.py: step_ms = 1000 * streams * tokens_per_step / aggregate tok/s).
#   bash qwen4/bench/sm75/quick.sh TAG
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
T=${1:?usage: quick.sh TAG}
export HQ_OUT=${HQ_OUT:-$PWD}
L=$HQ_OUT/quick-$T.log; : > "$L"
export P5_NONCE=0 P5_SEED=1234 P5_SUFFIX="$(cat "$HERE/suffix.txt")"
for Tm in 0 0.6; do for c in 1 2; do
  python3 "$HERE/p5bench.py" "$T-32k" 1536 $c $Tm "$HERE/prompt32k_A.txt,$HERE/prompt32k_B.txt" 2>&1 | sed 's/tail=.*//' >> "$L"
done; done
grep RESULT "$L" | python3 "$HERE/steps.py"
