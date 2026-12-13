#!/usr/bin/env bash
# The speed matrix of docs/turing-qwen4-tp2.md: thinking xhigh, 1536 tokens, 1 and 2 concurrent streams, greedy and
# T=0.6 (top_p 0.95), short math and short prose, then two ~32K-token prompts. The server must be up (HQ_URL, default
# http://127.0.0.1:8000). Prints one RESULT line per cell; tok/s is the per-stream steady state, wall_tps the
# two-stream aggregate while both decode.
#
#   bash qwen4/bench/sm75/matrix.sh TAG        results in $HQ_OUT (default: the current directory)
#   python3 qwen4/bench/sm75/mkprompts.py      once first: writes prompt32k_A.txt and prompt32k_B.txt (the server must be up)
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
T=${1:?usage: matrix.sh TAG}
export HQ_OUT=${HQ_OUT:-$PWD}
L=$HQ_OUT/matrix-$T.log; : > "$L"
export P5_SUFFIX=""
for pr in math prose; do for Tm in 0 0.6; do for c in 1 2; do
  python3 "$HERE/p5bench.py" "$T-short-$pr" 1536 $c $Tm "$HERE/$pr.txt" 2>&1 | { grep -v "^  s" || true; } >> "$L"
done; done; done
export P5_SUFFIX="$(cat "$HERE/suffix.txt")"
for Tm in 0 0.6; do for c in 1 2; do
  python3 "$HERE/p5bench.py" "$T-32k" 1536 $c $Tm "$HERE/prompt32k_A.txt,$HERE/prompt32k_B.txt" 2>&1 | sed 's/tail=.*//' >> "$L"
done; done
cat "$L"
