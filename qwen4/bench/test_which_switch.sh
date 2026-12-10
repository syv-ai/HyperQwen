#!/usr/bin/env bash
# CPU test of qwen4/bench/which_switch.sh: what it prints for a server that answers with text, one that does not,
# one that does not start and one that never answers, and that no server is left running. serve.sh and
# nvidia-smi are stubs, so it needs no GPU and no model (half a minute).
#
#   bash qwen4/bench/test_which_switch.sh
set -u
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
mkdir -p "$T/qwen4/bench" "$T/bin"
cp "$HERE/which_switch.sh" "$T/qwen4/bench/"
# The stub server: what the warm-up would say follows the row's setting. It stays up, as a server does, and
# starts a child of its own (the engine), which has to go with it. The sleep's length marks this test's own.
MARK=7$$
cat > "$T/qwen4/serve.sh" <<STUB
#!/usr/bin/env bash
echo "stub: MODE=\$MODE WARMUP=\${WARMUP-unset} HQ_W4=\${HQ_W4-unset}"
kind=garbage
[ "\${HQ_NORMS-}" = 0 ] && kind=text
[ "\${MML-}" = 4096 ] && kind=dies
[ "\${SEQS-}" = 2 ] && kind=hangs
[ "\${HQ_W4+set}" = set ] && kind=failed
[ \$kind = dies ] && { echo "torch.OutOfMemoryError: CUDA out of memory" >&2; exit 1; }
sleep $MARK &
case \$kind in
  text) echo "[qwen4 warm-up] done in 4.9 s (first request 0.2 s)" >&2 ;;
  failed) echo "[qwen4 warm-up] done in 4.9 s (first request 0.2 s); 2 request(s) failed" >&2 ;;
  garbage) echo "[qwen4 warm-up] WARNING: this server does not answer with text: an answer is one token repeated ('!'). The model's kernels compute wrongly on this machine (the card, its driver, or something that changes the card): see \"If it does not start\" in qwen4/README.md" >&2
           echo "[qwen4 warm-up] done in 5.0 s (first request 0.2 s)" >&2 ;;
esac
wait
STUB
# nvidia-smi: the card's name and driver, or the memory in use (STUB_SMI=words: an answer that is no number)
cat > "$T/bin/nvidia-smi" <<'STUB'
#!/bin/sh
case "$*" in
  *memory.used*) [ "${STUB_SMI-}" = words ] && echo "[N/A]" || echo 1 ;;
  *) echo "Stub RTX, 1.0" ;;
esac
STUB
chmod +x "$T/bin/nvidia-smi"

N=0; FAILS=0
has() { N=$((N + 1)); if printf '%s\n' "$2" | grep -q -F -- "$3"; then echo "ok   $1"; else echo "FAIL $1: no '$3' in:"; printf '%s\n' "$2" | sed 's/^/       /'; FAILS=$((FAILS + 1)); fi; }
check() { N=$((N + 1)); if [ "$2" = "$3" ]; then echo "ok   $1"; else echo "FAIL $1: expected '$2', got '$3'"; FAILS=$((FAILS + 1)); fi; }

echo "the named rows, after the mode as it is"
OUT=$(cd "$T" && PATH="$T/bin:$PATH" MODE=conc START_TIMEOUT=3 POLL=0.2 LOGS="$T/logs" \
  bash qwen4/bench/which_switch.sh HQ_NORMS=0 MML=4096 SEQS=2 HQ_W4= 2>&1)
has "  the card and its driver" "$OUT" "MODE=conc on Stub RTX, 1.0"
has "  as it is: the warm-up's reason" "$OUT" "as it is                             NOT TEXT: an answer is one token repeated ('!')"
has "  a row that brings the text back" "$OUT" "HQ_NORMS=0                           text"
has "  a row that does not start, with the log's error" "$OUT" "MML=4096                             did not start: torch.OutOfMemoryError: CUDA out of memory"
has "  a row that never answers" "$OUT" "SEQS=2                               no answer after 3 s"
has "  a row whose warm-up had failed requests" "$OUT" "HQ_W4=                               text, but 2 request(s) failed"
check "  five lines of results and two around them" 7 "$(printf '%s\n' "$OUT" | wc -l | tr -d ' ')"
has "  the row's setting reaches the server, with the warm-up on" "$(cat "$T/logs/4.log")" "stub: MODE=conc WARMUP=1 HQ_W4="
has "  and the first server has none" "$(cat "$T/logs/0.log")" "HQ_W4=unset"
sleep 1
check "  no server and no child of one is left" 0 "$(ps -eo args | grep -c "[s]leep $MARK")"

echo "every row of a mode"
OUT=$(cd "$T" && PATH="$T/bin:$PATH" MODE=mtp START_TIMEOUT=3 POLL=0.2 LOGS="$T/logs2" bash qwen4/bench/which_switch.sh 2>&1)
check "  MODE=mtp: 18 rows after the first" 21 "$(printf '%s\n' "$OUT" | wc -l | tr -d ' ')"
has "  the hyper-connections' row keeps the KV cache in MODE=mtp" "$OUT" "HQ_HC_INT8=0                         NOT TEXT"
has "  the drafts' rows" "$OUT" "LOOKUP=0                             NOT TEXT"
check "  no server is left" 0 "$(ps -eo args | grep -c "[s]leep $MARK")"

echo "a card whose memory nvidia-smi does not tell"
S=$SECONDS
OUT=$(cd "$T" && PATH="$T/bin:$PATH" STUB_SMI=words MODE=conc START_TIMEOUT=3 POLL=0.2 LOGS="$T/logs3" \
  bash qwen4/bench/which_switch.sh HQ_NORMS=0 2>&1)
has "  the rows as before" "$OUT" "HQ_NORMS=0                           text"
check "  two results, the two lines around them and no complaint" 4 "$(printf '%s\n' "$OUT" | wc -l | tr -d ' ')"
check "  a fixed wait for each server, not the whole minute" yes "$([ $((SECONDS - S)) -lt 40 ] && echo yes || echo "$((SECONDS - S)) s")"

echo "$N checks, $FAILS failed"
[ "$FAILS" = 0 ]
