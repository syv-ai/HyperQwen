#!/usr/bin/env bash
# CPU test of qwen4/serve-sm75.sh (the Turing launcher): a HOST other than 127.0.0.1, localhost or ::1 is refused
# without VLLM_API_KEY before anything starts, and allowed with it; the default binds 127.0.0.1; the modes pass their
# window and speculative config; a bad MODE or a missing checkpoint stops before vllm. serve-sm75.sh runs from a copy
# of the checkout's layout in a temporary directory and `vllm` is a stub that prints its arguments, so this needs no
# GPU, model or network.
#
#   bash qwen4/bench/test_serve_sm75.sh
set -u
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
T=$(cd -- "$T" && pwd -P)
mkdir -p "$T/bin" "$T/co/qwen4/data" "$T/ckpt" "$T/co/models/Qwen4-35B-A3B-Dflash2"
cp "$HERE/../serve-sm75.sh" "$T/co/qwen4/serve-sm75.sh"
echo '{}' > "$T/ckpt/config.json"
echo '{}' > "$T/co/models/Qwen4-35B-A3B-Dflash2/config.json"
printf '#!/usr/bin/env bash\necho "argv: $*"\necho "env: key=${VLLM_API_KEY-unset} replay=${HQ_GDN_REPLAY-unset} dvocab=${HQ_DFLASH_VOCAB-unset} mvocab=${HQ_MTP_VOCAB-unset}"\n' > "$T/bin/vllm"
chmod +x "$T/bin/vllm"
FAILS=0; N=0
run() {
  OUT=$(cd "$T" && env -u MODE -u MODEL -u DRAFT -u HOST -u PORT -u K -u MML -u VENV -u VLLM_API_KEY -u DRAFT_VOCAB \
        -u PARSERS -u DEFAULT_KW -u HQ_GDN_REPLAY -u HQ_DFLASH_VOCAB -u HQ_MTP_VOCAB PATH="$T/bin:$PATH" "$@" \
        bash "$T/co/qwen4/serve-sm75.sh" 2>&1 < /dev/null)
  RC=$?
}
check() {  # what, wanted, got
  N=$((N + 1))
  if [ "$2" = "$3" ]; then echo "ok    $1"; else FAILS=$((FAILS + 1)); echo "FAIL  $1: want [$2], got [$3]"; fi
}
has() {  # what, text, fixed string
  N=$((N + 1))
  if [ -n "$3" ] && printf '%s\n' "$2" | grep -q -F -e "$3"; then echo "ok    $1"
  else FAILS=$((FAILS + 1)); echo "FAIL  $1: no [$3] in [$2]"; fi
}
hasnot() {  # what, text, fixed string
  N=$((N + 1))
  if printf '%s\n' "$2" | grep -q -F -e "$3"; then FAILS=$((FAILS + 1)); echo "FAIL  $1: [$3] in [$2]"
  else echo "ok    $1"; fi
}

run MODEL="$T/ckpt"
check "default: starts" 0 $RC
has "  binds 127.0.0.1" "$OUT" "--host 127.0.0.1 --port 8000"
has "  DFlash2 K=4 from models/ at the top of the checkout" "$OUT" \
  "\"method\":\"dflash\",\"num_speculative_tokens\":4,\"model\":\"$T/co/models/Qwen4-35B-A3B-Dflash2\""
has "  the 524,288-token window" "$OUT" "--max-model-len 524288"
has "  GDN replay and the 64k draft vocabulary" "$OUT" "replay=1 dvocab=$T/co/qwen4/data/mtp_vocab64k.pt"

for h in 0.0.0.0 192.168.1.5 :: example.org; do
  run MODEL="$T/ckpt" HOST=$h
  check "HOST=$h without VLLM_API_KEY: exit 2" 2 $RC
  has "  says to set VLLM_API_KEY" "$OUT" "set VLLM_API_KEY"
  hasnot "  and starts no server" "$OUT" "argv:"
done
run MODEL="$T/ckpt" HOST=0.0.0.0 VLLM_API_KEY=
check "HOST=0.0.0.0 with an empty VLLM_API_KEY: exit 2" 2 $RC
run HOST=0.0.0.0
check "  refused before the MODEL check" 2 $RC
has "  (its message, not MODEL's)" "$OUT" "set VLLM_API_KEY"

run MODEL="$T/ckpt" HOST=0.0.0.0 VLLM_API_KEY=k1
check "HOST=0.0.0.0 with VLLM_API_KEY: starts" 0 $RC
has "  binds 0.0.0.0" "$OUT" "--host 0.0.0.0"
has "  and vllm sees the key" "$OUT" "key=k1"
for h in localhost ::1 127.0.0.1; do
  run MODEL="$T/ckpt" HOST=$h
  check "HOST=$h without a key: starts" 0 $RC
  has "  binds $h" "$OUT" "--host $h "
done

run MODEL="$T/ckpt" MODE=mtp
check "MODE=mtp: starts" 0 $RC
has "  MTP K=2" "$OUT" '{"method":"mtp","num_speculative_tokens":2}'
has "  262,144 window" "$OUT" "--max-model-len 262144"
has "  the MTP draft vocabulary" "$OUT" "mvocab=$T/co/qwen4/data/mtp_vocab64k.pt"
run MODEL="$T/ckpt" MODE=nospec
check "MODE=nospec: starts" 0 $RC
hasnot "  without a speculative config" "$OUT" "--speculative-config"
run MODEL="$T/ckpt" MODE=bad
check "MODE=bad: exit 2" 2 $RC
hasnot "  and starts no server" "$OUT" "argv:"
run MODEL="$T/none"
check "no checkpoint: exit 2" 2 $RC
run MODEL="$T/ckpt" DRAFT="$T/none"
check "dflash without a drafter: exit 2" 2 $RC

echo "$((N - FAILS))/$N passed"
[ "$FAILS" = 0 ]
