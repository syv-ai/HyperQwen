#!/usr/bin/env bash
# CPU test of where qwen4/serve.sh looks for the checkpoint and the drafter when MODEL and DRAFT are not given:
# models/ at the top of the checkout, the directories the README's `hf download` lines make. serve.sh runs from a
# copy of the checkout's layout in a temporary directory and `vllm` is a stub that prints its arguments, so this
# needs no GPU, model or network.
#
#   bash qwen4/bench/test_serve_defaults.sh
set -u
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
T=$(cd -- "$T" && pwd -P)   # the path serve.sh's own `pwd` gives (macOS: /var is a link)
mkdir -p "$T/bin" "$T/co/qwen4" "$T/other/ckpt" "$T/other/draft"
cp "$HERE/../serve.sh" "$T/co/qwen4/serve.sh"
printf '#!/usr/bin/env bash\necho "argv: $*"\n' > "$T/bin/vllm"
chmod +x "$T/bin/vllm"
CK=$T/co/models/Qwen4-35B-A3B-HyperQwen
DR=$T/co/models/Qwen4-35B-A3B-Dflash2
FAILS=0; N=0
# run [VAR=value ...]: OUT is what the stub printed (or serve.sh's message), RC the exit code
run() {
  OUT=$(cd "$T" && env -u MODE -u MODEL -u DRAFT -u HOST_KV -u MML -u SEQS -u KVM -u K -u ADAPT -u HQ_SPEC_ADAPT \
        -u HQ_W4 -u HQ_W4_SIDECAR -u VENV PATH="$T/bin:$PATH" WARMUP=0 "$@" bash "$T/co/qwen4/serve.sh" 2>&1 < /dev/null)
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

run MODE=mtp
check "no MODEL and no checkpoint under models/: exit 2" 2 $RC
has "  names the directory it looked in" "$OUT" "no checkpoint in $CK"
has "  and the line that fetches the published one" "$OUT" \
  "hf download syvai/Qwen4-35B-A3B-HyperQwen --local-dir $CK"
hasnot "  and starts no server" "$OUT" "argv:"

mkdir -p "$CK"
run MODE=mtp
check "an empty directory is not a checkpoint: exit 2" 2 $RC

: > "$CK/config.json"
for mode in conc mtp; do
  run MODE=$mode
  check "MODE=$mode without MODEL: exit 0" 0 $RC
  has "  serves the checkpoint under models/" "$OUT" "argv: serve $CK "
done
run
check "no MODE either: exit 0" 0 $RC
has "  the default mode, the same checkpoint" "$OUT" "argv: serve $CK "

: > "$T/other/ckpt/config.json"
run MODE=mtp MODEL="$T/other/ckpt"
check "a MODEL that is given: exit 0" 0 $RC
has "  is the one served" "$OUT" "argv: serve $T/other/ckpt "
run MODE=mtp MODEL=/nowhere
check "a MODEL that is given is not checked here: exit 0" 0 $RC
has "  vLLM gets it as it is" "$OUT" "argv: serve /nowhere "

run MODE=dflash
check "MODE=dflash without DRAFT and no drafter under models/: exit 2" 2 $RC
has "  names the directory it looked in" "$OUT" "MODE=dflash: no drafter in $DR"
has "  and the line that fetches it" "$OUT" "hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir $DR"
hasnot "  and starts no server" "$OUT" "argv:"

mkdir -p "$DR"; : > "$DR/config.json"
run MODE=dflash
check "MODE=dflash with both under models/: exit 0" 0 $RC
has "  serves the checkpoint" "$OUT" "argv: serve $CK "
has "  with the drafter under models/" "$OUT" "\"model\":\"$DR\""

run MODE=dflash DRAFT="$T/other/draft"
check "a DRAFT that is given: exit 0" 0 $RC
has "  is the one used" "$OUT" "\"model\":\"$T/other/draft\""

echo "$N checks, $FAILS failed"
[ "$FAILS" = 0 ]
