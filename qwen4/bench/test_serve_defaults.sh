#!/usr/bin/env bash
# CPU test of where qwen4/serve.sh looks for the checkpoint and the drafter when MODEL and DRAFT are not given:
# models/ at the top of the checkout, the directories the README's `hf download` lines make. serve.sh runs from a
# copy of the checkout's layout in a temporary directory and `vllm` is a stub that prints its arguments, so this
# needs no GPU, model or network. It also checks VISION=1's arguments and that a checkpoint without a vision tower is refused.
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

# VISION=1 (or --no-language-model-only) builds the vision tower; a checkpoint without its weights would serve it
# uninitialized, so it is refused
vis() {  # vis [VAR=value ...] [-- serve.sh arguments]
  local envs=(); while [ $# -gt 0 ] && [ "$1" != -- ]; do envs+=("$1"); shift; done; [ $# -gt 0 ] && shift
  OUT=$(cd "$T" && env -u MODE -u K -u ADAPT -u VISION -u VISION_IMAGES -u VISION_MAX_PIXELS PATH="$T/bin:$PATH" \
        WARMUP=0 MODEL="$T/other/ckpt" ${envs[@]+"${envs[@]}"} bash "$T/co/qwen4/serve.sh" "$@" 2>&1 < /dev/null); RC=$?
}
echo '{"weight_map": {"model.language_model.embed_tokens.weight": "model-1.safetensors"}}' \
  > "$T/other/ckpt/model.safetensors.index.json"
vis
has "no VISION: text only" "$OUT" "--language-model-only"
for k in VISION=1 "-- --no-language-model-only"; do
  vis $k
  check "$k, no vision tower in the checkpoint: exit 2" 2 $RC
  hasnot "  and starts no server" "$OUT" "argv:"
done
vis VISION=true
check "VISION=true: exit 2" 2 $RC
echo '{"weight_map": {"model.visual.pos_embed.weight": "vision.safetensors"}}' > "$T/other/ckpt/model.safetensors.index.json"
vis VISION=1
check "VISION=1 with the tower: exit 0" 0 $RC
hasnot "  serves the tower" "$OUT" "--language-model-only"
has "  images capped at 2,097,152 pixels" "$OUT" '{"size":{"shortest_edge":65536,"longest_edge":2097152}}'
has "  no limit on images, no video" "$OUT" '--limit-mm-per-prompt {"video":0}'
vis VISION=1 VISION_IMAGES=22 VISION_MAX_PIXELS=2182400
has "VISION_IMAGES caps the images" "$OUT" '--limit-mm-per-prompt {"image":22,"video":0}'
has "  VISION_MAX_PIXELS the size" "$OUT" '"longest_edge":2182400'
for k in VISION_IMAGES=0 VISION_IMAGES=01 VISION_IMAGES=x VISION_MAX_PIXELS=1000 VISION_MAX_PIXELS=02097152; do
  vis VISION=1 $k
  check "$k: exit 2" 2 $RC
done

echo "$N checks, $FAILS failed"
[ "$FAILS" = 0 ]
