#!/usr/bin/env bash
# CPU test of qwen4/docker-entrypoint.sh: what it asks the Hub, what it fetches, when, and what it leaves on disk.
# `hf`, `python` (the Hub's file listing), `df` and serve.sh are stubs and /models is a temp directory, so it
# needs no Docker, GPU, model or network. The image build runs it (qwen4/Dockerfile).
#
#   bash qwen4/bench/test_docker_entrypoint.sh
set -u
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
mkdir -p "$T/app" "$T/bin" "$T/models"
# the entrypoint as it is, with /models moved into the temp directory
sed "s#^MODELS=/models\$#MODELS=$T/models#" "$HERE/../docker-entrypoint.sh" > "$T/app/docker-entrypoint.sh"
grep -q "^MODELS=$T/models\$" "$T/app/docker-entrypoint.sh" \
  || { echo "FAIL: the entrypoint has no MODELS=/models line"; exit 1; }
printf 'echo "serve.sh MODE=$MODE MODEL=$MODEL DRAFT=${DRAFT-unset} argv: $*"\n' > "$T/app/serve.sh"

# What the stub Hub has: the checkpoint (43.25 GB; one file in a directory, and two that no weight index names)
# and, under any other name, a drafter (0.79 GB).
printf '%s\n' config.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors w4_gptq.safetensors \
  tokenizer-compat/tokenizer.json > "$T/files.checkpoint"
printf '%s\n' config.json model.safetensors > "$T/files.drafter"

# python -c CODE REPO REV, the entrypoint's question to the Hub: the size in kilobytes, then the files.
# STUB_HUB=down: the Hub does not answer.
cat > "$T/bin/python" <<'EOF'
#!/usr/bin/env bash
echo "list $3 $4 | offline=${HF_HUB_OFFLINE-unset}" >> "$STUB_LOG"
[ "${STUB_HUB:-up}" = up ] || { echo "[qwen4] ConnectError: the stub Hub is down" >&2; exit 1; }
case "$3" in
  */Qwen4-35B-A3B-HyperQwen) echo 42237920; cat "$STUB_FILES.checkpoint" ;;
  *) echo 771803; cat "$STUB_FILES.drafter" ;;
esac
EOF
# hf download REPO --revision REV --local-dir DIR. STUB_HF: ok (every file), fail (exit 1, as on an HTTP error),
# cut (the first two files and a partial one, then exit 1), part (every file but the last, and exit 0), nohub
# (nothing, and exit 0: what hf does without the Hub on a directory it has no listing of), slow (sleeps, to be
# stopped). It appends its arguments and the partial files it finds to the log.
cat > "$T/bin/hf" <<'EOF'
#!/usr/bin/env bash
dir=${!#}
partial=$(find "$dir/.cache" -name '*.incomplete' 2> /dev/null | wc -l | tr -d ' ')
echo "hf $* | offline=${HF_HUB_OFFLINE-unset} | partial files: $partial" >> "$STUB_LOG"
case "$2" in */Qwen4-35B-A3B-HyperQwen) list=$STUB_FILES.checkpoint ;; *) list=$STUB_FILES.drafter ;; esac
write() {  # how many of the files
  local f
  head -n "$1" "$list" | while IFS= read -r f; do mkdir -p "$(dirname "$dir/$f")"; echo x > "$dir/$f"; done
}
all=$(wc -l < "$list")
case "${STUB_HF:-ok}" in
  ok) write "$all" ;;
  part) write $((all - 1)) ;;
  cut) write 2
       mkdir -p "$dir/.cache/huggingface/download"
       echo x > "$dir/.cache/huggingface/download/abc.1234abcd.incomplete"
       exit 1 ;;
  fail) exit 1 ;;
  nohub) exit 0 ;;
  slow) echo $$ > "$STUB_LOG.pid"; exec sleep 60 ;;
esac
EOF
# df -Pk DIR: STUB_DF_FREE kilobytes free (plenty when unset)
cat > "$T/bin/df" <<'EOF'
#!/usr/bin/env bash
echo "Filesystem 1024-blocks Used Available Capacity Mounted on"
echo "stub 0 0 ${STUB_DF_FREE:-900000000} 0% /"
EOF
chmod +x "$T/bin/python" "$T/bin/hf" "$T/bin/df"

REPO=syvai/Qwen4-35B-A3B-HyperQwen; REV=945a4c20f0fb1aeb0bf1be1557318544d7946e82
DREPO=RadixArk/Qwen4-35B-A3B-Dflash2; DREV=162f0a55c9d0649a91eaf7d4514df15f6c5c95c8
M=$T/models/Qwen4-35B-A3B-HyperQwen; D=$T/models/Qwen4-35B-A3B-Dflash2
FAILS=0; N=0
# run [VAR=value ...] -- [entrypoint arguments]: runs the entrypoint; OUT holds its output, RC its exit code,
# CALLS what the stubs logged (a "list" line for a question to the Hub, an "hf" line for a download), HFS the
# number of downloads
run() {
  local envs=()
  while [ $# -gt 0 ] && [ "$1" != -- ]; do envs+=("$1"); shift; done
  shift
  : > "$T/log"
  OUT=$(env -u MODE -u MODEL -u DRAFT -u MODELS_DIR -u HF_REVISION -u HF_REPO -u DRAFT_REPO -u DRAFT_REVISION \
        -u STUB_HF -u STUB_HUB -u STUB_DF_FREE PATH="$T/bin:$PATH" STUB_LOG="$T/log" STUB_FILES="$T/files" \
        ${envs[@]+"${envs[@]}"} bash "$T/app/docker-entrypoint.sh" "$@" 2>&1 < /dev/null); RC=$?
  CALLS=$(cat "$T/log"); HFS=$(grep -c '^hf ' "$T/log")
}
check() {  # what, wanted, got
  N=$((N + 1))
  if [ "$2" = "$3" ]; then echo "ok    $1"; else FAILS=$((FAILS + 1)); echo "FAIL  $1: want [$2], got [$3]"; fi
}
has() {  # what, text, pattern
  N=$((N + 1))
  if printf '%s\n' "$2" | grep -q -e "$3"; then echo "ok    $1"
  else FAILS=$((FAILS + 1)); echo "FAIL  $1: no [$3] in [$2]"; fi
}
mark() { cat "$1/.hyperqwen-fetched" 2> /dev/null || echo none; }
reset() { rm -rf "$T/models"; mkdir -p "$T/models"; }

run -- prepare
check "prepare, empty /models: exit 0" 0 $RC
check "  the Hub is asked for the files, then one download at the pinned revision, the Hub allowed for both" \
  "list $REPO $REV | offline=0
hf download $REPO --revision $REV --local-dir $M | offline=0 | partial files: 0" "$CALLS"
check "  the mark names the revision" "$REV" "$(mark "$M")"
has "  the log says what it fetches, where, and how much" "$OUT" "fetching $REPO at $REV into $M (once, 43.3 GB"

run -- serve --max-num-batched-tokens 4096
check "serve after that: the Hub is not asked and nothing is downloaded" "" "$CALLS"
check "  serve.sh gets MODE, MODEL, --host and what followed serve" \
  "serve.sh MODE=conc MODEL=$M DRAFT=unset argv: --host 0.0.0.0 --max-num-batched-tokens 4096" "$OUT"
run --
check "no argument serves" "serve.sh MODE=conc MODEL=$M DRAFT=unset argv: --host 0.0.0.0" "$OUT"
run MODE=agent -- serve
check "MODE=agent: nothing more to fetch (it is MODE=mtp underneath)" "" "$CALLS"
check "  serve.sh gets it as it is" "serve.sh MODE=agent MODEL=$M DRAFT=unset argv: --host 0.0.0.0" "$OUT"

run MODE=dflash -- serve
check "MODE=dflash: only the drafter is asked for and fetched" \
  "list $DREPO $DREV | offline=0
hf download $DREPO --revision $DREV --local-dir $D | offline=0 | partial files: 0" "$CALLS"
has "  with its own size" "$OUT" "fetching $DREPO at $DREV into $D (once, 0.8 GB"
has "  serve.sh gets DRAFT" "$OUT" "^serve.sh MODE=dflash MODEL=$M DRAFT=$D argv: --host 0.0.0.0\$"

run HF_REVISION=0123abcd -- prepare
has "another HF_REVISION fetches again" "$CALLS" "^hf download $REPO --revision 0123abcd "
check "  and the mark follows" 0123abcd "$(mark "$M")"
has "  it says the files are there" "$OUT" "has its files but not the mark of 0123abcd"

: > "$M/.hyperqwen-fetched"   # the empty mark of the first image
run STUB_DF_FREE=10 -- prepare
check "an empty mark on a complete directory: one download, whatever the disk has free" 1 "$HFS"
check "  exit 0, and the mark names the revision" "0 $REV" "$RC $(mark "$M")"

run MODELS_DIR=/nonexistent/elsewhere -- prepare
check "MODELS_DIR in the container's environment (qwen4/.env) moves nothing: exit 0, no call" "0 " "$RC $CALLS"

rm "$M/.hyperqwen-fetched"
run STUB_HUB=down -- serve
check "a complete directory without its mark, the Hub down: exit 1, no download, no mark" \
  "1 0 none" "$RC $HFS $(mark "$M")"
has "  it says so" "$OUT" "the Hub did not list the files of $REPO at $REV, so $M can be neither fetched nor checked"
has "  and what serves the directory anyway" "$OUT" "A directory that is complete is served as it is with MODEL"
run STUB_HUB=down MODEL=$M -- serve
check "  MODEL set to it: served, the Hub is not asked" \
  "serve.sh MODE=conc MODEL=$M DRAFT=unset argv: --host 0.0.0.0 " "$OUT $CALLS"

reset
run STUB_HUB=down -- prepare
check "empty /models, the Hub down: exit 1, no download, nothing created" \
  "1 0 no" "$RC $HFS $([ -e "$M" ] && echo yes || echo no)"

run STUB_HF=fail -- prepare
check "hf fails: exit 1, no mark" "1 none" "$RC $(mark "$M")"
has "  it says so" "$OUT" "the fetch of $REPO failed"

reset
run STUB_HF=cut -- prepare
check "a fetch that is cut short: exit 1, no mark" "1 none" "$RC $(mark "$M")"
check "  it left a partial file" 1 "$(find "$M/.cache" -name '*.incomplete' | wc -l | tr -d ' ')"
run STUB_HF=nohub -- prepare
has "the next fetch starts without the partial file" "$CALLS" "partial files: 0\$"
check "  hf ends with 0 and fetched nothing: exit 1, no mark" "1 none" "$RC $(mark "$M")"
has "  it names the first file that is missing" "$OUT" \
  "is not complete after the fetch (model-00002-of-00002.safetensors is missing)"
run STUB_HF=part -- prepare
check "hf ends with 0 and one file is missing, one that no weight index names: exit 1, no mark" \
  "1 none" "$RC $(mark "$M")"
has "  it names the file" "$OUT" "is not complete after the fetch (tokenizer-compat/tokenizer.json is missing)"
run -- prepare
check "the fetch after that completes: exit 0 and the mark" "0 $REV" "$RC $(mark "$M")"

reset
run STUB_DF_FREE=20000000 -- prepare
check "20.5 GB free for 43.3 and one to spare: exit 1, no download" "1 0" "$RC $HFS"
has "  it says what it takes and what is there" "$OUT" \
  "$REPO takes 43.3 GB, and one to spare, in $M: it holds 0.0 GB and the disk has 20.5 GB free"
run STUB_DF_FREE=43200000 -- prepare
check "44.2 GB free: exit 1 too" "1 0" "$RC $HFS"
run STUB_DF_FREE=43300000 -- prepare
check "44.3 GB free: fetched" "0 $REV" "$RC $(mark "$M")"
reset
run STUB_DF_FREE=unknown -- prepare
check "a df that gives no number does not stop the fetch" "0 $REV" "$RC $(mark "$M")"

reset
mkdir -p "$T/own"
run MODEL=$T/own -- serve
check "MODEL without a config.json: exit 1, no call" "1 " "$RC $CALLS"
has "  it says so" "$OUT" "MODEL=$T/own holds no checkpoint"
echo '{}' > "$T/own/config.json"
run MODEL=$T/own MODE=mtp -- serve
check "MODEL with one: served as it is, no call" \
  "serve.sh MODE=mtp MODEL=$T/own DRAFT=unset argv: --host 0.0.0.0 " "$OUT $CALLS"
run MODEL=$T/own MODE=dflash DRAFT=$T/own -- prepare
check "MODEL and DRAFT given, MODE=dflash: no call, exit 0" "0 " "$RC $CALLS"
run MODEL=$T/own MODE=dflash STUB_DF_FREE=1700000 -- prepare
check "MODEL given, the drafter with 1.7 GB free: exit 1, no download" "1 0" "$RC $HFS"
has "  it names the drafter and its size" "$OUT" \
  "$DREPO takes 0.8 GB, and one to spare, in $D: it holds 0.0 GB and the disk has 1.7 GB free"

run MODE=fast -- serve
check "MODE=fast: exit 2, no call" "2 " "$RC $CALLS"
run -- echo a "b c"
check "another command runs as it is" "a b c" "$OUT"

# a stop during the fetch: the entrypoint ends within a few seconds and takes hf with it
reset
: > "$T/log"; rm -f "$T/log.pid"
env -u MODE -u MODEL PATH="$T/bin:$PATH" STUB_LOG="$T/log" STUB_FILES="$T/files" STUB_HF=slow \
  bash "$T/app/docker-entrypoint.sh" prepare > "$T/stop.out" 2>&1 < /dev/null &
EP=$!
for _ in 1 2 3 4 5 6 7 8 9 10; do [ -s "$T/log.pid" ] && break; sleep 0.5; done
HFPID=$(cat "$T/log.pid" 2> /dev/null || echo 0)
kill -TERM $EP; t0=$(date +%s); wait $EP; RC=$?
check "TERM during the fetch: exit 143" 143 $RC
check "  within 5 s" yes "$([ $(( $(date +%s) - t0 )) -le 5 ] && echo yes || echo no)"
sleep 0.5
check "  hf is gone too" gone "$(kill -0 "$HFPID" 2> /dev/null && echo running || echo gone)"
check "  no mark" none "$(mark "$M")"

echo "$N checks, $FAILS failed"
[ "$FAILS" = 0 ]
