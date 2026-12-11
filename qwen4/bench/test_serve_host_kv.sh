#!/usr/bin/env bash
# CPU test of what qwen4/serve.sh hands to `vllm serve` with and without HOST_KV (the host-memory KV tier for
# long contexts), and of its prefill chunk and allocator defaults: `vllm` is a stub that prints the KV layout and
# allocator of its environment and its arguments, so this needs no GPU, model or network.
#
#   bash qwen4/bench/test_serve_host_kv.sh
set -u
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
mkdir -p "$T/bin" "$T/plain" "$T/w4"
: > "$T/w4/w4_gptq.safetensors"   # a checkpoint with the GPTQ sidecar: the int4 GDN projections and 96 streams
printf '#!/usr/bin/env bash\necho "layout=$VLLM_KV_CACHE_LAYOUT replay=${HQ_GDN_REPLAY-unset} screen=$HQ_LM_SCREEN argv: $* | alloc=${PYTORCH_CUDA_ALLOC_CONF-unset}"\n' > "$T/bin/vllm"
chmod +x "$T/bin/vllm"
connector() {  # the argument serve.sh adds for a pool of $1 GiB
  printf '%s' "--kv-transfer-config {\"kv_connector\":\"HiSparseConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"host_pool_gib\":$1}}"
}
FAILS=0; N=0
# run [VAR=value ...] -- [serve.sh arguments]: OUT is what the stub printed (or serve.sh's message), RC the exit code
run() {
  local envs=()
  while [ $# -gt 0 ] && [ "$1" != -- ]; do envs+=("$1"); shift; done
  shift
  OUT=$(env -u MODE -u HOST_KV -u MML -u SEQS -u KVM -u K -u ADAPT -u HQ_SPEC_ADAPT -u HQ_W4 -u HQ_W4_SIDECAR \
        -u LOOKUP -u KCOPY -u HQ_SPEC_LOOKUP -u HOST_CHATS \
        -u HQ_GDN_STATE_INT8 -u HQ_ATTN_BLOCK -u HQ_GDN_REPLAY -u HQ_MTP_VOCAB -u HQ_LM_SCREEN -u VENV -u DRAFT -u PYTORCH_CUDA_ALLOC_CONF -u PYTORCH_ALLOC_CONF -u HQ_MOE_MANAGED PATH="$T/bin:$PATH" WARMUP=0 LOW_RAM=0 MODEL="$T/w4" \
        ${envs[@]+"${envs[@]}"} bash "$HERE/../serve.sh" "$@" 2>&1 < /dev/null); RC=$?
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

run --
check "without HOST_KV: exit 0" 0 $RC
has "  the packed layout" "$OUT" "layout=BLHNC replay=unset screen=1 argv: serve $T/w4 "
has "  prompts in chunks of 1024 tokens" "$OUT" "--max-num-batched-tokens 1024 "
has "  the throughput defaults" "$OUT" "--max-model-len 2048 --max-num-seqs 96 --kv-cache-memory 2600000000"
hasnot "  no connector" "$OUT" "--kv-transfer-config"
has "  3% of the KV cache's pages kept free at admission, new prompts in every fourth step, and prefill graphs up to the 1,024-token step in a coarse grid" "$OUT" \
  '--kv-cache-memory 2600000000 --watermark 0.03 --prefill-schedule-interval 4 --compilation-config {"prefill_cudagraph_capture_token_sizes":[1,2,4,8,16,32,48,64,96,128,160,192,256,320,384,448,512,640,768,896,1024]}'
PLAIN=$OUT
run HOST_KV=0 --
check "HOST_KV=0 is the same line" "$PLAIN" "$OUT"
run MODEL="$T/plain" --
has "a checkpoint without the sidecar keeps its own defaults" "$OUT" "--max-num-seqs 80 --kv-cache-memory 2000000000"

run HOST_KV=11 --
check "HOST_KV=11: exit 0" 0 $RC
has "  token rows in BLNHC order" "$OUT" "layout=BLNHC replay=unset screen=1 argv: serve $T/w4 "
has "  prompts in chunks of 4096 tokens" "$OUT" "--max-num-batched-tokens 4096 "
has "  one request of up to the model's 1M tokens, 1.5 GB of cache on the card" "$OUT" \
  "--max-model-len 1048576 --max-num-seqs 1 --kv-cache-memory 1500000000"
has "  the connector with the pool's size" "$OUT" "$(connector 11)"
has "  graphs for short prompts, which one request at a time would not get" "$OUT" \
  "$(connector 11) --compilation-config {\"cudagraph_capture_sizes\":[1,2,4,8,16,24,32,48,64,96,128,192,256]}"
JSON=$(printf '%s\n' "$OUT" | sed -n 's/.*--kv-transfer-config \({.*}}\).*/\1/p')
check "  its configuration is JSON" 11 \
  "$(printf '%s' "$JSON" | python3 -c 'import json, sys; print(json.load(sys.stdin)["kv_connector_extra_config"]["host_pool_gib"])' 2>&1)"
run HOST_KV=11 MODEL="$T/plain" --
has "  the same without the sidecar" "$OUT" "--max-model-len 1048576 --max-num-seqs 1 --kv-cache-memory 1500000000"

run HOST_KV=4 --
has "HOST_KV=4: 400,000 tokens" "$OUT" "--max-model-len 400000 --max-num-seqs 1 "
run HOST_KV=08 --
has "HOST_KV=08 is 8 GiB, not an octal number" "$OUT" \
  "--max-model-len 800000 --max-num-seqs 1 --kv-cache-memory 1500000000 $(connector 8)"
run HOST_KV=64 --
has "a pool larger than the model's context: 1M tokens" "$OUT" "--max-model-len 1048576 "
run HOST_KV=11 MML=600000 SEQS=2 KVM=1200000000 --
has "MML, SEQS and KVM still decide" "$OUT" "--max-model-len 600000 --max-num-seqs 2 --kv-cache-memory 1200000000"
run HOST_KV=11 -- --max-num-batched-tokens 2048
has "an argument for vllm serve comes last, so it wins" "$OUT" "192,256]} --max-num-batched-tokens 2048"

mkdir -p "$T/drafter"
run MODE=dflash DRAFT="$T/drafter" HOST_KV=11 --
check "MODE=dflash with HOST_KV: exit 2" 2 $RC
has "  with a message" "$OUT" "HOST_KV serves MODE=conc and MODE=mtp"
hasnot "  and no server" "$OUT" "argv:"
run MODE=dflash DRAFT="$T/drafter" --
has "  and without HOST_KV it starts as before" "$OUT" "layout=BLHNC replay=1 screen=1 argv: serve $T/w4 "

run MODE=mtp --
has "MODE=mtp without HOST_KV: the MTP head's 8 drafts, 63 rows for a text that repeats" "$OUT" '"num_speculative_tokens":63'
run MODE=mtp LOOKUP=0 --
has "  with LOOKUP=0 the 8 drafts" "$OUT" '"num_speculative_tokens":8'
has "  the packed layout, the replay ring" "$OUT" "layout=BLHNC replay=1 screen=1 argv: serve $T/w4 "
run MODE=mtp HOST_KV=12 --
check "MODE=mtp with HOST_KV=12: exit 0" 0 $RC
has "  6 drafts" "$OUT" '"num_speculative_tokens":6'
has "  token rows in BLNHC order, the replay ring, no LM-head screen" "$OUT" "layout=BLNHC replay=1 screen=0 argv: serve $T/w4 "
has "  up to 524,288 tokens, 1.2 GB of card cache" "$OUT" "--max-model-len 524288 --max-num-seqs 1 --kv-cache-memory 1200000000 $(connector 12)"
check "  one list of graph sizes, the drafter's" 1 "$(printf '%s\n' "$OUT" | grep -o -e '--compilation-config' | wc -l | tr -d ' ')"
run MODE=mtp HOST_KV=4 --
has "MODE=mtp with HOST_KV=4: 90,000 tokens a GiB" "$OUT" "--max-model-len 360000 --max-num-seqs 1 "
run MODE=mtp HOST_KV=4 HQ_LM_SCREEN=1 --
has "  HQ_LM_SCREEN=1 keeps the screen" "$OUT" "layout=BLNHC replay=1 screen=1 argv: serve $T/w4 "
run MODE=mtp HOST_KV=11 K=2 --
has "  K below the limit is taken" "$OUT" '"num_speculative_tokens":2'
run MODE=mtp HOST_KV=11 K=8 --
has "  and K=8, the MTP head's most" "$OUT" '"num_speculative_tokens":8'
run MODE=mtp HOST_KV=11 ADAPT=0 --
has "  ADAPT=0: 2 drafts in every step, as without the tier" "$OUT" '"num_speculative_tokens":2'
run MODE=mtp HOST_KV=11 K=9 --
check "  K=9: exit 2" 2 $RC
has "  with a message" "$OUT" "K=9: with HOST_KV a step drafts at most 8 tokens"
hasnot "  and no server" "$OUT" "argv:"

for bad in 1.5 -1 11GiB yes; do
  run HOST_KV=$bad --
  check "HOST_KV=$bad: exit 2" 2 $RC
  has "  with a message" "$OUT" "HOST_KV=$bad: whole GiB"
  hasnot "  and no server" "$OUT" "argv:"
done

# The prefill chunk: 2048 tokens with a drafter at the mode's own KV cache size, 1024 otherwise. And the prefill
# graphs with it: up to 1,024 tokens where the chunk is 2048, up to 256 (the list every other server gets) elsewhere
SMALL='--compilation-config {"cudagraph_capture_sizes":[1,2,4,8,16,24,32,48,64,96,128,192,256]}'
LARGE='--compilation-config {"prefill_cudagraph_capture_token_sizes":[1,2,4,8,16,24,32,48,64,96,128,192,256,384,512,768,1024]}'
COARSE='--compilation-config {"prefill_cudagraph_capture_token_sizes":[1,2,4,8,16,32,48,64,96,128,160,192,256,320,384,448,512,640,768,896,1024]}'
one() {  # what: one list of graph sizes on the line, and neither key next to the other in it
  check "$1" "1 1" "$(printf '%s\n' "$OUT" | grep -o -e '--compilation-config' | wc -l | tr -d ' ') $(printf '%s\n' "$OUT" | grep -o -e 'cudagraph_capture[a-z_]*sizes' | wc -l | tr -d ' ')"
}
run MODE=mtp --
has "MODE=mtp: prompts in chunks of 2048 tokens" "$OUT" "--max-num-batched-tokens 2048 "
has "  and prefill graphs up to 1,024 tokens" "$OUT" "$LARGE"
one "  that list alone (vLLM refuses the two keys together)"
for kvm in 700000000 500000000; do
  run MODE=mtp KVM=$kvm --
  has "  KVM=$kvm (not above the mode's own): 2048" "$OUT" "--max-num-batched-tokens 2048 "
  has "    and the graphs up to 1,024" "$OUT" "$LARGE"
done
run MODE=mtp MML=32768 SEQS=4 KVM=1600000000 --
has "  a larger KV cache (the settings for long prompts): 1024, the card is nearly full there" "$OUT" "--max-num-batched-tokens 1024 "
has "    and the graphs up to 256, as before" "$OUT" "$SMALL"
one "    that list alone"
run MODE=mtp KVM=1G --
has "  a KVM that is not a count of bytes: 1024" "$OUT" "--max-num-batched-tokens 1024 "
has "    and the graphs up to 256" "$OUT" "$SMALL"
run MODE=dflash DRAFT="$T/w4" --
has "MODE=dflash: prompts in chunks of 2048 tokens" "$OUT" "--max-num-batched-tokens 2048 "
has "  and prefill graphs up to 1,024 tokens" "$OUT" "$LARGE"
one "  that list alone"
run MODE=dflash DRAFT="$T/w4" MML=32768 KVM=1500000000 --
has "  a larger KV cache: 1024" "$OUT" "--max-num-batched-tokens 1024 "
has "    and the graphs up to 256" "$OUT" "$SMALL"
# MODE=conc: a step with a new prompt in it is a prefill step, and vLLM's own prefill graphs end at 192 tokens. A
# coarser grid up to the 1,024-token step, at the mode's own KV cache size or less
run MODE=conc --
has "MODE=conc: prompts in chunks of 1024 tokens" "$OUT" "--max-num-batched-tokens 1024 "
has "  and prefill graphs up to 1,024 tokens in a coarse grid" "$OUT" "$COARSE"
one "  that list alone"
run MODE=conc KVM=1000000000 --
has "conc with a smaller KV cache: still 1024" "$OUT" "--max-num-batched-tokens 1024 "
has "  and the same graphs" "$OUT" "$COARSE"
run MODE=conc MML=32768 SEQS=4 --
has "conc with the settings for long prompts (the same KV cache): the same graphs" "$OUT" "$COARSE"
run MODE=conc MML=327680 SEQS=1 KVM=3600000000 --
hasnot "conc with a larger KV cache (one request of 320k tokens): vLLM's own graphs" "$OUT" "--compilation-config"
run MODE=conc KVM=1G --
hasnot "  a KVM that is not a count of bytes: vLLM's own graphs" "$OUT" "--compilation-config"
run MODE=conc HOST_KV=11 --
has "MODE=conc with HOST_KV: the graphs up to 256" "$OUT" "$SMALL"
one "  that list alone"
run MODE=conc -- --max-num-seqs 32
has "an argument for vllm serve comes behind conc's graphs" "$OUT" "896,1024]} --max-num-seqs 32"
# MODE=conc keeps 3% of the KV cache's pages free when it admits a request, so that the running requests can grow
# without one of them being preempted. The single-user modes and the host tier are as they were.
run MODE=conc --
has "MODE=conc: 3% of the pages stay free at admission" "$OUT" "--kv-cache-memory 2600000000 --watermark 0.03 "
run MODE=conc MML=16384 SEQS=13 --
has "  with the settings for long prompts too" "$OUT" " --watermark 0.03 "
run MODE=conc -- --watermark 0
has "  and vllm serve takes another value behind it" "$OUT" "896,1024]} --watermark 0"
run MODE=mtp --
hasnot "MODE=mtp: no watermark" "$OUT" "--watermark"
run MODE=dflash --
hasnot "MODE=dflash: no watermark" "$OUT" "--watermark"
run MODE=conc HOST_KV=11 --
hasnot "MODE=conc with HOST_KV: no watermark" "$OUT" "--watermark"
# MODE=conc reads the prompts that arrive while requests decode in every fourth step (the scheduler's rule for a
# prompt in chunks is prefill-interval-chunks). The single-user modes and the host tier read them as they come.
run MODE=conc --
has "MODE=conc: new prompts in every fourth step" "$OUT" " --watermark 0.03 --prefill-schedule-interval 4 "
run MODE=conc MML=16384 SEQS=13 --
has "  with the settings for long prompts too" "$OUT" " --prefill-schedule-interval 4 "
run MODE=conc -- --prefill-schedule-interval 1
has "  and vllm serve takes another value behind it" "$OUT" "896,1024]} --prefill-schedule-interval 1"
for m in "MODE=mtp" "MODE=dflash" "MODE=conc HOST_KV=11" "MODE=mtp HOST_KV=6"; do
  run $m --
  hasnot "$m: no prefill interval" "$OUT" "--prefill-schedule-interval"
done
run MODE=mtp HOST_KV=6 --
has "MODE=mtp with HOST_KV: the graphs up to 256 (its chunk is 4096, its card nearly full)" "$OUT" "$SMALL"
one "  that list alone"
run MODE=mtp -- --max-num-batched-tokens 512
has "an argument for vllm serve comes behind the graphs (vLLM drops the sizes above the chunk it names)" "$OUT" "768,1024]} --max-num-batched-tokens 512"

# HOST_CHATS: the chats of a HOST_KV pool that left the card stay ready in host memory. The tier's connector and
# the CPU offloading connector with a pool per KV cache group go into one MultiConnector, sized by the tokens a
# GiB of the pool holds at most and two GDN states a chat, and prefix caching is on
chats() {  # the argument serve.sh adds for a pool of $1 GiB and $2 chats
  printf '%s' "--kv-transfer-config {\"kv_connector\":\"MultiConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"connectors\":[{\"kv_connector\":\"HiSparseConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"host_pool_gib\":$1}},{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"spec_name\":\"PerGroupCPUOffloadingSpec\",\"index_tokens\":$(( $1 * 104857 )),\"window_states\":$(( 2 * $2 ))}}]}}"
}
run MODE=mtp HOST_KV=6 HOST_CHATS=4 --
check "MODE=mtp HOST_KV=6 HOST_CHATS=4: exit 0" 0 $RC
has "  both connectors in one, the index of 629,142 tokens and 8 GDN states" "$OUT" "$(chats 6 4) "
has "  prefix caching on, behind the common line's off" "$OUT" "--no-enable-prefix-caching --no-enable-extensible-kv-cache --async-scheduling"
has "  prefix caching on" "$OUT" " --enable-prefix-caching --kv-transfer-config"
hasnot "  the tier's connector is not given a second time" "$OUT" "$(connector 6)"
WITH=$OUT
run MODE=mtp HOST_KV=6 --
has "  without it: the tier's connector alone" "$OUT" "$(connector 6) "
hasnot "  and no prefix caching" "$OUT" " --enable-prefix-caching"
check "  nothing else on the line differs" "$OUT" "$(printf '%s' "$WITH" | sed -e "s|--enable-prefix-caching ||" -e "s|$(chats 6 4 | sed 's/[][\\.*^$|]/\\&/g')|$(connector 6 | sed 's/[&|\\]/\\&/g')|")"
run MODE=mtp HOST_KV=6 HOST_CHATS=0 --
check "  HOST_CHATS=0 is the line without it" "$OUT" "$(run MODE=mtp HOST_KV=6 --; printf '%s' "$OUT")"
run HOST_KV=11 HOST_CHATS=2 --
check "MODE=conc HOST_KV=11 HOST_CHATS=2: exit 2 (its int8 GDN state has no prefix caching)" 2 $RC
has "  with a message that names the mode that takes it" "$OUT" "HOST_CHATS needs prefix caching, which MODE=conc does not have: MODE=mtp takes it"
hasnot "  and no server" "$OUT" "argv:"
run MODE=conc HOST_KV=11 HOST_CHATS=0 --
check "  MODE=conc with HOST_CHATS=0: exit 0" 0 $RC
run MODE=mtp HOST_CHATS=4 --
check "HOST_CHATS without HOST_KV: exit 2" 2 $RC
has "  and says what it needs" "$OUT" "set HOST_KV too"
for bad in x 1.5 -1; do
  run MODE=mtp HOST_KV=6 HOST_CHATS="$bad" --
  check "HOST_CHATS=$bad: exit 2" 2 $RC
done
run MODE=mtp HOST_KV=6 HOST_CHATS= --
hasnot "an empty HOST_CHATS is off" "$OUT" "MultiConnector"
run MODE=mtp HOST_KV=6 HOST_CHATS=08 --
has "HOST_CHATS=08 is 8 chats" "$OUT" "\"window_states\":16}"
# the low-memory check counts what the chats' pools pin: 42 GiB, the pool, and here 2 more
printf 'MemAvailable: %d kB\n' $(( 49 * 1048576 )) > "$T/meminfo49"
printf 'MemAvailable: %d kB\n' $(( 50 * 1048576 )) > "$T/meminfo50"
run MODE=mtp HOST_KV=6 HOST_CHATS=4 LOW_RAM= HQ_MEMINFO="$T/meminfo49" HQ_CGROUP="$T/nocgroup" --
has "49 GiB free with HOST_KV=6 HOST_CHATS=4 (50 needed): the n-gram table from the disk" "$OUT" "needs 50"
run MODE=mtp HOST_KV=6 HOST_CHATS=4 LOW_RAM= HQ_MEMINFO="$T/meminfo50" HQ_CGROUP="$T/nocgroup" --
hasnot "  50 GiB free: in memory" "$OUT" "read from the"
run MODE=mtp HOST_KV=6 LOW_RAM= HQ_MEMINFO="$T/meminfo49" HQ_CGROUP="$T/nocgroup" --
hasnot "  49 GiB free without the chats (48 needed): in memory" "$OUT" "read from the"

# The launcher leaves PyTorch's allocator alone (on the 3090 expandable segments brought 0.04 GB at the defaults,
# cost 0.08 GB with the settings for long prompts and stopped the 163,840-token server at its first request); a
# value of the environment reaches the server
has "conc: no allocator setting" "$PLAIN" "alloc=unset"
run MODE=mtp --
has "MODE=mtp: no allocator setting" "$OUT" "alloc=unset"
run MODE=mtp PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --
has "  one from the environment is kept" "$OUT" "alloc=expandable_segments:True"

echo "$N checks, $FAILS failed"
[ "$FAILS" = 0 ]
