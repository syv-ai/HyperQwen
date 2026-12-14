#!/usr/bin/env bash
# CPU test of where qwen4/serve.sh looks for the checkpoint and the drafter when MODEL and DRAFT are not given:
# models/ at the top of the checkout, the directories the README's `hf download` lines make. And of the draft rows
# it asks for: the drafter's K, or KCOPY for requests that repeat their text (spec-lookup). And of LOW_RAM, the
# n-gram table from the disk: by the knob, or by the memory the host or a container's limit has free. And of
# NO_CJK (head-block), of MODE=agent, the preset for one coding agent or chat app, and of VISION=1's arguments and
# that a checkpoint without a vision tower is refused. And of TOOL_STRICT: parameter only where the venv's xgrammar
# passes qwen3.8/xgrammar/check.py. serve.sh runs from a copy of the checkout's layout in a temporary directory and
# `vllm` is a stub that prints its arguments and what it was given of the environment, so this needs no GPU, model or
# network.
#
#   bash qwen4/bench/test_serve_defaults.sh
set -u
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
T=$(cd -- "$T" && pwd -P)   # the path serve.sh's own `pwd` gives (macOS: /var is a link)
mkdir -p "$T/bin" "$T/co/qwen4" "$T/other/ckpt" "$T/other/draft"
cp "$HERE/../serve.sh" "$T/co/qwen4/serve.sh"
printf '#!/usr/bin/env bash\necho "argv: $*"\necho "env: lookup=${HQ_SPEC_LOOKUP-none} block=${HQ_ATTN_BLOCK-none}"\necho "head: ${HQ_HEAD_BLOCK-none}"\n' > "$T/bin/vllm"
chmod +x "$T/bin/vllm"
# qwen3.8/xgrammar/check.py as a venv with the source build answers it; XG_FAIL=1: the released xgrammar
mkdir -p "$T/co/qwen3.8/xgrammar"
printf 'import os, sys\nsys.exit(1 if os.environ.get("XG_FAIL") == "1" else 0)\n' > "$T/co/qwen3.8/xgrammar/check.py"
CK=$T/co/models/Qwen4-35B-A3B-HyperQwen
DR=$T/co/models/Qwen4-35B-A3B-Dflash2
FAILS=0; N=0
# run [VAR=value ...]: OUT is what the stub printed (or serve.sh's message), RC the exit code
run() {
  OUT=$(cd "$T" && env -u MODE -u MODEL -u DRAFT -u HOST_KV -u HOST_CHATS -u MML -u SEQS -u KVM -u K -u ADAPT -u HQ_SPEC_ADAPT \
        -u LOOKUP -u KCOPY -u HQ_SPEC_LOOKUP -u HQ_ATTN_BLOCK -u NO_CJK -u HQ_HEAD_BLOCK \
        -u PYTORCH_CUDA_ALLOC_CONF -u PYTORCH_HIP_ALLOC_CONF -u PYTORCH_ALLOC_CONF -u HQ_MOE_MANAGED \
        -u HQ_W4 -u HQ_W4_SIDECAR -u VENV -u HQ_MEMINFO -u HQ_CGROUP -u TOOLS -u TOOL_STRICT -u XG_FAIL PATH="$T/bin:$PATH" WARMUP=0 LOW_RAM=0 "$@" \
        bash "$T/co/qwen4/serve.sh" 2>&1 < /dev/null)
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

# The draft rows of a step: the drafter's K, and KCOPY (63) for requests that repeat their text. The KV pages and
# the attention block are sized for the larger of the two.
rows() {  # what, the rows wanted, HQ_SPEC_LOOKUP wanted, the attention block wanted
  check "$1: exit 0" 0 $RC
  N=$((N + 1))   # the count ends there: 4 is not 48
  if printf '%s\n' "$OUT" | grep -q -E -e "\"num_speculative_tokens\":$2[,}]"; then echo "ok      $2 draft rows"
  else FAILS=$((FAILS + 1)); echo "FAIL    $2 draft rows: [$OUT]"; fi
  has "  HQ_SPEC_LOOKUP $3, attention block $4" "$OUT" "env: lookup=$3 block=$4"
}
run MODE=mtp;                    rows "MODE=mtp" 63 16:8:24 784
run MODE=mtp KCOPY=48;           rows "MODE=mtp KCOPY=48" 48 16:8:24 640
run MODE=mtp KCOPY=24;           rows "MODE=mtp KCOPY=24" 24 16:8:24 416
run MODE=mtp LOOKUP=0;           rows "MODE=mtp LOOKUP=0: the drafter's eight" 8 none 256
run MODE=mtp KCOPY=8;            rows "MODE=mtp KCOPY=8: no more rows than K, and MTP keeps its slots" 8 none 256
run MODE=mtp ADAPT=0;            rows "MODE=mtp ADAPT=0: K rows in every step" 2 none 192
run MODE=mtp K=4 LOOKUP=24;      rows "MODE=mtp K=4 LOOKUP=24" 63 24:4:24 784
run MODE=mtp HOST_KV=4;          rows "MODE=mtp HOST_KV=4: the tier's six drafts" 6 none 240
run MODE=mtp HOST_KV=4 K=8;      rows "MODE=mtp HOST_KV=4 K=8: the most" 8 none 256
run MODE=dflash;                 rows "MODE=dflash: the most rows" 63 16:7:24 864
run MODE=dflash KCOPY=48;        rows "MODE=dflash KCOPY=48" 48 16:7:24 704
run MODE=dflash KCOPY=7;         rows "MODE=dflash KCOPY=7: the text in the drafter's slots" 7 16:7:24 272
run MODE=dflash ADAPT=0;         rows "MODE=dflash ADAPT=0: the same" 7 16:7:24 272
run MODE=dflash LOOKUP=0;        rows "MODE=dflash LOOKUP=0" 7 none 272
run MODE=mtp HQ_ATTN_BLOCK=128;  rows "an HQ_ATTN_BLOCK that is given stays" 63 16:8:24 128
run;                             check "the default mode has no drafter: exit 0" 0 $RC
has "  and no lookup" "$OUT" "env: lookup=none block=112"
run MODE=mtp LOOKUP= KCOPY=;     rows "empty values are the defaults (a compose file passes them so)" 63 16:8:24 784
# KV=nvfp4: 320 bytes a token and layer instead of fp8's 544, so more tokens to the GDN pair's page
run MODE=mtp KV=nvfp4;           rows "MODE=mtp KV=nvfp4" 63 16:8:24 1344
has "  NVFP4 cache" "$OUT" "--kv-cache-dtype nvfp4 "
run MODE=mtp KV=nvfp4 ADAPT=0;   rows "MODE=mtp KV=nvfp4 ADAPT=0" 2 none 336
run KV=nvfp4;                    check "MODE=conc KV=nvfp4: exit 0" 0 $RC
has "  the int8 state's page at 320 bytes" "$OUT" "env: lookup=none block=176"
run;                             has "the default KV is fp8" "$OUT" "--kv-cache-dtype fp8 "
for bad in KV=int4 "KV=nvfp4 HOST_KV=4"; do
  run MODE=mtp $bad
  check "$bad: exit 2" 2 $RC
  hasnot "  and starts no server" "$OUT" "argv:"
done
for bad in KCOPY=64 KCOPY=x LOOKUP=-1 LOOKUP=1.5; do
  run MODE=mtp "$bad"
  check "MODE=mtp $bad: exit 2" 2 $RC
  hasnot "  and starts no server" "$OUT" "argv:"
done

# KCOPY's own value follows the KV cache (issue #542): a running request holds 17 pages whatever its length,
# 182 MB with 63 rows, and the rows are taken while KVM is 324,694,016 bytes per sequence or more. Below that a
# step keeps the drafter's count and the launcher says which KVM has the room. A KCOPY that is given is taken.
NOTE="[qwen4] SEQS="
run MODE=mtp SEQS=1;             rows "MODE=mtp SEQS=1" 63 16:8:24 784
run MODE=mtp;                    hasnot "the modes' own two sequences on 700 MB: no note" "$OUT" "$NOTE"
run MODE=mtp SEQS=3;             rows "MODE=mtp SEQS=3 on the mode's 700 MB: the drafter's eight" 8 none 256
has "  and the launcher says so" "$OUT" "$NOTE""3 on a KV cache of 700 MB: a step keeps to the drafter's 8 draft tokens"
has "  with the KVM that has the room" "$OUT" "KVM=974082048 or more"
run MODE=mtp SEQS=3 KVM=974082048;   rows "that KVM: 63 rows" 63 16:8:24 784
hasnot "  and no note" "$OUT" "$NOTE"
run MODE=mtp SEQS=3 KVM=974082047;   rows "one byte less: the drafter's eight" 8 none 256
run MODE=mtp K=4 SEQS=8 KVM=1400000000
rows "8 sequences on 1.4 GB (issue #542): the drafter's four" 4 none 208
has "  the note names them" "$OUT" "$NOTE""8 on a KV cache of 1400 MB: a step keeps to the drafter's 4 draft tokens"
has "  and the KVM for 63 rows" "$OUT" "KVM=2597552128 or more"
run MODE=mtp K=4 SEQS=8 KVM=1400000000 KCOPY=63
rows "a KCOPY that is given is taken" 63 16:4:24 784
hasnot "  without a note" "$OUT" "$NOTE"
run MODE=mtp K=4 SEQS=8 KVM=1400000000 KCOPY=24;   rows "KCOPY=24 likewise" 24 16:4:24 416
run MODE=mtp SEQS=8 KVM=1400000000 KCOPY=;         rows "an empty KCOPY is the launcher's own" 8 none 256
run MODE=mtp KVM=350000000;      rows "half the mode's KV cache for its two sequences" 8 none 256
run MODE=mtp MML=32768 SEQS=4 KVM=1600000000
rows "the setting for long requests keeps its 63 rows" 63 16:8:24 784
hasnot "  without a note" "$OUT" "$NOTE"
run MODE=mtp SEQS=08 KVM=0700000000
rows "numbers with a leading zero" 8 none 256
run MODE=mtp SEQS=8 LOOKUP=0;    rows "LOOKUP=0 with 8 sequences" 8 none 256
hasnot "  has nothing to say" "$OUT" "$NOTE"
run MODE=mtp SEQS=8 ADAPT=0;     rows "ADAPT=0 with 8 sequences" 2 none 192
hasnot "  has nothing to say" "$OUT" "$NOTE"
run MODE=mtp HOST_KV=4;          hasnot "the host tier keeps its drafts without a note" "$OUT" "$NOTE"
run MODE=dflash SEQS=8;          rows "MODE=dflash SEQS=8: the text in the drafter's seven slots" 7 16:7:24 272
has "  and the note" "$OUT" "$NOTE""8 on a KV cache of 700 MB: a step keeps to the drafter's 7 draft tokens"
run MODE=dflash MML=32768 KVM=1500000000;   rows "MODE=dflash for long requests keeps its 63 rows" 63 16:7:24 864
run SEQS=96;                     hasnot "MODE=conc has no draft rows and no note" "$OUT" "$NOTE"
run MODE=mtp SEQS=x;             hasnot "a SEQS that is no number is left to vllm serve" "$OUT" "$NOTE"
has "  which gets it" "$OUT" "--max-num-seqs x"

# LOW_RAM: the n-gram table in host memory, or read from the disk. The runs above pass LOW_RAM=0, so that they do
# not depend on the machine; here the host's free memory is a file and its cgroup a directory.
DISK=--engram-config.disk_offload=true
G=1073741824
mem() {  # GiB available [, the cgroup v2 limit ("max" or bytes), what it has in use, how much of that is page cache]
  printf 'MemTotal:       %d kB\nMemFree:         1000 kB\nMemAvailable:   %d kB\n' $(( ($1 + 4) * 1048576 )) $(( $1 * 1048576 )) > "$T/meminfo"
  rm -rf "$T/cg"; mkdir -p "$T/cg"
  [ $# -lt 2 ] || { echo "$2" > "$T/cg/memory.max"; echo "${3:-0}" > "$T/cg/memory.current"; }
  [ $# -lt 4 ] || printf 'anon 1000\nfile %d\ninactive_file %d\nactive_file %d\nshmem 0\n' "$4" $(( $4 / 4 )) $(( $4 - $4 / 4 )) > "$T/cg/memory.stat"
}
auto() { run LOW_RAM=auto HQ_MEMINFO="$T/meminfo" HQ_CGROUP="$T/cg" "$@"; }
run MODE=mtp
hasnot "LOW_RAM=0: the table stays in host memory" "$OUT" "$DISK"
run MODE=mtp LOW_RAM=1
check "LOW_RAM=1: exit 0" 0 $RC
has "  the table is read from the disk" "$OUT" " $DISK "
hasnot "  without a word about it" "$OUT" "[qwen4]"
run MODE=conc LOW_RAM=1
has "  in MODE=conc too" "$OUT" " $DISK "
mem 90; auto MODE=mtp
check "90 GiB free: exit 0" 0 $RC
hasnot "  the table stays in host memory" "$OUT" "$DISK"
hasnot "  without a word about it" "$OUT" "[qwen4]"
mem 42; auto MODE=mtp
hasnot "42 GiB free: still in host memory" "$OUT" "$DISK"
mem 41; auto MODE=mtp
check "41 GiB free: exit 0" 0 $RC
has "  the table is read from the disk" "$OUT" " $DISK "
has "  and the launcher says so, with both numbers" "$OUT" "[qwen4] 41 GiB of host memory free, and the n-gram table in memory needs 42"
has "  and how to keep it in memory" "$OUT" "LOW_RAM=0"
# Opting into smaller pinned allocations keeps the table in memory with 31 GiB available.
printf '%s\n' 'echo "allocator=${PYTORCH_ALLOC_CONF-unset}"' >> "$T/bin/vllm"
pin=pinned_max_round_threshold_mb:512
mem 31; auto MODE=conc PYTORCH_ALLOC_CONF="$pin"
check "smaller pinned allocations at the threshold: exit 0" 0 $RC
hasnot "31 GiB free with the pinned threshold: in host memory" "$OUT" "$DISK"
has "  keeps the allocator setting" "$OUT" "allocator=$pin"
mem 30; auto MODE=conc PYTORCH_ALLOC_CONF="$pin"
has "30 GiB free with the pinned threshold: from the disk" "$OUT" " $DISK "
has "  reports the smaller budget" "$OUT" "needs 31"
mem 120 $((32 * G)) $((G / 2))
auto MODE=conc PYTORCH_ALLOC_CONF="expandable_segments:True,$pin"
hasnot "32 GiB cgroup with half a GiB in use and other allocator settings: in host memory" "$OUT" "$DISK"
has "  preserves all settings" "$OUT" "allocator=expandable_segments:True,$pin"
auto MODE=conc PYTORCH_ALLOC_CONF="$pin" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
has "the CUDA allocator variable takes precedence" "$OUT" " $DISK "
auto MODE=conc PYTORCH_ALLOC_CONF="$pin" PYTORCH_HIP_ALLOC_CONF=
has "an empty legacy allocator variable also takes precedence" "$OUT" " $DISK "
auto MODE=conc PYTORCH_ALLOC_CONF="$pin" HOST_KV=1
has "a host KV pool keeps its original budget" "$OUT" "needs 43"
auto MODE=conc PYTORCH_ALLOC_CONF="$pin" LOW_RAM=1
has "an explicit disk request wins" "$OUT" " $DISK "
for other in "pinned_max_round_threshold_mb:51200" "$pin,pinned_max_round_threshold_mb:65536" "other_$pin"; do
  auto MODE=conc PYTORCH_ALLOC_CONF="$other"
  has "no lower estimate for $other" "$OUT" "needs 42"
done
# Managed NVFP4 experts keep another 16.9 GiB on the host, shared across the TP ranks.
for free in 40 42 48 56 58; do
  mem "$free"; auto MODE=mtp HQ_MOE_MANAGED=1
  has "$free GiB free with managed experts: from the disk" "$OUT" " $DISK "
  has "  counts the host copy once" "$OUT" "needs 59"
done
mem 59; auto MODE=mtp HQ_MOE_MANAGED=1
check "managed experts at the threshold" 0 $RC
hasnot "59 GiB free with managed experts: in host memory" "$OUT" "$DISK"
auto MODE=mtp HQ_MOE_MANAGED=1 LOW_RAM=1
has "explicit disk with managed experts" "$OUT" " $DISK "
mem 120 $((48 * G)) $((G / 2))
auto MODE=conc PYTORCH_ALLOC_CONF="$pin" HQ_MOE_MANAGED=1
has "47 GiB in a cgroup with smaller pinned allocations and managed experts" "$OUT" "needs 48"
auto MODE=conc HQ_MOE_MANAGED=1 LOW_RAM=0
hasnot "explicit RAM with managed experts" "$OUT" "$DISK"
mem 48; auto MODE=conc PYTORCH_ALLOC_CONF="$pin" HQ_MOE_MANAGED=1
check "smaller pinned allocations with managed experts at the threshold" 0 $RC
hasnot "48 GiB then keeps the table in memory" "$OUT" "$DISK"
auto MODE=mtp HQ_MOE_MANAGED=1 HOST_KV=6 HOST_CHATS=4 PYTORCH_ALLOC_CONF="$pin"
has "managed experts, host KV and chats count together" "$OUT" "needs 67"
mem 14; auto MODE=conc
has "14 GiB free, MODE=conc: from the disk" "$OUT" " $DISK "
mem 50; auto MODE=conc HOST_KV=11
has "50 GiB free with HOST_KV=11 (42 and 11 needed): from the disk" "$OUT" " $DISK "
has "  the need it names counts the pool" "$OUT" "needs 53"
mem 53; auto MODE=conc HOST_KV=11
hasnot "53 GiB free with HOST_KV=11: in host memory" "$OUT" "$DISK"
mem 120 max; auto MODE=mtp
hasnot "a cgroup without a limit: the host's memory counts" "$OUT" "$DISK"
mem 120 $(( 36 * 1073741824 )); auto MODE=mtp
has "a container limited to 36 GiB on a 120 GiB host: from the disk" "$OUT" " $DISK "
has "  the limit is what it names" "$OUT" "[qwen4] 36 GiB of host memory free"
mem 120 $(( 64 * 1073741824 )) $(( 30 * 1073741824 )); auto MODE=mtp
has "a 64 GiB limit with 30 GiB in use: from the disk" "$OUT" "[qwen4] 34 GiB of host memory free"
mem 120 $(( 64 * 1073741824 )) $(( 2 * 1073741824 )); auto MODE=mtp
hasnot "a 64 GiB limit with 2 GiB in use: in host memory" "$OUT" "$DISK"
mem 20 $(( 64 * 1073741824 )); auto MODE=mtp
has "a 64 GiB limit on a host with 20 GiB free: the smaller one counts" "$OUT" "[qwen4] 20 GiB of host memory free"
mem 120 $(( 64 * G )) $(( 64 * G )) $(( 50 * G )); auto MODE=mtp
hasnot "a 64 GiB limit, full, 50 GiB of it page cache: in host memory" "$OUT" "$DISK"
mem 120 $(( 64 * G )) $(( 64 * G )) $(( 30 * G )); auto MODE=mtp
has "a 64 GiB limit, full, 30 GiB of it page cache: from the disk" "$OUT" "[qwen4] 30 GiB of host memory free"
mem 120 $(( 64 * G )) $(( 10 * G )) $(( 30 * G )); auto MODE=mtp
hasnot "page cache above what is in use (a stale counter): no less than nothing in use" "$OUT" "$DISK"
# cgroup v1: its files, and 2^63 rounded to pages for "no limit"
mem 120; mkdir -p "$T/cg/memory"; echo 9223372036854771712 > "$T/cg/memory/memory.limit_in_bytes"
echo 1000000 > "$T/cg/memory/memory.usage_in_bytes"; auto MODE=mtp
hasnot "cgroup v1 without a limit: in host memory" "$OUT" "$DISK"
echo $(( 32 * 1073741824 )) > "$T/cg/memory/memory.limit_in_bytes"; auto MODE=mtp
has "cgroup v1 limited to 32 GiB: from the disk" "$OUT" " $DISK "
echo $(( 64 * G )) > "$T/cg/memory/memory.limit_in_bytes"; echo $(( 60 * G )) > "$T/cg/memory/memory.usage_in_bytes"
printf 'cache 1\ninactive_file 5\nactive_file 5\ntotal_inactive_file %d\ntotal_active_file %d\n' $(( 20 * G )) $(( 25 * G )) > "$T/cg/memory/memory.stat"
auto MODE=mtp
hasnot "cgroup v1, 64 GiB limit, 60 in use, 45 of it page cache (the hierarchy's counters): in host memory" "$OUT" "$DISK"
printf 'cache 1\ninactive_file %d\nactive_file %d\n' $(( 10 * G )) $(( 5 * G )) > "$T/cg/memory/memory.stat"; auto MODE=mtp
has "  with 15 GiB of page cache: from the disk" "$OUT" "[qwen4] 19 GiB of host memory free"
run MODE=mtp LOW_RAM=auto HQ_MEMINFO="$T/none" HQ_CGROUP="$T/none"
check "where the memory cannot be read: exit 0" 0 $RC
hasnot "  the table stays in host memory" "$OUT" "$DISK"
mem 14; auto MODE=mtp LOW_RAM=0
hasnot "LOW_RAM=0 on a host with 14 GiB free: in host memory, as asked" "$OUT" "$DISK"
mem 14; run MODE=mtp LOW_RAM= HQ_MEMINFO="$T/meminfo" HQ_CGROUP="$T/cg"
has "an empty LOW_RAM is the default (a compose file passes it so): by the host's memory" "$OUT" " $DISK "
for bad in LOW_RAM=2 LOW_RAM=yes LOW_RAM=disk; do
  run MODE=mtp "$bad"
  check "$bad: exit 2" 2 $RC
  hasnot "  and starts no server" "$OUT" "argv:"
done

# NO_CJK=1: the checkpoint's tokenizer vocabulary goes to the head as HQ_HEAD_BLOCK
run MODE=mtp;                    has "without NO_CJK the head is whole" "$OUT" "head: none"
run MODE=mtp NO_CJK=;            has "  with an empty one too" "$OUT" "head: none"
run MODE=mtp NO_CJK=0;           has "  and with 0" "$OUT" "head: none"
run MODE=mtp NO_CJK=1
check "NO_CJK=1 and a checkpoint without tiktoken.model: exit 2" 2 $RC
has "  names the file" "$OUT" "no tiktoken.model"
hasnot "  and starts no server" "$OUT" "argv:"
: > "$CK/tiktoken.model"
for mode in conc mtp dflash agent; do
  run MODE=$mode NO_CJK=1
  check "MODE=$mode NO_CJK=1: exit 0" 0 $RC
  has "  the head gets the checkpoint's vocabulary" "$OUT" "head: $CK/tiktoken.model"
done
run MODE=mtp NO_CJK=yes
check "NO_CJK=yes: exit 2" 2 $RC
hasnot "  and starts no server" "$OUT" "argv:"

# MODE=agent: MODE=mtp for one coding agent or chat app: 98,304 tokens a request, one at a time, prefix caching on
# behind the launcher's off. What is given in front is taken as it is, and HOST_KV brings its own context.
PC="--enable-prefix-caching"
run MODE=agent;                  rows "MODE=agent: the MTP head's drafts and the lookup's rows" 63 16:8:24 784
has "  98,304 tokens a request, one at a time, 2.2 GB of KV cache" "$OUT" "--max-model-len 98304 --max-num-seqs 1 --kv-cache-memory 2200000000 "
has "  1024-token chunks, as with any larger KV cache" "$OUT" "--max-num-batched-tokens 1024 "
case "$OUT" in *"--no-enable-prefix-caching "*" $PC"*) on=after ;; *) on=no ;; esac
check "  prefix caching on, behind the common line's off" after $on
run MODE=agent MML=65536 SEQS=2 KVM=1900000000
has "MODE=agent with MML, SEQS and KVM in front: taken as they are" "$OUT" "--max-model-len 65536 --max-num-seqs 2 --kv-cache-memory 1900000000 "
run MODE=agent HOST_KV=6
check "MODE=agent HOST_KV=6: exit 0" 0 $RC
has "  the context is the host tier's" "$OUT" "--max-model-len 524288 --max-num-seqs 1 "
has "  with prefix caching" "$OUT" " $PC"
run MODE=mtp;                    hasnot "MODE=mtp itself keeps prefix caching off" "$OUT" " $PC"
run MODE=agents
check "MODE=agents: exit 2" 2 $RC
has "  the message names the four" "$OUT" "MODE must be conc, mtp, dflash or agent"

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
  has "  the message names the script that adds it" "$OUT" "qwen4/scripts/add_vision.py adds it"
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
has "  the default mode, conc: 48 requests of up to 4,096 tokens, 1.6 GB" "$OUT" "--max-model-len 4096 --max-num-seqs 48 --kv-cache-memory 1600000000 "
vis VISION=1 MODE=mtp
has "VISION=1 MODE=mtp keeps its KV cache" "$OUT" "--max-num-seqs 2 --kv-cache-memory 700000000 "
vis VISION=1 MODE=dflash
has "VISION=1 MODE=dflash: says the drafter does not fit next to the tower on 24 GB" "$OUT" "the drafter does not fit next to the tower"
has "  and starts as asked" "$OUT" "--max-num-seqs 2 --kv-cache-memory 700000000 "
vis VISION=1 MODE=conc
has "VISION=1 MODE=conc: 48 requests of up to 4,096 tokens, 1.6 GB" "$OUT" "--max-model-len 4096 --max-num-seqs 48 --kv-cache-memory 1600000000 "
vis VISION=1 MODE=agent
has "VISION=1 MODE=agent: 32,768 tokens, 1.0 GB" "$OUT" "--max-model-len 32768 --max-num-seqs 1 --kv-cache-memory 1000000000 "
has "  with prefix caching" "$OUT" " --enable-prefix-caching"
vis MODE=agent -- --no-language-model-only
has "MODE=agent --no-language-model-only takes the same Vision defaults" "$OUT" "--max-model-len 32768 --max-num-seqs 1 --kv-cache-memory 1000000000 "
has "  with prefix caching" "$OUT" " --enable-prefix-caching"
vis MODE=agent MML=16384 SEQS=2 KVM=900000000 -- --no-language-model-only
has "  explicit context, sequences and KV are kept" "$OUT" "--max-model-len 16384 --max-num-seqs 2 --kv-cache-memory 900000000 "
vis VISION=1 MODE=conc SEQS=32 KVM=1000000000
has "  SEQS and KVM in front are taken" "$OUT" "--max-num-seqs 32 --kv-cache-memory 1000000000 "
vis MODE=dflash
has "MODE=dflash without VISION keeps its own" "$OUT" "--max-num-seqs 2 --kv-cache-memory 700000000 "
vis VISION=1 VISION_IMAGES=22 VISION_MAX_PIXELS=2182400
has "VISION_IMAGES caps the images" "$OUT" '--limit-mm-per-prompt {"image":22,"video":0}'
has "  VISION_MAX_PIXELS the size" "$OUT" '"longest_edge":2182400'
for k in VISION_IMAGES=0 VISION_IMAGES=01 VISION_IMAGES=x VISION_MAX_PIXELS=1000 VISION_MAX_PIXELS=02097152; do
  vis VISION=1 $k
  check "$k: exit 2" 2 $RC
done

# TOOL_STRICT: parameter only where the venv's xgrammar has qwen3.8/xgrammar/'s fixes
run MODE=mtp
has "TOOL_STRICT unset, xgrammar passes check.py: parameter" "$OUT" "--tool-call-parser qwen4 --tool-strict-level parameter "
hasnot "  and no note" "$OUT" "[qwen4] tools"
run MODE=mtp XG_FAIL=1
check "xgrammar fails check.py: exit 0" 0 $RC
hasnot "  vLLM's default strict level" "$OUT" "--tool-strict-level"
has "  says why and how to build it" "$OUT" "PY=\$VENV/bin/python bash qwen3.8/xgrammar/install.sh"
mv "$T/co/qwen3.8/xgrammar/check.py" "$T/check.py.bak"
run MODE=mtp
hasnot "no qwen3.8/xgrammar/check.py: vLLM's default" "$OUT" "--tool-strict-level"
has "  with the note" "$OUT" "[qwen4] tools"
mv "$T/check.py.bak" "$T/co/qwen3.8/xgrammar/check.py"
for v in auto parameter; do
  run MODE=mtp XG_FAIL=1 TOOL_STRICT=$v
  has "TOOL_STRICT=$v is taken as it is, whatever check.py says" "$OUT" "--tool-strict-level $v "
  hasnot "  and no note" "$OUT" "[qwen4] tools"
done
run MODE=mtp TOOLS=0 XG_FAIL=1
hasnot "TOOLS=0: no tool flags" "$OUT" "--tool-call-parser"
hasnot "  and no note" "$OUT" "[qwen4] tools"

echo "$N checks, $FAILS failed"
[ "$FAILS" = 0 ]
