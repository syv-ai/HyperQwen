#!/usr/bin/env bash
# Serve Qwen4-35B-A3B on one 24 GB SM86 card with the measured recipe (qwen4/README.md).
#
#   MODE=conc   bash qwen4/serve.sh   # throughput: 96 seqs x 2k context, no spec
#   MODE=mtp    bash qwen4/serve.sh   # single stream: MTP head, 1 to 8 draft tokens a step
#   MODE=dflash bash qwen4/serve.sh   # single stream, code and structured text: DFlash2, 1 to 7
#   MODE=agent  bash qwen4/serve.sh   # one coding agent or chat app: MODE=mtp, 98k tokens, prefix caching
#
# MODEL is a converted checkpoint's directory, and DRAFT (MODE=dflash) the DFlash2 drafter's. Without them it is
# models/Qwen4-35B-A3B-HyperQwen and models/Qwen4-35B-A3B-Dflash2 at the top of the checkout, where the README's
# `hf download` lines put the published ones. The published checkpoint (syvai/Qwen4-35B-A3B-HyperQwen) and a
# conversion with `--mtp quant` serve every mode; a conversion without the MTP layer serves conc and dflash.
#
# Knobs: PORT (8000), K (the most draft tokens of a step: 8 in mtp, 7 in dflash), ADAPT (what one more draft token
# costs relative to a step without drafts: 0.15 in mtp, 0.065 in dflash; 0 drafts K tokens in every step, and K is
# then 2 in mtp), LOOKUP (16: the tokens of its own text a request has to repeat before its steps draft that text;
# 0: off), KCOPY (the most draft tokens of such a step: 63 while the KV cache has room for SEQS requests' states
# at that size, else K; K or less: never more than K), KV (fp8; nvfp4), KVM (KV cache bytes), SEQS, MML (max model
# len), VENV (activate it), DRAFT (dflash: the drafter's directory), VISION (0; 1: images, with VISION_MAX_PIXELS and
# VISION_IMAGES), TOOLS (1: tool calling; TOOL_PARSER, qwen4; TOOL_STRICT, parameter where the venv's xgrammar passes
# qwen3.8/xgrammar/check.py, else vLLM's own), WARMUP (1: compile the first-use kernels right after boot),
# MOE_BACKEND (marlin), HQ_MOE_SHARE (17:0.9; 0: no expert sharing between the requests of a step), HOST_KV (GiB of
# host memory for the attention K/V of long contexts: 11 holds the model's 1M tokens, docs/long-contexts.md),
# HOST_CHATS (with HOST_KV: how many chats that left the card stay ready in host memory, and prefix caching on),
# HQ_UNIQUE_ITEMS (0; 1: a json_schema with uniqueItems is served, not enforced), LOW_RAM (1: the model's n-gram
# table is read from the disk, 0: in host memory, unset: by the free memory and the host allocations below),
# NO_CJK (0; 1: the model cannot write Chinese, Japanese or Korean); extra arguments go to `vllm serve`.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
MODE=${MODE:-conc}
TOP=$(cd -- "$HERE/.." && pwd)
if [ -z "${MODEL:-}" ]; then
  MODEL=$TOP/models/Qwen4-35B-A3B-HyperQwen
  [ -f "$MODEL/config.json" ] || {
    echo "no checkpoint in $MODEL: give MODEL=<converted checkpoint dir>, or fetch the published one:" >&2
    echo "  hf download syvai/Qwen4-35B-A3B-HyperQwen --local-dir $MODEL" >&2; exit 2; }
fi
[ -n "${VENV:-}" ] && source "$VENV/bin/activate"
# host-kv: with HOST_KV=<GiB> the attention K/V of a context is kept in that much pinned host memory (vLLM's
# HiSparse tier, 10,240 bytes a token); the card keeps the selection index, the pages being written and the rows
# a step reads. For contexts past what fits on the card next to the weights (320k tokens).
HOST_KV=${HOST_KV:-0}
case "$HOST_KV" in
  ''|*[!0-9]*) echo "HOST_KV=$HOST_KV: whole GiB of host memory for the KV cache (0: off)" >&2; exit 2 ;;
esac
HOST_KV=$((10#$HOST_KV))
# Resolve both ways of enabling images before MODE=agent sets its context and KV budget.
case "${VISION:-0}" in 0|1) ;; *) echo "VISION=$VISION: 1 = images, 0 = text only" >&2; exit 2 ;; esac
vision=${VISION:-0}
for a in "$@"; do [ "$a" != --no-language-model-only ] || vision=1; done
# MODE=agent: one coding agent or chat app (Hermes, Cline, Open WebUI). Such a client sends its tools and the whole
# conversation with every request and asks for tens of thousands of tokens of context, where the modes ship with
# 4,096 for speed. It is MODE=mtp with requests of up to 98,304 tokens, one at a time, and prefix caching, so that
# a turn reads only what is new (docs/serving.md has the 3090's numbers). With VISION=1 it is 32,768 tokens: the
# tower's room comes out of the KV cache. MML, SEQS and KVM in front are taken as they are; with HOST_KV the context
# is the host tier's.
if [ "$MODE" = agent ]; then
  MODE=mtp
  if [ "$HOST_KV" -gt 0 ]; then :
  elif [ "$vision" = 1 ]; then MML=${MML:-32768}; SEQS=${SEQS:-1}; KVM=${KVM:-1000000000}
  else MML=${MML:-98304}; SEQS=${SEQS:-1}; KVM=${KVM:-2200000000}; fi
  set -- --enable-prefix-caching "$@"
fi
# host-chats: with prefix caching alone a chat's state stays on the card until the next long prompt is read, and
# a chat that comes back behind another one is read again (7 s for 40,000 tokens, 31 s for 150,000). With
# HOST_CHATS=<n> next to HOST_KV, the selection index of every token in the pool and two GDN states a chat stay
# in host memory too (vLLM's CPU offloading connector beside the tier, with a pool for each KV cache group), and
# a chat that comes back goes on after 0.3 s. It turns prefix caching on; HOST_KV is then the pool of all the
# chats together. In MODE=mtp.
HOST_CHATS=${HOST_CHATS:-0}
case "$HOST_CHATS" in
  ''|*[!0-9]*) echo "HOST_CHATS=$HOST_CHATS: how many chats stay ready in host memory (0: off)" >&2; exit 2 ;;
esac
HOST_CHATS=$((10#$HOST_CHATS))
[ "$HOST_CHATS" -eq 0 ] || [ "$HOST_KV" -gt 0 ] || {
  echo "HOST_CHATS keeps the chats of a HOST_KV pool ready: set HOST_KV too (qwen4/docs/long-contexts.md)" >&2; exit 2; }
# MODE=conc keeps the GDN state as int8, in a form prefix caching does not carry: vLLM would refuse the start
[ "$HOST_CHATS" -eq 0 ] || [ "$MODE" != conc ] || {
  echo "HOST_CHATS needs prefix caching, which MODE=conc does not have: MODE=mtp takes it, up to 524,288 tokens a chat (qwen4/docs/long-contexts.md)" >&2; exit 2; }
# what the chats' pools pin at most, in whole GiB (PyTorch rounds each pinned tensor up to a power of two)
chats_gib=0
[ "$HOST_CHATS" -eq 0 ] || chats_gib=$(( (HOST_KV * 15 + HOST_CHATS * 19 + 99) / 100 ))
# KV: the QSA layers' K/V cache. fp8: 1,088 bytes a token and layer with the indexer's keys; nvfp4, the format the
# model is trained for: 640 (qsa-nvfp4-sm86; docs/serving.md has what it costs). The host tier (HOST_KV) keeps fp8.
KV=${KV:-fp8}
case "$KV" in
  fp8) kvb=544 ;;
  nvfp4) kvb=320
    [ "$HOST_KV" = 0 ] || { echo "KV=nvfp4: HOST_KV keeps an fp8 KV cache" >&2; exit 2; } ;;
  *) echo "KV=$KV: fp8 or nvfp4" >&2; exit 2 ;;
esac

# low-ram: the engine keeps the model's n-gram table in pinned host memory, 32 GiB of it, so a server takes 37 GiB
# of the host and 49 with HOST_KV=11. LOW_RAM=1 reads the table from the checkpoint's files instead: 5 GiB of the
# host (6 in a first start, 16 with HOST_KV=11) and the same answers, about 10% slower with one stream and 15-20%
# with 96, and a long prompt is read a quarter to a third slower (docs/serving.md). LOW_RAM=0 keeps the table in
# memory. Unset, the disk is taken when the host has less memory free than the table in memory needs with the
# first start's compile, the managed experts, HOST_KV and what HOST_CHATS pins.
free_gib() {  # the host memory a server can have, in whole GiB; nothing where it cannot be read
  local a lim cur stat cache c=${HQ_CGROUP:-/sys/fs/cgroup}
  a=$(awk '$1 == "MemAvailable:" { print int($2 / 1048576) }' "${HQ_MEMINFO:-/proc/meminfo}" 2>/dev/null || true)
  # a container's limit: cgroup v2, then v1 (whose "no limit" is a number near 2^63). What the group has in use
  # counts without its page cache, which the kernel gives back: a container that has read a checkpoint stands at
  # its limit and has most of it free.
  if [ -r "$c/memory.max" ]; then
    lim=$(cat "$c/memory.max" 2>/dev/null || true); cur=$(cat "$c/memory.current" 2>/dev/null || true)
    stat=$c/memory.stat
  else
    lim=$(cat "$c/memory/memory.limit_in_bytes" 2>/dev/null || true)
    cur=$(cat "$c/memory/memory.usage_in_bytes" 2>/dev/null || true); stat=$c/memory/memory.stat
  fi
  case "$lim" in ''|*[!0-9]*|???????????????????*) echo "$a"; return 0 ;; esac   # "max", nothing, 19 digits or more
  case "$cur" in ''|*[!0-9]*) cur=0 ;; esac
  cache=$(awk '$1 == "inactive_file" || $1 == "active_file" { own += $2 }
               $1 == "total_inactive_file" || $1 == "total_active_file" { all += $2; tot = 1 }
               END { printf "%d", (tot ? all : own) / 1048576 }' "$stat" 2>/dev/null || true)
  case "$cache" in ''|*[!0-9]*) cache=0 ;; esac
  cur=$(( cur / 1048576 - cache )); [ "$cur" -ge 0 ] || cur=0
  lim=$(( (lim / 1048576 - cur) / 1024 )); [ "$lim" -ge 0 ] || lim=0
  if [ -z "$a" ] || [ "$lim" -lt "$a" ]; then a=$lim; fi
  echo "$a"
}
case "${LOW_RAM:-auto}" in
  0|1) ;;
  auto)
    LOW_RAM=0; have=$(free_gib); need=$(( 42 + HOST_KV + chats_gib ))
    # With the explicit 512 MiB rounding threshold, PyTorch pins about 19.1 GiB for the FP8 table
    # instead of 32 GiB. Allow 31 GiB including startup when there is no host KV pool.
    # Torch reads the first defined variable in this order, even when it is empty.
    alloc=${PYTORCH_CUDA_ALLOC_CONF-${PYTORCH_HIP_ALLOC_CONF-${PYTORCH_ALLOC_CONF-}}}
    if [[ $HOST_KV == 0 &&
          ,$alloc, == *,pinned_max_round_threshold_mb:512,* &&
          $alloc != *pinned_max_round_threshold_mb*pinned_max_round_threshold_mb* ]]; then
      need=31
    fi
    # The host keeps a copy of the routed NVFP4 experts, 16.9 GiB in total across TP ranks.
    if [[ ${HQ_MOE_MANAGED:-0} == 1 ]]; then need=$(( need + 17 )); fi
    if [ -n "$have" ] && [ "$have" -lt "$need" ]; then
      LOW_RAM=1
      echo "[qwen4] $have GiB of host memory free, and the n-gram table in memory needs $need: it is read from the" \
           "disk (LOW_RAM=1: the same answers, about 10% slower with one stream, 15-20% with 96). LOW_RAM=0 keeps it" \
           "in memory." >&2
    fi ;;
  *) echo "LOW_RAM=$LOW_RAM: 1 (the n-gram table from the disk), 0 (in host memory); unset: by the host's free memory" >&2
     exit 2 ;;
esac

# FlashInfer compiles its sampling module on the first boot with the nvcc of CUDA_HOME or CUDA_PATH, else the first
# one on PATH, and passes --compress-mode=size. An nvcc that predates the option stops the boot with "nvcc fatal :
# Unknown option" (Ubuntu's nvidia-cuda-toolkit 12.4, PR #499 WSL2 report). Then compile with the nvcc the torch
# wheel ships; the system toolkit still provides the libraries for the link.
if [ -z "${CUDA_HOME:-}${CUDA_PATH:-}" ] && command -v nvcc >/dev/null 2>&1; then
  case "$(nvcc --help 2>/dev/null || true)" in
    *--compress-mode*) ;;
    *)
      cu13=$(python3 -c 'import importlib.util as u, os
s = u.find_spec("nvidia")
print(next((p + "/cu13" for p in (s.submodule_search_locations if s else ()) if os.access(p + "/cu13/bin/nvcc", os.X_OK)), ""))' 2>/dev/null || true)
      if [ -n "$cu13" ]; then
        echo "[qwen4] $(command -v nvcc) predates --compress-mode: FlashInfer's ops compile with $cu13/bin/nvcc" >&2
        export CUDA_HOME=$cu13 PATH=$cu13/bin:$PATH
      fi ;;
  esac
fi

# conc: int8 GDN recurrent state (gdn-state-int8); speculative decoding needs the bf16 state
STATE8=0
[ "$MODE" = conc ] && STATE8=${HQ_GDN_STATE_INT8:-1}
export HQ_GDN_STATE_INT8=$STATE8
# KV layout and grouping (kv-grouping): GDN layers in pairs, attention blocks packed to the GDN pair's page
# (HQ_ATTN_BLOCK with KV=fp8: 112 tokens for the int8 state, 192 for bf16; in mtp and dflash it follows the draft
# count, see adapt below). The host tier reads token rows in BLNHC order and lays the groups out itself.
export VLLM_KV_CACHE_LAYOUT=$([ "$HOST_KV" -gt 0 ] && echo BLNHC || echo BLHNC) HQ_GDN_GROUP=${HQ_GDN_GROUP:-2}
# the QSA indexer's prefill workspace is not memory-profiled; the 512 MB default OOMs next to a full KV cache
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64
# int8 hyper-connection weights (hc-sm86) and the NVFP4 embedding in pinned host memory (embed-quant-host)
export HQ_HC_INT8=${HQ_HC_INT8:-1} HQ_EMBED_HOST=${HQ_EMBED_HOST:-1}
# 4-bit screen + exact rescore LM head for top-k sampling at <= 16 tokens (lm-head-screen); costs 0.5 GB, which
# MODE=mtp with HOST_KV leaves to the prefill of a long prompt (the sampling step is 0.2 ms longer without it)
screen=1; [ "$HOST_KV" -gt 0 ] && [ "$MODE" = mtp ] && screen=0
export HQ_LM_SCREEN=${HQ_LM_SCREEN:-$screen}
# head-block: Qwen4-35B-A3B now and then writes a single Chinese word into an answer in another language
# (QwenLM/Qwen4 issue 15). NO_CJK=1, for a server that never answers in Chinese, Japanese or Korean: the tokens
# of those scripts, 66,539 of the tokenizer's 248,044, get no probability at all (docs/serving.md)
case "${NO_CJK:-0}" in
  0) ;;
  1) [ -f "$MODEL/tiktoken.model" ] || { echo "NO_CJK=1: no tiktoken.model (the tokenizer's vocabulary) in $MODEL" >&2; exit 2; }
     export HQ_HEAD_BLOCK=$MODEL/tiktoken.model ;;
  *) echo "NO_CJK=$NO_CJK: 0 or 1" >&2; exit 2 ;;
esac
# prompt_logprobs: 128 rows of full-vocab logits at a time, not 1024 (0.5 GB), next to the screen (prompt-logprobs-chunk)
export HQ_PROMPT_LOGPROBS_CHUNK=${HQ_PROMPT_LOGPROBS_CHUNK:-128}
# moe-share, `requests:rho`: in a step with at least 17 requests a (token, expert) pair whose expert no other
# token of the batch uses moves to an expert the batch already reads, if the router gives that expert at least
# 0.9x the pair's probability. A request that runs alone, or with up to 15 others, is routed as without it.
# 0 = off: then a request's experts never depend on what it is batched with
export HQ_MOE_SHARE=${HQ_MOE_SHARE:-17:0.9}
# int4 GDN in/out projections (w4-gdn), when the GPTQ sidecar exists (qwen4/scripts/gptq_w4.py); frees 0.6 GB
W4_SIDECAR=${HQ_W4_SIDECAR:-$MODEL/w4_gptq.safetensors}
if [ -z "${HQ_W4+set}" ] && [ -f "$W4_SIDECAR" ]; then
  export HQ_W4='linear_attn\.(in_proj|out_proj)' HQ_W4_SIDECAR=$W4_SIDECAR
fi
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}

# --moe-backend marlin: what "auto" resolves to on SM86/SM89 and what the recipe was measured on. On SM120 "auto"
# picks FlashInfer's CUTLASS MoE and starts a long first-boot JIT build.
common=(--served-model-name qwen4 --trust-remote-code --reasoning-parser qwen4
        --host 127.0.0.1 --port "${PORT:-8000}" --kv-cache-dtype "$KV" --mamba-ssm-cache-dtype bfloat16
        --no-enable-prefix-caching --no-enable-extensible-kv-cache --async-scheduling
        --moe-backend "${MOE_BACKEND:-marlin}")
[ "$LOW_RAM" = 1 ] && common+=(--engram-config.disk_offload=true)
# Images (VISION=1): the bf16 vision tower (scripts/add_vision.py, or convert_q4.py --vision keep), about 0.9 GiB
# more of the card.
# Each image is scaled to at most VISION_MAX_PIXELS (2,097,152: about 2,000 tokens, qwen3.8's cap), which bounds the
# encoder peak vLLM reserves at boot (two images of it with HOST_KV's 4096-token chunks); a request takes up to vLLM's
# 999 images (VISION_IMAGES caps them).
# The tower is built whether or not the checkpoint has its weights, and a quantized model's loader does not report
# weights it never got: a checkpoint without them is refused. --no-language-model-only at the end counts as VISION=1.
if [ "$vision" = 1 ]; then
  case "${VISION_IMAGES:-1}" in ''|0*|*[!0-9]*) echo "VISION_IMAGES=$VISION_IMAGES: images a request, from 1 up" >&2; exit 2 ;; esac
  case "${VISION_MAX_PIXELS:-2097152}" in
    ''|0*|*[!0-9]*) echo "VISION_MAX_PIXELS=$VISION_MAX_PIXELS: pixels an image, a whole number" >&2; exit 2 ;;
    *) [ "${VISION_MAX_PIXELS:-2097152}" -ge 65536 ] ||
         { echo "VISION_MAX_PIXELS=$VISION_MAX_PIXELS: at least 65536, the processor's smallest image" >&2; exit 2; } ;;
  esac
  idx=$MODEL/model.safetensors.index.json
  [ -f "$idx" ] || { echo "VISION=1: no $idx to check the vision tower in" >&2; exit 2; }
  grep -q '"model\.visual\.' "$idx" ||
    { echo "VISION=1: $MODEL has no vision tower (qwen4/scripts/add_vision.py adds it, docs/serving.md)" >&2; exit 2; }
  # The tower's room comes out of the KV cache where the mode's own size leaves none (docs/serving.md has the 3090's
  # numbers): MODE=conc serves 48 requests of up to 4,096 tokens (an image is up to about 2,000 of them), MODE=agent
  # 32,768 tokens (above); MODE=mtp keeps its own. MML, SEQS and KVM in front are taken as they are.
  if [ -z "${KVM:-}" ] && [ "$HOST_KV" -eq 0 ] && [ "$MODE" = conc ]; then
    MML=${MML:-4096}; SEQS=${SEQS:-48}; KVM=1600000000
  fi
  if [ "$MODE" = dflash ]; then
    echo "VISION=1 MODE=dflash: on a 24 GB card the drafter does not fit next to the tower (out of memory while it" \
         "loads, whatever KVM is); MODE=mtp drafts on images too" >&2
  fi
  common+=(--mm-processor-kwargs "{\"size\":{\"shortest_edge\":65536,\"longest_edge\":${VISION_MAX_PIXELS:-2097152}}}"
           --limit-mm-per-prompt "{${VISION_IMAGES:+\"image\":$VISION_IMAGES,}\"video\":0}")
else
  common+=(--language-model-only)
fi
# Tool calling: the parser has to match the call format of the checkpoint's chat template. vLLM's default strict
# level, auto, holds a call to its tool's schema only when the tool says strict: true: a forced call (tool_choice
# required or named) to a tool without parameters gets invented arguments. parameter holds every call to its schema,
# as qwen3.8's launchers do, but on the released xgrammar such a call can run to max_tokens and a string with
# maxLength decodes at ~7 tok/s (qwen3.8/xgrammar/README.md): it is the default only where the venv has the build
# install.sh makes from qwen3.8/xgrammar/, which check.py (CPU, ~3 s) tells. A TOOL_STRICT that is given is taken.
if [ "${TOOLS:-1}" = 1 ]; then
  common+=(--enable-auto-tool-choice --tool-call-parser "${TOOL_PARSER:-qwen4}")
  strict=${TOOL_STRICT:-}
  if [ -z "$strict" ]; then
    if python3 "$HERE/../qwen3.8/xgrammar/check.py" >/dev/null 2>&1; then
      strict=parameter
    else
      echo "[qwen4] tools: vLLM's default strict level, a forced call to a tool without parameters can get invented" \
           "arguments. This venv's xgrammar fails qwen3.8/xgrammar/check.py, and parameter needs it:" \
           "PY=\$VENV/bin/python bash qwen3.8/xgrammar/install.sh builds it" >&2
    fi
  fi
  [ -z "$strict" ] || common+=(--tool-strict-level "$strict")
fi

# The kernels outside the CUDA graphs compile on first use: 18 s on the first request with an empty Triton cache,
# and again at the first greedy request and at 2 and 16 streams. scripts/warmup.py waits for /health in the
# background and sends a few short requests. Off while collecting calibration Hessians (HQ_HCOLLECT): the collector
# checks that it saw exactly the calibration client's tokens.
warm() {
  [ "${WARMUP:-1}" = 1 ] && [ -z "${HQ_HCOLLECT:-}" ] || return 0
  # $$ stays the server's pid: `exec vllm serve` below replaces this shell
  ( PORT="${PORT:-8000}" WARM_CHUNK=$nbt WARM_MML="${MML:-$mml}" python3 "$HERE/scripts/warmup.py" "$1" $$ & )
}
# mtp and dflash: how many tokens a step drafts follows how the request's last drafts were accepted (spec-adapt-k):
# few on prose, where the target keeps 1.3 of eight MTP drafts, up to K on code and copies, where it keeps 4.7.
# ADAPT is what one more draft token costs relative to a step without drafts; it becomes HQ_SPEC_ADAPT, whose
# r[:kmin[:alpha]] form it also takes (an HQ_SPEC_ADAPT of the environment is used when ADAPT is not given).
# ADAPT=0 drafts K tokens in every step.
#
# A request that repeats an earlier part of its own text (a file sent back with an edit, a quoted passage, a table
# with one column changed) drafts that text once LOOKUP of its tokens repeat (spec-lookup): such drafts cost a
# verify row each and nothing else. The scheduler follows every request's text and gives a step 24 or KCOPY draft
# rows while its requests are in a repeat that has been lasting, by how long their repeats have been running
# between two edits; behind an edit the text is found again near the place it had reached. In MODE=dflash the text
# also takes the drafter's own slots, since that drafter does not see further back than its window. The answer is
# the one the model gives without it: a draft is kept only where the target's own token is the same. With ADAPT on;
# the KV pages and the CUDA graphs are made for KCOPY rows (docs/spec-lookup.md has what that takes).
adapt() {  # ADAPT's default, K's default with it, K's default without it, attention layers in the KV cache
  ADAPT=${ADAPT:-${HQ_SPEC_ADAPT:-$1}}
  ADAPT=${ADAPT// /}
  case "${ADAPT%%:*}" in *[!0.]*) ;; *) ADAPT=0 ;; esac   # a cost of 0, however it is written, is off
  if [ "$ADAPT" = 0 ]; then K=${K:-$3}; else K=${K:-$2}; fi
  case "$K" in
    ''|0*|*[!0-9]*) echo "K=$K: K is the most draft tokens of a step, a whole number from 1 up" >&2; exit 2 ;;
  esac
  export HQ_SPEC_ADAPT=$ADAPT
  LOOKUP=${LOOKUP:-16}
  # KCOPY's own value: 63 while the KV cache has room for that. A running request holds 17 pages whatever its
  # length (one for each of the 16 GDN pairs and one more), and a page is 10.7 MB with 63 rows where it is 3.1
  # with eight: 182 MB of the cache per request instead of 53, before a token of its context. So the 63 rows
  # are taken while KVM is 325 MB per sequence or more (that state and 12k tokens of context), which the modes'
  # own 700 MB for two sequences are. Below that the states crowd the contexts out: 8 requests on 1.4 GB ran 4
  # or 5 at a time and were preempted, at half the tokens per second (issue #542). There a step keeps the
  # drafter's count, as with KCOPY=K.
  lean=
  if [ -z "${KCOPY:-}" ]; then
    KCOPY=63
    case "${SEQS:-$seqs}:${KVM:-$kvm}" in
      *[!0-9:]*|:*|*:) ;;   # not numbers: vllm serve says so
      *) lean=$(( 324694016 * 10#${SEQS:-$seqs} ))
         if [ "$lean" -le $(( 10#${KVM:-$kvm} )) ]; then lean=; else KCOPY=$K; fi ;;
    esac
  fi
  case "$LOOKUP$KCOPY" in
    ''|*[!0-9]*) echo "LOOKUP=$LOOKUP KCOPY=$KCOPY: whole numbers (LOOKUP=0: no drafts from the request's text)" >&2; exit 2 ;;
  esac
  LOOKUP=$((10#$LOOKUP)) KCOPY=$((10#$KCOPY))
  # $5: whether the mode's drafter leaves its own slots to the text (dflash). Without that, and without more rows
  # than K (ADAPT=0, a KCOPY of K or less, HOST_KV), the text has no slot to go to.
  rows=$K   # the most draft tokens of a step, the drafter's or the text's
  if [ "$LOOKUP" != 0 ] && [ "$ADAPT" != 0 ] && [ "$HOST_KV" = 0 ]; then
    [ "$KCOPY" -le "$K" ] || rows=$KCOPY
    [ -z "$lean" ] || [ "$K" -ge 63 ] ||
      echo "[qwen4] SEQS=${SEQS:-$seqs} on a KV cache of $(( 10#${KVM:-$kvm} / 1000000 )) MB: a step keeps to the" \
           "drafter's $K draft tokens. The 63 rows for an answer that repeats its prompt take about 180 MB of the" \
           "cache for every running request, whatever its length: KVM=$lean or more has the room, and KCOPY=63 or" \
           "KCOPY=24 in front takes them as it is (docs/spec-lookup.md)." >&2
  fi
  if [ "$LOOKUP" -gt 0 ] && { [ "$rows" -gt "$K" ] || [ "${5:-0}" = 1 ]; }; then
    # 64 rows of a request, its last token and 63 drafts, are the most the sparse attention's index kernel takes
    [ "$rows" -le 63 ] || { echo "KCOPY=$KCOPY: a step verifies at most 63 draft tokens" >&2; exit 2; }
    export HQ_SPEC_LOOKUP=$LOOKUP:$K:24   # 24 rows where the repeats are short, $rows where they are long
  else
    unset HQ_SPEC_LOOKUP
  fi
  # Every KV group takes pages of the largest group's size, the GDN pair's: 2,195,456 bytes and 116,736 more per
  # draft token of the replay ring. The attention block is the most tokens that fit in that page, in steps of 16,
  # at kvb bytes per token and layer (544 with KV=fp8: 192 tokens at K=2, 256 at K=8). With 192 at K=8 a quarter of
  # every attention page would stay empty.
  export HQ_ATTN_BLOCK=${HQ_ATTN_BLOCK:-$(( (2195456 + 116736 * rows) / (kvb * $4) / 16 * 16 ))}
}
# A mode sets its context length, sequences, KV cache bytes and, with a drafter, its speculative config.
case "$MODE" in
  conc)
    # KV bytes and sequences per (int8 state, int4 GDN projections); the int4 weights leave 0.6 GB more for KV
    if [ "$STATE8" = 1 ]; then
      if [ -n "${HQ_W4:-}" ]; then seqs=96 kvm=2600000000; else seqs=80 kvm=2000000000; fi
    else
      if [ -n "${HQ_W4:-}" ]; then seqs=64 kvm=2800000000; else seqs=64 kvm=2200000000; fi
    fi
    # the GDN pair's page holds 112 tokens of fp8 attention with the int8 state, 192 with the bf16 one
    export HQ_ATTN_BLOCK=${HQ_ATTN_BLOCK:-$(( $([ "$STATE8" = 1 ] && echo 112 || echo 192) * 544 / kvb / 16 * 16 ))}
    mml=2048 spec= ;;
  mtp)
    export HQ_MTP_VOCAB=${HQ_MTP_VOCAB:-$HERE/data/mtp_vocab64k.pt}
    export HQ_GDN_REPLAY=1
    seqs=2 kvm=700000000   # before adapt, which gives the draft rows by them
    if [ "$HOST_KV" -gt 0 ]; then
      # host-kv: on sm_86 the kernel that resolves which of a step's rows are on the card has shared memory for
      # the rows of 4 tokens (of 3 with 7 or 8 drafts), and a step of more tokens takes a launch for each such
      # run: 0.15 ms more with 6 drafts, 0.45 and then 0.2 ms with 8 (hisparse-sm86-mtp-slice,
      # hisparse-pass-count). With 6 drafts a step of the last token and 3 drafts is still one launch and no
      # step is more than two.
      adapt 0.15 6 2 22
      [ "$K" -le 8 ] || { echo "K=$K: with HOST_KV a step drafts at most 8 tokens (qwen4/docs/long-contexts.md)" >&2; exit 2; }
    else
      adapt 0.15 8 2 22   # 20 attention layers and the MTP layer's 2
    fi
    mml=4096
    spec="{\"method\":\"mtp\",\"num_speculative_tokens\":$rows}" ;;
  dflash)
    # DFlash2 (RadixArk/Qwen4-35B-A3B-Dflash2): one pass of a 5-layer drafter proposes 7 tokens from five of the
    # target's hidden states (dflash2-drafter), and the target verifies the step's draft count of them in one step.
    # The checkpoint's MTP layer, if it has one, is not used. The drafter keeps its own bf16 KV cache of the
    # last 2048 tokens on vLLM's FLASH_ATTN backend (the target's is fp8 sparse attention). Its projections are
    # rounded to int8 at load and its candidates come from the LM head's screen (dflash2-draft-fast): the same
    # drafts accepted as often, in less time and 0.2 GB less.
    export HQ_GDN_REPLAY=1 HQ_DFLASH_W8=${HQ_DFLASH_W8:-1}
    if [ -z "${DRAFT:-}" ]; then
      DRAFT=$TOP/models/Qwen4-35B-A3B-Dflash2
      [ -f "$DRAFT/config.json" ] || {
        echo "MODE=dflash: no drafter in $DRAFT: give DRAFT=<directory of the DFlash2 drafter>, or fetch it:" >&2
        echo "  hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir $DRAFT" >&2; exit 2; }
    fi
    draft=${DRAFT//\\/\\\\}; draft=${draft//\"/\\\"}   # as a JSON string
    seqs=2 kvm=700000000
    adapt 0.065 7 7 20 1
    mml=4096
    spec="{\"method\":\"dflash\",\"model\":\"$draft\",\"num_speculative_tokens\":$rows,\"draft_sample_method\":\"probabilistic\",\"attention_backend\":\"FLASH_ATTN\",\"kv_cache_dtype\":\"auto\"}" ;;
  *) echo "MODE must be conc, mtp, dflash or agent" >&2; exit 2 ;;
esac
if [ "$HOST_KV" -gt 0 ]; then
  # MODE=dflash drafts 7 tokens, and with 3 its drafter is the slower of the two (see mtp above for the limit).
  [ "$MODE" != dflash ] || { echo "HOST_KV serves MODE=conc and MODE=mtp (qwen4/docs/long-contexts.md)" >&2; exit 2; }
  # One request as long as the pool holds: a token takes 10,240 bytes of it in conc and 11,264 with the MTP
  # layer's two attention layers, and 100,000 or 90,000 tokens a GiB leave room for the pool's whole pages. Read
  # in chunks of 4096 tokens (the rows a chunk brings to the card shrink little with the chunk, so larger chunks
  # read a prompt faster), with a card cache for the index (0.64 GB at 1M tokens), the pages being written and
  # every layer's hot rows. conc goes up to the model's 1M. mtp takes 1.2 GB more of the card (the MTP layer, the
  # bf16 GDN state, the drafts), and the prefill of a 1M-token prompt runs out of memory there: up to 524,288
  # tokens, with a smaller card cache.
  if [ "$MODE" = conc ]; then per=100000 top=1048576 kvm=1500000000; else per=90000 top=524288 kvm=1200000000; fi
  mml=$(( HOST_KV * per )); [ "$mml" -le "$top" ] || mml=$top
  seqs=1
fi
# Prefill chunk: 1024 tokens; 2048 with a drafter at the mode's own KV cache size, where a prompt of 1,500 to
# 3,500 tokens starts to answer 15 to 30% sooner for 0.3 GB of the card (docs/serving.md). With a larger KV cache
# (KVM, as the settings for long prompts give) the card is nearly full: at 163,840 tokens the first request with
# 2048 runs out of memory. conc's KV cache takes the card too. 4096 with HOST_KV (docs/long-contexts.md).
nbt=1024 own=
case "${KVM:-$kvm}" in
  *[!0-9]*) ;;
  *) [ "${KVM:-$kvm}" -gt "$kvm" ] || own=1 ;;   # the mode's own KV cache size, or less
esac
[ "$MODE" = conc ] || [ -z "$own" ] || nbt=2048
[ "$HOST_KV" -gt 0 ] && nbt=4096
args=(--max-num-batched-tokens "$nbt" --max-model-len "${MML:-$mml}" --max-num-seqs "${SEQS:-$seqs}"
      --kv-cache-memory "${KVM:-$kvm}")
# MODE=conc: 96 requests of more than 560 tokens need more pages than the KV cache has. vLLM admits a request as
# soon as its prompt fits and preempts it again when the running ones grow: its pages are freed and its context is
# read a second time, 70 to 90 times in two minutes with 444- and 844-token prompts. With 3% of the pages kept free
# when a request is admitted it is 4 to 6 times and 3 to 4% more tokens per second, and the request waits in the
# queue instead (docs/results.md). Nothing changes while the requests fit, and 6% gives no more. Not with the host
# tier, whose requests are admitted by its own pool.
[ "$MODE" = conc ] && [ "$HOST_KV" = 0 ] && args+=(--watermark 0.03)
# MODE=conc: while requests decode, new prompts are read in every fourth step. A step that reads a prompt next to
# the 96 decode rows is a prefill step, about 51 ms where the decode graph takes 31, and with requests arriving
# all the time every step was one. 96 streams whose requests arrive as the answers end run 5% faster, 16% with
# answers of 32 to 96 tokens, and their first token comes no later (docs/results.md). A prompt that arrives at
# an idle server is read at once, and so is one that is longer than a step: it starts in the next step and is
# read in every step (prefill-interval-chunks: vLLM's own rule makes long prompts wait). Not with the host tier,
# which reads one request.
[ "$MODE" = conc ] && [ "$HOST_KV" = 0 ] && args+=(--prefill-schedule-interval 4)
if [ "$HOST_KV" -gt 0 ]; then
  tier="{\"kv_connector\":\"HiSparseConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"host_pool_gib\":$HOST_KV}}"
  if [ "$HOST_CHATS" -gt 0 ]; then
    # The index of as many tokens as a GiB of the pool holds at most (104,857 in conc), and two GDN states a
    # chat: the one it woke from and the one it leaves. A pool evicts by age: with one state a chat, the state
    # a chat has just written would push out the only state of the chat that has slept longest.
    chats="{\"kv_connector\":\"OffloadingConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"spec_name\":\"PerGroupCPUOffloadingSpec\",\"index_tokens\":$(( HOST_KV * 104857 )),\"window_states\":$(( 2 * HOST_CHATS ))}}"
    tier="{\"kv_connector\":\"MultiConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"connectors\":[$tier,$chats]}}"
    args+=(--enable-prefix-caching)
  fi
  args+=(--kv-transfer-config "$tier")
fi
# With a drafter, a graph for every batch size a verify step can have. With HOST_KV the same list: vLLM derives
# its own from --max-num-seqs, and for one request at a time that is graphs for 1 and 2 tokens, so a short prompt
# would be read without one (its first token after 240 ms instead of 75).
# A prefill step above the largest graph runs without one, and starting it takes 190 ms whatever its size. Where
# the card has the room (the 2048-token chunk above: a drafter at the mode's own KV cache size) the prefill graphs
# go up to 1,024 tokens for 0.16 GB of the card, and a prompt of 285 to 735 tokens starts to answer after 84 to
# 144 ms instead of 210. A larger graph gains nothing: 1,536 tokens take the GPU 270 ms either way. The decode
# graphs are the same ones: vLLM makes them for --max-num-seqs requests, as it does from the first list.
graphs='{"cudagraph_capture_sizes":[1,2,4,8,16,24,32,48,64,96,128,192,256]}'
[ "$nbt" = 2048 ] &&
  graphs='{"prefill_cudagraph_capture_token_sizes":[1,2,4,8,16,24,32,48,64,96,128,192,256,384,512,768,1024]}'
# MODE=conc: a step that reads a new prompt next to the streams' decode rows is a prefill step of their sum, and
# vLLM's own prefill graphs end at twice --max-num-seqs tokens (192, in steps of 8: 27 graphs). A prompt of a
# hundred tokens or more put its step above them, and that step then took 200 ms for every stream in it. A coarser
# grid up to the 1,024-token step is 21 graphs and 28 MiB less of the card, and 96 streams with 190-token prompts
# run at 2,127 tok/s instead of 1,597 (docs/results.md). At the mode's own KV cache size, as the chunk above.
cgraphs='{"prefill_cudagraph_capture_token_sizes":[1,2,4,8,16,32,48,64,96,128,160,192,256,320,384,448,512,640,768,896,1024]}'
if [ -n "$spec" ]; then args+=(--speculative-config "$spec" --compilation-config "$graphs")
elif [ "$HOST_KV" -gt 0 ]; then args+=(--compilation-config "$graphs")
elif [ "$MODE" = conc ] && [ -n "$own" ]; then args+=(--compilation-config "$cgraphs"); fi
warm "${SEQS:-$seqs}"
exec vllm serve "$MODEL" "${common[@]}" "${args[@]}" "$@"
