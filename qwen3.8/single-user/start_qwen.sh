#!/bin/bash
# Qwen3.8-27B on a single RTX 3090 — SINGLE USER / LOW LATENCY mode.
#
# Same base config as batch mode, plus MTP speculative decoding: the checkpoint
# keeps Qwen's multi-token-prediction head, so the model drafts 3-4 tokens ahead
# and verifies them in one pass. Measured on realistic chat prompts with the
# `-fast` model variant (see "Fast variant" below): ~114 tok/s at the model's
# default sampling, ~124 tok/s greedy (vs 46 tok/s without speculation).
# What makes 4 drafts pay off, in order of importance:
#  - the drafter scores a 40k-token draft head (prepare/build_draft_vocab.py) — and the
#    id list matters: a vocabulary counted over the model's OWN outputs covers
#    97.5% of what it generates (96% on code); the earlier web-text list only 92%
#    (83% on code), and every miss is a forced rejection (108 vs 98 tok/s greedy)
#  - the MTP module and lm_head requantized to int4 with GPTQ calibrated on the
#    model's hidden states (drafter/): 850 -> 215 MB per draft, 1.27 -> 0.65 GB
#    lm_head per verify, +0.6% perplexity, acceptance unchanged
#  - patches/spec-decode-attn.patch: split-KV attention for the 5-query verify
#    step (FA2 leaves 58 of 82 SMs idle there); patches/sampler-...: sort-free
#    top-k, multi-block softmax, drafts truncated to the target's top-k/top-p
#  - draft_sample_method=probabilistic: drafts are sampled, not argmax'ed, which
#    lifts acceptance at temperature > 0
# Speculative decoding is exact: none of this changes what gets sampled.
#
# CTX=fast (default here): FlashAttention + bf16 KV, 4 drafts, 64k context.
# CTX=long: fp8 KV via FlashInfer, 150k context, 3 drafts (k=4 crashes on
#   FlashInfer as soon as one request finishes while another is mid-generation,
#   vLLM 0.28.0); the split-KV attention patch is bf16-KV only, so ~90/98 tok/s.
#   On a compute capability 8.6 GPU with pthfa/ installed, PTH_FA (below) makes int8 KV on the
#   pth-flash-attn kernel the default here instead; PTH_FA=0 keeps fp8 on FlashInfer.
#   KNOW THE EXPOSURE: fp8 KV has exactly ONE backend on sm86 -- FLASH_ATTN
#   refuses it (needs FA3/SM90+) and TRITON_ATTN refuses it (needs SM89+),
#   both measured -- so this tier runs FlashInfer with no A/B possible, and
#   issue #34 tracks a deterministic Xid-31 MMU write-fault seen twice on one
#   3090 under fp8+MTP+prefix caching at ~28-34k context. The flashinfer-free
#   fallback is the int8 tier (gotcha 40): SPEC=dflash2 CTX=long FA2_FP8KV=0, or for mtp: VLLM_SPEC_DECODE_ATTN=1 EXTRA_ARGS="--attention-backend
#   =TRITON_ATTN --kv-cache-dtype=int8_per_token_head" at ~25% wall cost at
#   depth (23.7 vs 18.9 s for 17.9k in + 256 out, measured). At chat length
#   that escape is +2.5% end-to-end and quality-neutral, but it costs 16% of
#   the KV pool and decays hard past 25k (-34% decode / -44% prefill at 60k);
#   SPEC=dflash2 CTX=fast is +31% over it at C1. Use it as the #34 fallback,
#   not as the fast path. Numbers in gotcha 40.
# FA2_FP8KV (default 1 on SPEC=dflash2 CTX=long on a compute capability 8.6 GPU): fp8 KV with the
#   FA2 plugin (fa2/, bash fa2/install.sh) instead of int8 + Triton. FA2_FP8KV=0 restores int8 +
#   Triton, and KV_OFFLOAD_GB, PTH_FA (set or defaulted to 1) or another GPU turns the default off.
#   See the arm below.
# CTX=huge: KVarN 4/2-bit KV cache (kvarn/), 200k context with MTP, at roughly
#   half the decode rate past 100k — see below and docs/long-context.md.
# PTH_FA (SPEC=mtp CTX=long and SPEC=dflash2 CTX=long only): int8 per-token-head KV read by the
#   pth-flash-attn kernel (pthfa/), on the target and the MTP drafter instead of fp8 on FlashInfer,
#   or on the DFlash2 target and drafter instead of TRITON_ATTN — see below. Default 0, except 1 on
#   SPEC=dflash2 CTX=long and SPEC=mtp CTX=long on a compute capability 8.6 GPU with the package
#   installed and the measured setup (resolve_config.sh); PTH_FA=0 opts out.
#
# Fast variant: MODEL defaults to models/Qwen3.8-27B-W4A16-AutoRound-fast when it
# exists (int4-GPTQ lm_head + MTP, own-output draft vocab; drafter/README.md), else
# the base dir (int8 lm_head/MTP: ~108/107 tok/s with the shipped draft vocab).
#
# max-num-seqs is 8 here: fewer state slots to reserve (each request holds
# k+1 recurrent-state slots), and past a handful of concurrent users you
# should be running batch mode anyway. Int8 activations buy nothing at
# batch size 1 *decode* (memory-bound) — but prefill is compute-bound at any
# concurrency, so INT8_ACT below borrowed batch mode's W4A8 path (up to vLLM 0.33) for the
# prompt-side win; see "Prefill" in ../batch/README.md.

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# flashinfer-cubin (the no-nvcc route, docs/install.md) must match flashinfer-python.
# This used to cover a pair PyPI could not match (cubin 0.6.13 against python
# 0.6.16.post3, #35); install.md now takes the cubin from flashinfer.ai at the
# same version, so the export is kept only for venvs built the old way.
export FLASHINFER_DISABLE_VERSION_CHECK=1

# A dead engine leaves its OffloadingConnector region behind as
# /dev/shm/vllm_offload_*.mmap; the next boot then dies with OSError: Bad
# address in shared_offload_region.py, and under restart policies that loops
# (#33 found 70 ghosts after one host OOM). Unlink stale regions no live
# process maps. VLLM_OFFLOAD_KEEP_SHM=1 skips this (several engines sharing
# /dev/shm across namespaces, where the liveness scan cannot see the owner).
if [ "${VLLM_OFFLOAD_KEEP_SHM:-0}" != 1 ]; then
  for f in /dev/shm/vllm_offload_*.mmap; do
    [ -e "$f" ] || continue
    grep -lqs "$f" /proc/[0-9]*/maps 2>/dev/null || { echo "[start_qwen] removing stale offload region $f"; rm -f "$f"; }
  done
fi
REPO="$(dirname "$DIR")"
cd "$REPO"
# vLLM 0.29 ships FlashInfer 0.6.18, whose JIT passes nvcc flags CUDA 12 does not know
# (--compress-mode=size): on a native install whose system nvcc is older than 13, the first
# boot that compiles a FlashInfer kernel (SPEC=mtp CTX=long's fp8 prefill, for one) dies
# with "nvcc fatal: Unknown option". FlashInfer takes CUDA_HOME before `which nvcc`, and pip
# already put a CUDA 13 toolchain in the venv, so point CUDA_HOME at it. Only when unset and
# the nvcc on PATH is older than 13 (or missing): the Docker image carries CUDA 13 and is
# untouched, and an explicit CUDA_HOME always wins.
if [ -z "${CUDA_HOME:-}" ]; then
  NVCC_MAJOR=$(nvcc --version 2>/dev/null | sed -nE 's/.*release ([0-9]+)\..*/\1/p')
  for CU13 in "$REPO"/venv/lib/python3*/site-packages/nvidia/cu13; do
    if [ -x "$CU13/bin/nvcc" ] && [ "${NVCC_MAJOR:-0}" -lt 13 ]; then
      export CUDA_HOME=$CU13
      # A note, not a problem: first-time users read the old wording as an error (#455).
      if [ -n "${NVCC_MAJOR:-}" ]; then HAVE="CUDA $NVCC_MAJOR"; else HAVE="none"; fi
      echo "[start_qwen] note: using the venv's CUDA 13 nvcc for FlashInfer's JIT (nvcc on PATH: $HAVE). Nothing to install; CUDA_HOME=$CUDA_HOME (set CUDA_HOME to override)"
    fi
    break
  done
fi

source "$REPO/launcher_common.sh" \
  || { echo "start_qwen: cannot source $REPO/launcher_common.sh - refusing to boot" >&2; exit 1; }
qwen_normalize_extra_args

# Backlog 6 / F13: one validated resolver — refuses unknown CTX/SPEC, warns on
# ignored (KV) and EXTRA_ARGS-shadowed controls, prints the redacted effective
# config. Refusal exits here, before anything boots. The launcher does not run
# under `set -e`, so a missing file would otherwise skip the check silently.
source "$REPO/resolve_config.sh" \
  || { echo "start_qwen: cannot source $REPO/resolve_config.sh - refusing to boot unvalidated" >&2; exit 1; }
resolve_effective_config single
qwen_check_bool_knobs
# KV_OFFLOAD_GB=N: the CPU KV tier as a flag, ahead of everything below that reads EXTRA_ARGS.
qwen_kv_offload_args
qwen_ssm_dtype
qwen_prefix_cache
qwen_kv_offload_shm_check

source "$REPO/single-user/select_model.sh"
PORT=${PORT:-18020}
MAX_SEQS=${MAX_SEQS:-}
# Seconds between SSE ': keep-alive' comment lines on a streaming response, so
# an idle stream survives a proxy's idle timeout during a long prefill (Bifrost
# defaults to 120 s; 30 s clears it with a 4x margin). SSE_KEEP_ALIVE=0 passes
# the flag with the interval vLLM reads as off; SSE_KEEP_ALIVE= (empty) drops
# the flag entirely, which is what a vLLM tree WITHOUT patches/sse-keep-alive.patch
# applied needs — the flag does not exist there, and the deploy tree drifts.
SSE_KEEP_ALIVE=${SSE_KEEP_ALIVE-30}   # no colon: SSE_KEEP_ALIVE= keeps the empty value
# On vLLM 0.34 INT8_ACT=int8 runs on compressed-tensors' W4A8 scheme with the Humming kernels
# (launcher_common.sh, qwen_int8_args), measured in batch mode only; the text and numbers below
# are 0.33's Marlin path, kept for the record.
# INT8_ACT=int8 turned on the W4A8 Marlin path (weights stay int4, activations
# quantized per token to int8, int8 tensor cores) for the layers INT8_LAYERS
# selects — the same knob batch mode ships on by default. At batch size 1 it
# does nothing for decode (memory-bound; C1 122±5 vs 121 tok/s over repeats,
# tok/step 3.2 either way) but prefill is compute-bound at every concurrency
# — a 4k prefill on this stack is 79% Marlin GEMM time with 15 ms of GPU idle
# (torch profile), so the GEMM dtype is the whole game. Measured on the
# seeded protocol (bench/run_benchmarks.sh --prefill), dflash2 k=15, PC=1:
#
#   prefill tok/s        1k     4k     16k    51k
#   W4A16 (default)    1,437  1,494  1,410  1,200
#   INT8_LAYERS=mlp    1,638  1,696  1,587  1,320   (+14/+13/+13/+10%)
#   INT8_LAYERS=all*   1,845  1,937  1,791  1,423   (+29/+30/+27/+19%)
#
#   *all = "mlp|linear_attn|self_attn" — every linear except the int8-weight
#    lm_head/embed and the MTP module. The 51k row gains least because 16
#    full-attention layers grow quadratically (~40% of time at 51k) and FA2 at
#    head_dim 256 has no faster sm86 alternative (FlashInfer measured within
#    1.5%).
#
# Quality (bench/quality_battery.py, this stack): all-linears = GSM8K 95.0%
# (fast-variant baseline 96.5), PPL 8.423 vs 8.095 (+4.1%, mostly prose;
# code ~flat); mlp = the batch-mode trade (+2.2% PPL, GSM8K 95.0). IFBench
# was flat on the batch int8 default. "mlp|linear_attn" (GDN-only middle
# point) crashes at first forward on this torch/vllm combo — an inductor
# codegen bug with the mixed set; use mlp or all.
INT8_ACT=${INT8_ACT-}
INT8_LAYERS=${INT8_LAYERS-mlp|linear_attn|self_attn}
qwen_int8_exports "$INT8_ACT" "$INT8_LAYERS"
# PREFILL_ATTN=int8: int8-QK Triton attention for the hd256 full-attention
# layers during prefill (patches/prefill-attn-int8.patch): 1.27-1.35x FA2 on
# the attention itself, worth up to ~+5% end-to-end at 51k on top of INT8_ACT
# (1,839/1,498 tok/s at 16k/51k with both on). It is a companion to INT8_ACT, not
# a standalone switch: on its own it moves prefill +0.3/+1.1/+3.3% at 4k/16k/51k
# here (1,167/1,126/1,012 against 1,164/1,114/980 stock, two interleaved arms
# reproducing to 0.1%), because without the int8 GEMMs attention is a smaller
# share of prefill. A WSL2 3090 measured it 1-6% *negative* standalone (#62), so
# the honest range for PREFILL_ATTN alone is "within a few percent either way" --
# set INT8_ACT with it or leave it off. Prefill-only; decode and the
# split-KV verify keep their existing paths. fp16 selects the same kernel
# without quantization (a debugging mode); empty keeps FA2.
PREFILL_ATTN=${PREFILL_ATTN-}
[ -n "$PREFILL_ATTN" ] && export VLLM_PREFILL_ATTN=$PREFILL_ATTN
# 0.93 here, NOT batch mode's 0.972: the DeltaNet workspace in the MTP decode
# path allocates beyond the startup memory profile (docs/gotchas.md, gotcha 4).
USER_GPU_UTIL=${GPU_UTIL:-}
GPU_UTIL=${GPU_UTIL:-0.93}
API_SERVERS=${API_SERVERS:-1}
# CTX=fast (default): bf16 KV via FlashAttention, ~64k context, 4 drafts (~+7%).
# CTX=long: fp8 KV via FlashInfer, 150k context, 3 drafts.
# CTX=huge: KVarN 4/2-bit KV cache (kvarn/ in this repo, run kvarn/install.sh
#           once), 200k context with MTP. The decode tax is a function of context,
#           not a constant: ~6% on short prompts, but 2.13x at 112k (32.0 vs fp8's
#           68.1 tok/s), of which ~1.98x is step time and the rest is MTP acceptance
#           falling from 2.56 to 2.38 tokens per step. Take it when the request
#           would not otherwise fit, not for speed (see docs/long-context.md).
CTX=${CTX:-fast}
# SPEC=mtp (default): Qwen's own MTP head, k drafts chained (the numbers above).
# SPEC=dflash2: the DFlash2 block drafter (incoai/Qwen3.8-27B-DFlash2, requantized
#   to W4A16 by this repo: prepare/fetch_dflash2.py), 7 drafts in ONE non-autoregressive
#   pass + a path selector; runs on vLLM's V2 model runner
#   (vLLM 0.28.0 native DFlash2, plus the repo's lookup/chain patches). CTX=fast (bf16, 64k), CTX=long (int8,
#   128k) or, with kvarn/install.sh, CTX=huge (KVarN 4/2-bit, 240k + prefix
#   caching); see README "DFlash2".
# SPEC=off (or none): no speculative decoding at all. This used to fall through
#   to the mtp branch silently -- an A/B with "SPEC=off" was really running two
#   spec-on arms, which is exactly the trap PR #46's campaign walked into with
#   alternative.sh. Any other value now refuses instead of proceeding.
SPEC=${SPEC:-mtp}
# SPEC_ATTN=1: split-KV Triton attention for the multi-query verify step
# (patches/spec-decode-attn.patch); bf16 KV only, so CTX=fast only.
# Remember whether MAX_LEN came from the caller: the SPEC=dflash2 profiles below pick
# their own context default per profile, and used to overwrite a caller's MAX_LEN with
# it, so `MAX_LEN=8192 SPEC=dflash2 ...` booted at 65536 and said so only in the
# engine's args line (#25, item 13). Precedence on that path is now
# DFLASH_MAX_LEN > MAX_LEN > the profile default.
USER_MAX_LEN=${MAX_LEN:-}
# CTX validation lives in resolve_config.sh (called above), which refuses
# unknown values before anything boots — so every arm here is reachable and
# no silent else-fallthrough exists.
FA2_SPEC_ATTN=   # set by the FA2_FP8KV arm below
if [ "$CTX" = "fast" ]; then
  MAX_LEN=${MAX_LEN:-65536}
  DRAFT_TOKENS=${DRAFT_TOKENS:-4}
  ATTN_ARGS="--attention-backend FLASH_ATTN --kv-cache-dtype bfloat16"
  export VLLM_SPEC_DECODE_ATTN=${SPEC_ATTN:-1}
elif [ "$CTX" = "huge" ]; then
  MAX_LEN=${MAX_LEN:-200000}
  DRAFT_TOKENS=${DRAFT_TOKENS:-3}
  ATTN_ARGS="--kv-cache-dtype kvarn_k4v2_g128 --block-size 128"
  export KVARN_POOL_MEM_FRAC=${KVARN_POOL_MEM_FRAC:-0.15}
elif [ "$CTX" = "long" ]; then
  MAX_LEN=${MAX_LEN:-150000}
  DRAFT_TOKENS=${DRAFT_TOKENS:-3}
  ATTN_ARGS="--kv-cache-dtype fp8"
fi
if [ "$SPEC" = "dflash2" ] && [ "$CTX" = "long" ]; then
  # int8 per-token-head KV on the Triton backend (the FA2_FP8KV=0 arm; see below): the same 5.2 GiB pool holds 136,429
  # tokens instead of 69,758, because patches/hybrid-sw-block-promote.patch stops the
  # drafter's 5 sliding-window layers from taking 385 nearly-empty blocks, and
  # patches/spec-decode-int8-kv.patch lets the split-KV verify kernel read the quantized
  # cache (vLLM's own Triton attention will not split KV for a multi-query verify, which
  # is every step here, and costs 7.4 ms per layer at 128k against this kernel's 1.3).
  # Costs prefill: 251 s to load a 112k document against FLASH_ATTN's ~112 s. With prefix
  # caching on (PREFIX_CACHE=1, the default) only the first turn pays it (5.9 s afterwards),
  # which is why this is a mode for a RAG or coding front-end that loads a document once,
  # not for general chat.
  ATTN_ARGS="--attention-backend TRITON_ATTN --kv-cache-dtype int8_per_token_head"
  export VLLM_SPEC_DECODE_ATTN=${SPEC_ATTN:-1}
  # FA2_FP8KV=1 (the default on this arm on an 8.6 GPU, FA2_FP8KV=0 restores the int8 + Triton line above): fp8
  # KV on FLASH_ATTN through the fa2/ plugin. The kernel is not vLLM's: FA2 does not read fp8 KV
  # on sm86 and the plugin supplies it, with its own split-KV for the verify block. Needs
  # `bash fa2/install.sh` (the Docker image has it); the T4 battery and #153 hold the evidence.
  # The drafter must select FLASH_ATTN too (SPEC_CFG below), or it stays on the default backend.
  # Exporting FA2_FP8KV is the plugin's gate: its register() replaces FLASH_ATTN only when it is 1.
  # resolve_config.sh has resolved the default and refused any other SPEC/CTX and the KV offload
  # tier. A missing install refuses rather than falling back: a fallback would make the default
  # arm depend on whether a build step happened.
  if [ "${FA2_FP8KV:-0}" = 1 ]; then
    "$REPO/venv/bin/python" -c 'import fa2_fp8kv_vllm.paths as p; p.check()' >/dev/null 2>&1 \
      || { echo "start_qwen: refusing: FA2_FP8KV=1 (${FA2_FP8KV_SRC:-explicit}) but the FA2 fp8 plugin is not installed in venv (run: bash fa2/install.sh, or set FA2_FP8KV=0 for the int8 + Triton arm)" >&2; exit 1; }
    ATTN_ARGS="--attention-backend FLASH_ATTN --kv-cache-dtype fp8"
    FA2_SPEC_ATTN=',"attention_backend":"FLASH_ATTN"'
    export FA2_FP8KV=1
    # The split-KV verify (patches/spec-decode-attn.patch:76-93) and the int8 prefill
    # (patches/prefill-attn-int8.patch:73-75) hook FlashAttentionImpl.forward, which the plugin's
    # impl replaces, and both are gated `not is_quantized_kv_cache`, which fp8 is. The env cannot
    # reach them on this arm, so say 0 rather than leave the 1 above to mean something.
    export VLLM_SPEC_DECODE_ATTN=0
    [ -z "${SPEC_ATTN:-}" ] || [ "$SPEC_ATTN" = 0 ] \
      || echo "[start_qwen] FA2_FP8KV=1: SPEC_ATTN=$SPEC_ATTN has no effect, the plugin brings its own split-KV verify" >&2
  fi
elif [ "$SPEC" = "dflash2" ] && [ "$CTX" = "huge" ]; then
  # KVarN 4/2-bit KV on the V2 runner (kvarn/, with kvarn-v2-runner-0.28.0.patch as its
  # second stage): the pinned pool holds 268k tokens at 245760 max-model-len.
  # The split-KV verify attention is bf16-KV only -- the KVarN backend brings
  # its own dequant path, so the env stays off here.
  export VLLM_SPEC_DECODE_ATTN=0
elif [ "$SPEC" = "dflash2" ] && [ "$CTX" != "fast" ]; then
  echo "SPEC=dflash2 supports CTX=fast (bf16, 64k), CTX=long (int8, 128k) and CTX=huge (KVarN, 240k; kvarn/install.sh); CTX=$CTX keeps SPEC=mtp" >&2
  SPEC=mtp
fi
# PTH_FA=1: SPEC=mtp CTX=long on an int8_per_token_head KV cache read by the pth-flash-attn kernel
# (pthfa/, built into the image by pthfa/install.sh) instead of fp8 on FlashInfer. The backend is the
# plugin slot CUSTOM, on the target AND the MTP drafter: a drafter takes its attention backend from the
# speculative config, so "attention_backend":"CUSTOM" goes in there too -- it is the setting that is easy
# to drop. Decode and verify batches are captured FULL (the backend supports UNIFORM_BATCH graphs; the
# mode stays vLLM's default). On 2x RTX 3080 20 GB at TP=2, vLLM 0.30.0, against TRITON_ATTN on the same
# cache: 128k TTFT 129 s against 250 s, N=1 decode at 128k 85-92 against 46 tok/s, MTP tokens per step
# and GSM8K unchanged (docs/long-context.md has the table, the hardware and the launch line; gotcha 63 the
# limits). Unset, it defaults to 1 on a compute capability 8.6 GPU with the package installed and this arm's
# measured setup (DRAFT_TOKENS unset or 3, no DYNAMIC_K, no VISION=1; resolve_config.sh), else the argv and the
# environment are those of the arm without it; PTH_FA=0 opts out.
# SPEC=dflash2 CTX=long: the arm's own int8_per_token_head cache, read by the kernel on the target AND the
# DFlash2 drafter. The drafter's five layers are sliding-window (2048) and non-causal at head size 128,
# which the kernel serves (its windowed kernels exist at head size 128 only; gotcha 63), so its speculative
# config gets "attention_backend":"CUSTOM" as the mtp one does. It gets no kv_cache_dtype, so the drafter's
# cache keeps the target's int8_per_token_head (vLLM overrides the drafter's dtype only when that key is
# set). VLLM_SPEC_DECODE_ATTN stays as the arm sets it; it is read only by the FLASH_ATTN and TRITON_ATTN
# impls (patches/spec-decode-attn.patch, spec-decode-int8-kv.patch), so with both models on CUSTOM nothing
# reads it. Only the measured drafting setup is accepted: the DFlash2 drafter (DRAFT_METHOD unset or
# dflash), DFLASH_TOKENS unset or 7, LOOKUP unset or 1 and DYNAMIC_K unset; anything else on this arm is
# refused. Capped 2x RTX 3080 20 GB at TP=2, vLLM 0.31.0, one sitting (2026-10-17/18), N=1 decode at 128k:
# 115.1 tok/s with PTH_FA=1, 81.5 on the FA2 fp8 default, 58.6 on TRITON_ATTN int8; ms per pass 28.4 /
# 36.8 / 55.0; FA2 has the shorter cold 128k prefill (114.1 against 122.1 s) and the larger KV pool
# (517,656 against 504,770 tokens) (docs/long-context.md).
# On a compute capability 8.6 GPU this arm defaults to PTH_FA=1 when the package is installed and the launch
# is the measured one, and otherwise to FA2_FP8KV=1 (fp8 KV on the FA2 plugin, above). PTH_FA=1, set or
# defaulted, overrides the FA2 default, and an explicit FA2_FP8KV=1 with an explicit PTH_FA=1 is refused; all
# of it happens in resolve_config.sh, before the FA2 block above, so with PTH_FA=1 FA2_FP8KV is never 1 here.
PTH_FA=${PTH_FA:-0}
PTH_SPEC_BACKEND=
if [ "$PTH_FA" = 1 ]; then
  case "$SPEC/$CTX" in
    mtp/long|dflash2/long) ;;
    *)
      echo "PTH_FA=1 is a SPEC=mtp CTX=long or SPEC=dflash2 CTX=long setting (got SPEC=$SPEC CTX=$CTX);" >&2
      echo "  refusing rather than booting an arm it was not measured on. Unset PTH_FA, or set one of those." >&2
      exit 1 ;;
  esac
  if [ "$SPEC" = dflash2 ]; then
    if [ "${DRAFT_METHOD:-dflash}" != dflash ]; then
      echo "PTH_FA=1 on SPEC=dflash2 is measured with the DFlash2 drafter only; DRAFT_METHOD=$DRAFT_METHOD is a" >&2
      echo "  different drafter, untested next to this backend. Unset DRAFT_METHOD, or PTH_FA." >&2
      exit 1
    fi
    if [ "${DFLASH_TOKENS:-7}" != 7 ]; then
      echo "PTH_FA=1 on SPEC=dflash2 is measured at DFLASH_TOKENS=7 (an 8-token verify block); DFLASH_TOKENS=$DFLASH_TOKENS" >&2
      echo "  changes the target's verify block (and above 7 makes its length adaptive), untested on this backend." >&2
      echo "  Unset DFLASH_TOKENS, or PTH_FA." >&2
      exit 1
    fi
    if [ "${LOOKUP:-1}" != 1 ]; then
      echo "PTH_FA=1 on SPEC=dflash2 is measured with lookup drafting on; LOOKUP=$LOOKUP is untested on this" >&2
      echo "  backend. Unset LOOKUP, or PTH_FA." >&2
      exit 1
    fi
    if [ -n "${DYNAMIC_K:-}" ]; then
      echo "PTH_FA=1 on SPEC=dflash2 is measured with a fixed verify block of 8 tokens; DYNAMIC_K=$DYNAMIC_K sets the" >&2
      echo "  draft count per batch size, which changes the query length per batch, untested on this backend." >&2
      echo "  Unset DYNAMIC_K, or PTH_FA." >&2
      exit 1
    fi
  fi
  case " ${EXTRA_ARGS:-} " in
    *" --attention-backend"*|*" --kv-cache-dtype"*|*" --speculative-config"*)
      echo "PTH_FA=1 sets --attention-backend, --kv-cache-dtype and the speculative config itself;" >&2
      echo "  EXTRA_ARGS carries one of them and would override it. Remove it from EXTRA_ARGS." >&2
      exit 1 ;;
  esac
  if qwen_has_kv_connector; then
    echo "PTH_FA=1 with a KV connector (KV_OFFLOAD_GB, --kv-offloading-size, --kv-transfer-config) is" >&2
    echo "  untested on this backend; refusing. Use PTH_FA=0 for a CPU KV tier." >&2
    exit 1
  fi
  pthfa_installed || {
    echo "PTH_FA=1 needs the pth_flash_attn package and its op library in the venv: bash pthfa/install.sh" >&2
    echo "  (the Docker image has it), or PTH_FA=0." >&2
    exit 1
  }
  ATTN_ARGS="--attention-backend CUSTOM --kv-cache-dtype int8_per_token_head"
  PTH_SPEC_BACKEND=',"attention_backend":"CUSTOM"'
  if [ "$SPEC" = mtp ]; then
    echo "[start_qwen] PTH_FA=1: int8_per_token_head KV on the CUSTOM backend (pth-flash-attn), target and MTP drafter" >&2
  else
    echo "[start_qwen] PTH_FA=1: int8_per_token_head KV on the CUSTOM backend (pth-flash-attn), target and DFlash2" >&2
    echo "  drafter on CUSTOM: the drafter's sliding-window, non-causal layers run the kernel's windowed path (head size 128)" >&2
  fi
  [ "${FA2_FP8KV_SRC:-}" = "PTH_FA=1 overrides the 8.6 default" ] \
    && echo "[start_qwen] PTH_FA=1: FA2_FP8KV=0, PTH_FA=1 overrides the 8.6 default (fp8 KV on the FA2 plugin)" >&2
elif [ "$PTH_FA" != 0 ]; then
  echo "PTH_FA=$PTH_FA: set it to 0 or 1" >&2
  exit 1
fi
# LSA=1 (SPEC=mtp CTX=long only; resolve_config.sh refuses anything else and sets PTH_FA=0): D-LSA flat
# (Latent Sparse Attention, arXiv 2610.42147) on the 16 full-attention layers, through the lsa/ plugin.
# The KV cache is the PTH_FA arm's int8_per_token_head, on the CUSTOM backend, which the plugin serves as
# vLLM's Triton backend plus the LSA read: past 4,612 tokens of context a query reads its 4 sinks, its
# 512-key window and the 4,096 keys of the top-1,024 Ward buckets its distilled index query scores best,
# instead of every key. The MTP drafter's layer is not in the map and keeps the dense read. The index
# (128 B a token a layer plus the buckets) is allocated beside the KV pool, ~7% of it, so the default
# GPU_UTIL drops by 0.02 to leave room. On the 3090: -13% cold TTFT at 137k, decode even with dense,
# +19% TTFT at 31k (lsa/README.md has the table and the limits).
LSA=${LSA:-0}
if [ "$LSA" = 1 ]; then
  case " ${EXTRA_ARGS:-} " in
    *" --attention-backend"*|*" --kv-cache-dtype"*|*" --speculative-config"*)
      echo "LSA=1 sets --attention-backend, --kv-cache-dtype and the speculative config itself;" >&2
      echo "  EXTRA_ARGS carries one of them and would override it. Remove it from EXTRA_ARGS." >&2
      exit 1 ;;
  esac
  "$REPO/venv/bin/python" -c 'import hyperqwen_lsa.settings' >/dev/null 2>&1 \
    || { echo "LSA=1 needs the lsa/ plugin in the venv: bash lsa/install.sh" >&2; exit 1; }
  . "$REPO/lsa/PIN"
  export LSA_MAP=${LSA_MAP:-$REPO/models/lsa/$LSA_MAP_NAME}
  [ -f "$LSA_MAP" ] || { echo "LSA=1 needs the distilled map $LSA_MAP: bash lsa/install.sh --map-only" >&2; exit 1; }
  export LSA=1
  # The extensible KV cache (vLLM 0.34's default) hands the plugin the whole reserved pool before it commits
  # pages, and with it on LSA answered a 50k/100k ruler 0/8 and 0/6 with no error (8/8 and 6/6 with it off;
  # an RTX 3090, 11-19). The plugin refuses it too; this keeps LSA=1 booting.
  ATTN_ARGS="--attention-backend CUSTOM --kv-cache-dtype int8_per_token_head --disable-extensible-kv-cache"
  PTH_SPEC_BACKEND=',"attention_backend":"CUSTOM"'
  [ -n "$USER_GPU_UTIL" ] || GPU_UTIL=$(awk -v u="$GPU_UTIL" 'BEGIN { printf "%.2f", u - 0.02 }')
  echo "[start_qwen] LSA=1: D-LSA flat on the full-attention layers (lsa/), int8_per_token_head KV on CUSTOM, map $LSA_MAP, GPU_UTIL=$GPU_UTIL" >&2
elif [ "$LSA" != 0 ]; then
  echo "LSA=$LSA: set it to 0 or 1" >&2
  exit 1
fi
if [ "$SPEC" = "dflash2" ]; then
  if [ -z "$DRAFT" ]; then
    for d in Qwen3.8-27B-DFlash2-W4A16 Qwen3.8-27B-DFlash2; do
      [ -f "$REPO/models/$d/model.safetensors" ] && DRAFT=$REPO/models/$d && break
    done
  fi
  [ -n "$DRAFT" ] || { echo "SPEC=dflash2 needs the drafter: venv/bin/python prepare/fetch_dflash2.py" >&2; exit 1; }
  # Lookup-augmented drafting: when the model is reproducing something from its context,
  # draft from the context instead of from the drafter
  # (patches/dflash2-lookup-drafting.patch).
  export VLLM_DFLASH2_LOOKUP=${LOOKUP:-1}
  # DFLASH_TOKENS is the *verify* block, which no longer has to equal the drafter's: the
  # DFlash2 checkpoint always proposes the 7 tokens it was trained for, and any position
  # past that is filled from the request's own context, costing the drafter nothing. The
  # block length is adaptive -- the long block is only scheduled while the lookup is
  # actually firing -- so ordinary steps still verify 8 tokens.
  #
  # DFLASH_TOKENS=15 is "reproduction mode": +50% where the model reproduces its context
  # (388 vs 259 tok/s reproducing a document verbatim) and +9% on the short-prompt C1 set,
  # against 3-20% on long-context work that mixes prose with quoting, 4 request slots
  # instead of 8 and 56k of context instead of 64k. Worth setting for a coding assistant
  # applying edits or a RAG front-end quoting sources; the default stays 7.
  DRAFT_TOKENS=${DFLASH_TOKENS:-7}
  # draft_sample_method is NOT optional here, and the default is the wrong one (#73).
  # The 0.27.1 fork allocated the draft-logits buffer unconditionally in its own
  # speculator; the 0.28 port inherits the upstream base class, which allocates it only
  # when the config asks. Without it the rejection test loses its denominator -- the
  # draft probability is pinned to 1 and acceptance is strictly stricter. Measured on the
  # reference 3090, CTX=fast k=15: 2.66 tok/step and 101.4 tok/s unset against 3.23 and
  # 121.7 set, with 3.19/120.5 on 0.27.1. The boot log says which you got: draft_logits.
  # The mtp branch below has always set it.
  # DRAFT_METHOD=dspark runs a DSpark drafter (RadixArk/Qwen3.8-27B-DSpark, seven drafts per
  # step like the shipped head) through the same profile; it needs
  # patches/dspark-draft-quant-config.patch and the architecture rename in the README.
  SPEC_CFG="{\"method\":\"${DRAFT_METHOD:-dflash}\",\"model\":\"$DRAFT\",\"num_speculative_tokens\":$DRAFT_TOKENS,\"draft_sample_method\":\"${DRAFT_SAMPLE:-probabilistic}\"${PTH_SPEC_BACKEND}${FA2_SPEC_ATTN}}"
  # The split-KV verify attention (patches/spec-decode-attn.patch) sizes its partial
  # buffers once for the longest query block it will see -- a captured CUDA graph holds
  # their addresses, so they must not be grown later.
  export VLLM_SPEC_DECODE_ATTN_QMAX=${VLLM_SPEC_DECODE_ATTN_QMAX:-$((DRAFT_TOKENS + 1))}
  # The ADAPTIVE verify length corrupts a prefix-cache hit under KVarN. When the block
  # alternates 8<->16 step to step and the request resumed from a cache hit, turn 2 over
  # the same document tracks the source for ~38 characters and then diverges -- turn 1 is
  # correct. Deterministic, at five of six prompt residues tested.
  #
  # It is the length CHANGING, not the lookup content, and not the KVarN kernels. Fresh
  # server per row, three requests each (one to arm the cache, two measured), sha-compared:
  #   baseline, adaptive 8<->16          self-hit 38/793 WRONG   12.71 tok/step
  #   VLLM_DFLASH2_LOOKUP_ADAPTIVE=0     self-hit 794/794 clean  14.71 tok/step
  #   PREFIX_CACHE=0, adaptive on        self-hit 794/794 clean  14.33
  #   KVARN_FUSED_VERIFY=0, adaptive on  self-hit 38/793 WRONG   12.71
  # and the constant-length setting is clean at every residue that broke (16/64/96/124),
  # cold and warm, byte-identical.
  #
  # Note what the earlier controls actually varied: DFLASH_TOKENS=7, LOOKUP=0 and SPEC=mtp
  # all make the block a CONSTANT length, so "clean" there was never evidence about the
  # block being short or the lookup being off. And a wrong draft cannot corrupt greedy
  # output at all -- rejection_sampler.py emits target_argmax whether it accepts or not --
  # so the draft content was never a candidate. The damage is on the target's forward.
  #
  # Pinning the length is not a sacrifice here: 14.71 tok/step is the FASTEST number in the
  # series, above the adaptive path's own 14.29 cold. Root cause still open; this is a
  # correct and fast setting, not a workaround with a cost.
  if [ -n "${LOOKUP_ADAPTIVE:-}" ]; then
    export VLLM_DFLASH2_LOOKUP_ADAPTIVE=$LOOKUP_ADAPTIVE
  fi
  if [ "${LOOKUP_ADAPTIVE:-0}" != 1 ] && [ "$VLLM_DFLASH2_LOOKUP" = "1" ] && [ "$DRAFT_TOKENS" -gt 7 ] \
     && [ "$CTX" = "huge" ] && [ "$PREFIX_CACHE_ON" = 1 ]; then
    echo "DFLASH_TOKENS>7 + CTX=huge + prefix caching: pinning the verify block to" >&2
    echo "$((DRAFT_TOKENS + 1)) tokens (VLLM_DFLASH2_LOOKUP_ADAPTIVE=0). The adaptive length" >&2
    echo "corrupts the second turn over a shared prefix on the KVarN cache; pinned is both" >&2
    echo "correct and faster. LOOKUP_ADAPTIVE=1 asks for the adaptive path anyway." >&2
    export VLLM_DFLASH2_LOOKUP_ADAPTIVE=0
  fi
  if [ "$VLLM_DFLASH2_LOOKUP" = "1" ] && [ "$DRAFT_TOKENS" -gt 7 ]; then
    # Adaptive block length means the worker tells the scheduler how many draft tokens to
    # put up for verification next step, and vLLM only feeds that back on the synchronous
    # scheduling path (async scheduling pads every decode step to num_speculative_tokens).
    # Measured cost of losing async scheduling at batch 1: under 1%.
    ASYNC_SCHED=${ASYNC_SCHED:-0}
  fi
  # Tensor parallelism changes two calibrations below, both measured in #40
  # (controlled 1-vs-2x3090 A/B on this harness):
  #
  # 1. The pinned KV_MEM is a 24-GiB-single-card constant and vLLM applies
  #    --kv-cache-memory PER WORKER, so at TP=2 the pin strands ~8 GiB per card:
  #    137,210 tokens of pool where GPU_UTIL sizing gets 302,223, with every
  #    decode delta inside run-to-run spread. Under TP>1, unless the user pinned
  #    one, size from GPU_UTIL instead. (The pin exists because the single-card
  #    transient margin is sharp -- gotcha 39; TP halves the per-card footprint
  #    and the same reporter's boxes boot clean unpinned.)
  # 2. DFLASH_TOKENS>7 relies on the lookup lane filling the verify tail; at
  #    TP=2 the one datapoint so far (#40) shows the tail accepting nothing and
  #    the wider block costing -27% at C1. Until that is diagnosed, warn.
  TP_SIZE=$(qwen_tp_size)
  if [ "$TP_SIZE" -gt 1 ]; then
    if [ -z "${KV_MEM+x}" ]; then
      echo "[start_qwen] tensor-parallel-size $TP_SIZE: skipping the single-card KV_MEM" \
           "pin, sizing the KV pool from GPU_UTIL=$GPU_UTIL (issue #40; export KV_MEM" \
           "to pin it, KV_MEM= for this behavior explicitly)."
      KV_MEM=
    fi
    if [ "$DRAFT_TOKENS" -gt 7 ]; then
      echo "[start_qwen] WARNING: DFLASH_TOKENS=$DRAFT_TOKENS at TP=$TP_SIZE lost 27% at" \
           "C1 in the one A/B so far (#40): the lookup-filled verify tail accepted" \
           "nothing there. Until diagnosed, DFLASH_TOKENS=7 is the measured setting" \
           "for TP>1." >&2
    fi
  fi
  # Memory: patches/hybrid-kv-groups-v2-cudagraph.patch stops the drafter's 5
  # sliding-window layers from padding the target's attention/GDN layers (78 instead of
  # 105 KB of pool per token), which is what makes 64k reachable here. The V2 runner's
  # profiled activation peak swings ~1 GiB between starts, so the pool is pinned by bytes
  # rather than by gpu-memory-utilization: 5.2 GiB -> 69,758 tokens = 1.06x at 64k,
  # leaving ~1.1 GiB for transients (the same margin MTP mode runs with). Soak-tested
  # with a 60k prompt, 4x16k concurrent and 8x4k generations. Lower it if you also run
  # something else on the card; KV_MEM= (empty) falls back to GPU_UTIL.
  #
  # A longer verify block costs pool twice: bigger CUDA graphs, and one aligned recurrent
  # state page per speculative block. That second term is what scales -- NOT the slot
  # count: 1 slot and 8 slots differ by about 8 MiB in total, so cutting MAX_SEQS buys no
  # context. Single-user mode keeps 4 slots when the block is long for the graphs.
  if [ "$CTX" = "huge" ]; then
    # KVarN pool: ~20 KB/token effective. 4.90 GiB pinned -> 268,169 tokens of
    # KV at 245760 max-model-len with 2 slots (single-user long-context; the
    # graphs stay at the k=7 size).
    MAX_SEQS=${MAX_SEQS:-2}
    # 221184 rather than 245760 above 7 drafts, the same trade CTX=fast makes at
    # DFLASH_TOKENS>7. The pinned pool is 4.90 GiB; one request at max_model_len needs
    # 5.16 GiB at k=15, so the server refuses to start at 245760 -- "5.16 GiB KV cache is
    # needed, which is larger than the available KV cache", which is the boot failure an
    # independent 3090 Ti reported (PR #13). Raising the cudagraph reservation does NOT
    # fix this and I checked: KV_MEM is pinned, so the pool does not grow when graph
    # memory is accounted differently. 221184 = 1728 x 128 leaves ~2.6% margin (229376 was still 1% short).
    if [ "$DRAFT_TOKENS" -gt 7 ]; then
      MAX_LEN=${DFLASH_MAX_LEN:-${USER_MAX_LEN:-221184}}
    else
      MAX_LEN=${DFLASH_MAX_LEN:-${USER_MAX_LEN:-245760}}
    fi
    KV_MEM=${KV_MEM-5261334938}
    # Above 7 drafts the decode graphs are captured for BOTH block lengths (~1.8 GiB rather
    # than ~1.45); on 0.28 this branch exported VLLM_V2_CUDAGRAPH_MEM_MIB to tell the runner
    # so. vLLM 0.29 profiles its graph memory itself and nothing reads that knob any more
    # (the hunk that did retired with the port), so the pinned KV_MEM is the only budget here.
  elif [ "$CTX" = "long" ]; then
    # int8 KV: measured 136,429 tokens of pool at DFLASH_TOKENS=7 with prefix caching on
    # (138,696 without), against bf16's 69,758 in the same pinned 5.2 GiB.
    MAX_SEQS=${MAX_SEQS:-4}
    # Above 7 drafts the aligned state pages grow and one request at 131072 needs 5.6 GiB
    # of KV against the 5.19 GiB pin, so the server refused to start ("estimated maximum
    # model length is 117120", #454). 114688 = 896 x 128 leaves ~2% margin, the same trade
    # CTX=fast (55296 since 0.34) and CTX=huge (221184) make at DFLASH_TOKENS>7.
    if [ "$DRAFT_TOKENS" -gt 7 ]; then
      MAX_LEN=${DFLASH_MAX_LEN:-${USER_MAX_LEN:-114688}}
    else
      MAX_LEN=${DFLASH_MAX_LEN:-${USER_MAX_LEN:-131072}}
    fi
    KV_MEM=${KV_MEM-5583457484}
  elif [ "$DRAFT_TOKENS" -gt 7 ]; then
    # 4 slots and 54k instead of 8 and 64k: the aligned state pages and the bigger decode
    # graphs are what the long block costs, and this is where they still fit next to the
    # 5.2 GiB pool. DFLASH_TOKENS=7 gets 8 slots and 64k back. vLLM 0.34 rounds the hybrid
    # attention block up to every attention backend's kernel block (480 tokens became 512),
    # so the same pin holds less: 57344 asked for 5.23 GiB against 5.18 and the engine's
    # estimate was 56320 (RTX 3090, 11-19). 55296 = 108 x 512 leaves ~2% under that.
    MAX_SEQS=${MAX_SEQS:-4}
    MAX_LEN=${DFLASH_MAX_LEN:-${USER_MAX_LEN:-55296}}
    KV_MEM=${KV_MEM-5583457484}
    # Decode graphs are captured for both block lengths (the drafter's and the full verify
    # block), or the short step -- the common one -- runs piecewise and costs 8%. That is
    # 1.8 GiB of graphs instead of 1.45; 0.29 accounts for it in its own profiling.
  else
    MAX_LEN=${DFLASH_MAX_LEN:-${USER_MAX_LEN:-65536}}
    KV_MEM=${KV_MEM-5583457484}
  fi
  # The two memory budgets above (the pinned KV_MEM and GPU_UTIL; on 0.29 the runner's
  # CUDA-graph memory is profiled, not reserved by a knob) are sized for the shipped 1.2 GiB W4A16 head with about a
  # gigabyte to spare on a 24 GiB card, and none of them knows the drafter's size. A bf16
  # community drafter (3.5 to 4.0 GiB) does not fit them at any context: the floor is the
  # per-request state, not the token count, and a bigger drafter is charged twice, as
  # weights and as a larger per-request KV requirement (about 4.97 GiB per 65536-token
  # request beside the shipped head, derived from a served boot's pool of 68,605 tokens at
  # the 5.2 GiB pin; 7.05 GiB beside a 3.5 GiB drafter, logged at the refusal). None of
  # the engine's error messages names the pin, the reservation or DFLASH_MAX_LEN, so say
  # it here instead of after seven boots (#25, items 13 and 14). Measured to serve both
  # community drafters on 24 GiB: KV_MEM=3000000000 DFLASH_MAX_LEN=8192 (pinned, 4090), or
  # GPU_UTIL=0.97 KV_MEM= DFLASH_MAX_LEN=8192 (unpinned, 3090); the pinned profile costs the
  # shipped head nothing measurable at width 7. Warning, not a refusal: a bigger card has
  # room where 24 GiB does not.
  DRAFT_BYTES=$(du -sb "$DRAFT" 2>/dev/null | cut -f1)
  if [ -n "$DRAFT_BYTES" ] && [ "$DRAFT_BYTES" -gt 2147483648 ]; then
    DRAFT_GIB=$(( (DRAFT_BYTES + 536870912) / 1073741824 ))
    if [ -n "$KV_MEM" ] && [ -z "${DFLASH_MAX_LEN:-}" ] && [ -z "$USER_MAX_LEN" ]; then
      echo "[start_qwen] WARNING: the drafter at $DRAFT is about ${DRAFT_GIB} GiB of weights; the" \
           "memory defaults (KV_MEM=$KV_MEM pinned, GPU_UTIL=$GPU_UTIL," \
           "MAX_LEN=$MAX_LEN) are sized for the shipped 1.2 GiB head and a 24 GiB card, and a" \
           "drafter this size does not fit them at any context (the per-request state is the" \
           "floor, #25 item 13). Measured to serve a 4 GiB bf16 drafter on 24 GiB:" \
           "KV_MEM=3000000000 DFLASH_MAX_LEN=8192, or GPU_UTIL=0.97 KV_MEM= DFLASH_MAX_LEN=8192." \
           "On WSL2 an over-committed pin does not fail, it runs 3-6x slower (#25 item 14)." >&2
    else
      echo "[start_qwen] note: drafter $DRAFT is about ${DRAFT_GIB} GiB of weights, beside" \
           "KV_MEM=${KV_MEM:-unpinned} MAX_LEN=$MAX_LEN GPU_UTIL=$GPU_UTIL."
    fi
  fi
  MAX_SEQS=${MAX_SEQS:-8}
  # The V2 model runner captures decode graphs in multiples of k+1 tokens: cover MAX_SEQS
  # requests, but never ask for more than 64 query tokens' worth. Every default in this
  # script lands on 64 or below (8x8 at k=7, 4x16 at k=15), and the runner's graph memory
  # (profiled on 0.29) is sized for that. `DFLASH_TOKENS=15 MAX_SEQS=8` asks for 128, which boots and
  # then dies on the first concurrent batch -- torch.OutOfMemoryError inside the engine,
  # EngineDeadError, every request 500 while /health still answers. Past the cap the
  # bigger batches run piecewise instead of captured: slower, alive. Set CG explicitly to
  # override.
  CG=${CG:-$((MAX_SEQS * (DRAFT_TOKENS + 1) > 64 ? 64 : MAX_SEQS * (DRAFT_TOKENS + 1)))}
  # Seats are admissions, not residency. A resident request takes recurrent-state pages out of the
  # KV pool before it stores a token of context, so the pool holds fewer requests than MAX_SEQS
  # admits: the rest queue, and once the pool is full the engine preempts and recomputes. Print
  # how many it holds.
  #
  # The engine's geometry is deterministic, so it is computed here, not fitted:
  #   - one GDN layer's state is conv (10,240 channels x (kernel 4 - 1 + k) x bf16) plus SSM
  #     (48 x 128 x 128 x the --mamba-ssm-cache-dtype width);
  #   - vLLM raises the attention block until one layer's attention page covers that state:
  #     16 * ceil(state / (16 * attention bytes per token)) (vllm/platforms/interface.py);
  #   - one pool page is 8 layers (the hybrid-kv-groups group size) at that block, in the widest
  #     per-token layout -- the drafter's sliding-window layers on int8 (2,112 B against 2,080);
  #   - align mode holds 6 GDN groups x (1 + async depth + k) state pages: the current
  #     async-mamba-kv-sizing patch reserves three in-flight states at depth two, not
  #     the two states used by the old 0.31 measurements;
  #   - add 2 full-attention groups x ceil(ctx / block), plus the drafter's sliding-window
  #     admission cap: ceil(min(ctx, 2048 - 1 + depth * 2048) / block) + 1.
  # bench/test_kv_cache_seat_budget.py compares this prediction with the installed engine's
  # own spec classes. Historical short-request peaks are not worst-case admission bounds.
  # fp8 (the FA2_FP8KV=1 arm) has no seat count yet: its block 880 and pool 387 are the one pair
  # that gives the 140,902-token pool the #153 boot logged.
  # At ~1k the engine charges fewer attention pages than the formula (none on int8), which is
  # why that end is a range. Unmeasured setups print nothing: KV dtypes other than bf16,
  # int8_per_token_head and fp8, a wider SSM state, an explicit --block-size, TP or PP > 1
  # (each rank holds a share of the heads or layers), a MAX_LEN that is not a plain decimal token count
  # (vLLM also takes 64k or auto), a Mamba cache mode other than align or prefix caching switched
  # off in EXTRA_ARGS (never booted here), and other model shapes.
  RESIDENT_OK=1
  RESIDENT_ARGS=" $ATTN_ARGS ${EXTRA_ARGS:-} "
  RESIDENT_KV=$(printf %s "$RESIDENT_ARGS" | sed -En 's/.* --kv-cache-dtype[= ]([^ ]+) .*/\1/p')
  RESIDENT_SSM=$(printf %s " --mamba-ssm-cache-dtype $SSM_DTYPE$RESIDENT_ARGS" | sed -En 's/.* --mamba-ssm-cache-dtype[= ]([^ ]+) .*/\1/p')
  case "$RESIDENT_KV" in
    bfloat16|auto|"")    RESIDENT_TGT=4096; RESIDENT_DFT=4096 ;;
    int8_per_token_head) RESIDENT_TGT=2080; RESIDENT_DFT=2112 ;;
    fp8)                 RESIDENT_TGT=2048; RESIDENT_DFT=2048 ;;
    *)                   RESIDENT_OK=0 ;;
  esac
  case "$RESIDENT_SSM" in float16|bfloat16) RESIDENT_SSM_B=2 ;; *) RESIDENT_OK=0 ;; esac
  case "$RESIDENT_ARGS" in *" --block-size"*) RESIDENT_OK=0 ;; esac
  case "$MAX_LEN" in ""|*[!0-9]*|0*) RESIDENT_OK=0 ;; esac
  [ "$TP_SIZE" = 1 ] || RESIDENT_OK=0
  RESIDENT_PP=$(printf %s "$RESIDENT_ARGS" | sed -En 's/.* (--pipeline-parallel-size|-pp)[= ]([0-9]+) .*/\2/p')
  case "${RESIDENT_PP:-1}" in 1) ;; *) RESIDENT_OK=0 ;; esac
  [ -n "$KV_MEM" ] || RESIDENT_OK=0
  RESIDENT_MODE=$(printf %s "$RESIDENT_ARGS" | sed -En 's/.* --mamba-cache-mode[= ]([^ ]+) .*/\1/p')
  case "$RESIDENT_MODE" in ""|align) ;; *) RESIDENT_OK=0 ;; esac
  case "$RESIDENT_ARGS" in *" --no-enable-prefix-caching "*) RESIDENT_OK=0 ;; esac
  # EXTRA_ARGS may override the two controls used by the in-flight cap below.
  case "$RESIDENT_ARGS" in *" --max-num-batched-tokens"*|*" --no-async-scheduling"*|*" --async-scheduling"*) RESIDENT_OK=0 ;; esac
  RESIDENT_DEPTH=2
  [ "${ASYNC_SCHED:-1}" = 1 ] || RESIDENT_DEPTH=1
  RESIDENT_PER_GROUP=$(( DRAFT_TOKENS + 1 + RESIDENT_DEPTH ))
  if [ "$RESIDENT_OK" = 1 ]; then
    RESIDENT_STATE_B=$(( 20480 * (3 + DRAFT_TOKENS) + 48 * 128 * 128 * RESIDENT_SSM_B ))
    RESIDENT_BLOCK=$(( 16 * ((RESIDENT_STATE_B + 16 * RESIDENT_TGT - 1) / (16 * RESIDENT_TGT)) ))
    # vLLM 0.34 rounds the hybrid attention block up to every attention backend's smallest kernel block, which is
    # 64 tokens on these profiles (RTX 3090 boot logs, 11-19: on all 8 profiles both pins share, 0.34's block is
    # 0.33's rounded up to 64, e.g. 480 -> 512, 800 -> 832, 1696 -> 1728).
    RESIDENT_BLOCK=$(( 64 * ((RESIDENT_BLOCK + 63) / 64) ))
    RESIDENT_PAGE=$(( 8 * RESIDENT_BLOCK * (RESIDENT_DFT > RESIDENT_TGT ? RESIDENT_DFT : RESIDENT_TGT) ))
    RESIDENT_POOL=$(( KV_MEM / RESIDENT_PAGE ))
    RESIDENT_STATE=$(( 6 * RESIDENT_PER_GROUP ))
    # One page of the pool is the engine's null block, hence POOL - 1.
    RESIDENT_HI=$(( (RESIDENT_POOL - 1) / RESIDENT_STATE ))
    RESIDENT_WINDOW=$(( 2048 - 1 + RESIDENT_DEPTH * 2048 ))
    RESIDENT_SHORT_WINDOW=$(( RESIDENT_WINDOW < 1024 ? RESIDENT_WINDOW : 1024 ))
    RESIDENT_LONG_WINDOW=$(( RESIDENT_WINDOW < MAX_LEN ? RESIDENT_WINDOW : MAX_LEN ))
    RESIDENT_LO=$(( (RESIDENT_POOL - 1) / (RESIDENT_STATE + 2 * ((1024 + RESIDENT_BLOCK - 1) / RESIDENT_BLOCK) + (RESIDENT_SHORT_WINDOW + RESIDENT_BLOCK - 1) / RESIDENT_BLOCK + 1) ))
    RESIDENT_LEN=$(( (RESIDENT_POOL - 1) / (RESIDENT_STATE + 2 * ((MAX_LEN + RESIDENT_BLOCK - 1) / RESIDENT_BLOCK) + (RESIDENT_LONG_WINDOW + RESIDENT_BLOCK - 1) / RESIDENT_BLOCK + 1) ))
    if [ "$MAX_SEQS" -gt "$RESIDENT_HI" ]; then
      if [ "$RESIDENT_LO" -eq "$RESIDENT_HI" ]; then RESIDENT_RANGE="$RESIDENT_HI"; else RESIDENT_RANGE="$RESIDENT_LO to $RESIDENT_HI"; fi
      echo "[start_qwen] note: the pool holds about $RESIDENT_RANGE resident requests on ~1k-token prompts" \
           "and $RESIDENT_LEN at MAX_LEN=$MAX_LEN -- $RESIDENT_POOL pages of $RESIDENT_BLOCK tokens, and each" \
           "request reserves $RESIDENT_STATE of them for recurrent state at DFLASH_TOKENS=$DRAFT_TOKENS before" \
           "any context. MAX_SEQS=$MAX_SEQS admits more than that and the rest queue."
    fi
  fi
  # Above ~12 seats at CTX=huge the seats stop being merely useless and become fatal, and
  # not through the graph budget that gotcha 38 caps -- CG is already pinned at 64 in
  # every one of these. The per-seat runner allocations eat the transient headroom the
  # first prefill needs, so the engine boots, captures, answers /health 200, and then
  # dies on the first real prompt with torch.OutOfMemoryError inside the caching
  # allocator. Measured on one 24 GiB 3090, SPEC=dflash2 k=7, free VRAM after boot
  # against a single ~3.7k-token prompt (gotcha 39):
  #   MAX_SEQS=8   596 MiB  ok      MAX_SEQS=12  416 MiB  ok
  #   MAX_SEQS=10  456 MiB  ok      MAX_SEQS=16  356 MiB  DEAD, twice, same byte counts
  # The transient set is elastic -- it squeezes to full speed with 8 MiB free -- but the
  # first real batch's per-seat allocations are not, so the floor is sharp: through the
  # KV_MEM door at 8 seats it sits between 396 (dead) and 436 MiB (fine) of free VRAM,
  # same allocator fingerprint as the seat door (gotcha 39, both tables). Warning rather
  # than a clamp: the number is a VRAM budget, and a card larger than 24 GiB will have
  # room where this one does not. Lower KV_MEM if you genuinely need the seats.
  if [ "$CTX" = "huge" ] && [ "$MAX_SEQS" -gt 12 ]; then
    echo "[start_qwen] WARNING: MAX_SEQS=$MAX_SEQS at CTX=huge killed the engine on the" \
         "first prompt on a 24 GiB card (boots, serves /health, then OutOfMemoryError)." \
         "12 is the highest verified here. Lower MAX_SEQS or lower KV_MEM." >&2
  fi
  # The same room through the other door: a KV_MEM pinned above the profile default
  # spends the same headroom. On Linux the shortfall is a loud OutOfMemoryError on the
  # first real batch; on WSL2 it is SILENT -- WDDM backs the failed mapping with host
  # memory and prefill quietly runs 5-10x slower with nothing in the logs (issue #25).
  KV_STOCK=5583457484; [ "$CTX" = "huge" ] && KV_STOCK=5261334938
  if [ -n "$KV_MEM" ] && [ "$KV_MEM" -gt "$KV_STOCK" ]; then
    echo "[start_qwen] WARNING: KV_MEM=$KV_MEM is above the profile default $KV_STOCK." \
         "The extra pool is taken from the headroom prefill and the first concurrent" \
         "batch allocate from, and the floor is close: +150 MiB ran, +200 MiB killed" \
         "the engine at CTX=huge MAX_SEQS=8 (gotcha 39 has the ladder). On Linux the" \
         "miss is a loud OutOfMemoryError; on WSL2 it is SILENT: no error, prefill" \
         "5-10x slower. Ladder 4k/16k TTFT against known-good rates before trusting it." >&2
  fi
elif [ "$SPEC" = "off" ] || [ "$SPEC" = "none" ]; then
  MAX_SEQS=${MAX_SEQS:-8}
  SPEC_CFG=""
  CG=${CG:-32}
elif [ "$SPEC" = "mtp" ]; then
  MAX_SEQS=${MAX_SEQS:-8}
  SPEC_CFG="{\"method\":\"mtp\",\"num_speculative_tokens\":$DRAFT_TOKENS,\"draft_sample_method\":\"${DRAFT_SAMPLE:-probabilistic}\"${PTH_SPEC_BACKEND}}"
  CG=${CG:-32}
else
  echo "SPEC=$SPEC is not a mode: mtp (default), dflash2, off. Refusing rather than" >&2
  echo "silently running mtp -- an unrecognized SPEC in an A/B measures the wrong thing." >&2
  exit 1
fi
# The pin applies in every mode. The dflash2 branch above gives KV_MEM a default; under
# mtp and off it is only ever the user's own export (docs/multi-gpu.md's "pin the KV
# pool"). It used to be passed inside the dflash2 branch alone, so SPEC=mtp and SPEC=off
# ignored an exported KV_MEM without a word (#68, #210).
[ -n "${KV_MEM:-}" ] && EXTRA_ARGS="--kv-cache-memory=$KV_MEM ${EXTRA_ARGS}"
# DYNAMIC_K: on the reference 3090 at SPEC=dflash2 DFLASH_TOKENS=7, [[1,3,7],[4,512,3]] lifted decode at 4
# streams +7.7%, +8.0% and +9.2% in three A/Bs, single-stream within 1%. It buys step time, not seats: the recurrent-state
# pages are reserved for num_speculative_tokens, not the k a step runs at, so only a lower DFLASH_TOKENS buys
# residents. Refused at CTX=huge with prefix caching on: a k that moves with the batch size is a verify length that
# changes step to step, which the VLLM_DFLASH2_LOOKUP_ADAPTIVE comment above shows corrupts a prefix-cache hit.
if [ -n "${DYNAMIC_K:-}" ]; then
  if [ -z "$SPEC_CFG" ]; then
    echo "[start_qwen] DYNAMIC_K ignored: SPEC=$SPEC has no speculative decoding to schedule." >&2
  elif [ "$CTX" = "huge" ] && [ "$PREFIX_CACHE_ON" = 1 ]; then
    echo "DYNAMIC_K refused at CTX=huge with prefix caching on: a per-batch-size k changes the verify length when the" >&2
    echo "  batch crosses a range, which corrupts a prefix-cache hit on the KVarN cache (see the" >&2
    echo "  VLLM_DFLASH2_LOOKUP_ADAPTIVE comment in single-user/start_qwen.sh). Unset DYNAMIC_K, or set PREFIX_CACHE=0." >&2
    exit 1
  else
    SPEC_CFG="${SPEC_CFG%\}},\"num_speculative_tokens_per_batch_size\":$DYNAMIC_K}"
  fi
fi
SPEC_ARGS=()
[ -n "$SPEC_CFG" ] && SPEC_ARGS=(--speculative-config "$SPEC_CFG")

# Prefix caching (PREFIX_CACHE, on by default; qwen_prefix_cache passes the flags): reuse the
# KV of a shared prompt prefix across requests, and resume the recurrent (GDN) state from the
# last cached block boundary instead of re-running the prompt. Turn-2+ of a chat with a 24k
# document goes from ~23 s to ~1 s (measured on vLLM 0.27.1, against caching off). The Mamba
# state pages align mode needs are paid whenever the engine caches (on 0.31, SPEC=dflash2
# CTX=fast: a 380-page KV pool with the flags and with vLLM's own default, which also caches).
# What follows is the tuning and the safeguards that apply whenever the engine caches, keyed
# on PREFIX_CACHE_ON so that caching turned on through EXTRA_ARGS gets them too.
if [ "$PREFIX_CACHE_ON" = 1 ]; then
  # KVarN runs --block-size 128; match the prefix hash unit to its tile so cache
  # hits land on tile boundaries (a non-multiple of 128 corrupts the pool).
  [ "$CTX" = "huge" ] && EXTRA_ARGS="--prefix-match-unit 128 ${EXTRA_ARGS}"
  # CTX=huge + DFlash2: retain one Mamba state snapshot in six rather than one per
  # block (#174). 0.29's default was dense, and at dense the snapshots of two long
  # conversations advanced in turn do not fit beside each other: on the reference
  # 3090 two ~32.6K chats alternating reused 0% and re-prefilled for 31.8 s on every
  # turn; with one in six they reuse 93-99.5% at 0.4-2.6 s (0.28). On 0.29 the first
  # reuse after a cold turn lands on the last retained snapshot, not the last block: at
  # 32.6K a side it was 80.0% (26,112 = 2 x 13056) at 7.0 s, then 99.3-99.4% at ~0.5 s
  # from the next turn on, against 0% and ~29 s per turn dense. On 0.30 the first reuse
  # lands further in: 86.6% (28,288) at 4.7-5.0 s at 32.6K a side, and one ~60K chat
  # reuses 94.5% (56,576) at 4.1 s where 0.29 reuses 87.2% at 8.9-9.0 s. One ~103K
  # chat on its own keeps 98.7-99.8%, and a passcode inside the reused prefix comes
  # back right 3/3, so the sparser restore path returns the right state.
  # The interval is in tokens and vLLM refuses one that is not a multiple of the
  # attention block, and that block moves with the draft count (the Mamba page holds
  # the speculative state slots): 2176 at 7 drafts, 2432 at 15, both measured. Other
  # draft counts stay dense and say how to set it by hand. PREFIX_RETENTION= (empty)
  # forces dense; --prefix-cache-retention-interval in EXTRA_ARGS always wins, then an
  # exported VLLM_PREFIX_CACHE_RETENTION_INTERVAL.
  # Every draft profile passes the interval explicitly, because vLLM's unset default moved. 0.29
  # resolved it to dense for a hybrid model with a draft (vllm #55760, merged to the 0.29 release
  # branch only); 0.30's is 0, which keeps only the replay boundaries. Measured on the reference
  # 3090 with the interval unset (one ~20K conversation, 1,000-token replies): 0.30's hit stops
  # inside the previous PROMPT, two blocks (864 tokens) short of 0.29's, which reached a few hundred
  # tokens into the reply (87-90% hit against 91-94%, ~0.7-0.8 s a turn). With None (dense), 0.30
  # prefills a fresh ~20-22K and 37-48K prompt within 0.5% of both. So: the measured interval above for CTX=huge
  # DFlash2 at 7/15 drafts, else None, which is 0.29's behaviour. The flag in EXTRA_ARGS wins, then
  # an exported VLLM_PREFIX_CACHE_RETENTION_INTERVAL (a spelling 0.30 no longer reads, carried
  # over as the flag), then PREFIX_RETENTION (0 keeps boundaries only; empty means dense).
  # CTX=long, vLLM 0.33.0, 2x RTX 3090 TP=2, DFlash2, DFLASH_TOKENS=7, 220 W (#482):
  # seven different ~88K-token documents cycled in turn then the first again gave
  # 0 cached tokens / 81.04 s TTFT dense, against
  # 88,128 / 0.44 s with PREFIX_RETENTION=0. An immediate re-read hit in both (0.42 s).
  if [ -n "$SPEC_CFG" ]; then
    case " ${EXTRA_ARGS:-} " in
      *" --prefix-cache-retention-interval "*|*" --prefix-cache-retention-interval="*) ;;
      *)
        RETENTION=
        if [ "$CTX" = "huge" ] && [ "$SPEC" = "dflash2" ]; then
          case $DRAFT_TOKENS in 7) RETENTION=13056 ;; 15) RETENTION=14592 ;; esac
          if [ -z "$RETENTION" ] && [ -z "${PREFIX_RETENTION+x}" ] && [ -z "${VLLM_PREFIX_CACHE_RETENTION_INTERVAL+x}" ]; then
            echo "[start_qwen] CTX=huge DFLASH_TOKENS=$DRAFT_TOKENS: no measured block size, so" \
                 "prefix retention stays dense and two long conversations advanced in turn will" \
                 "evict each other (#174). Set PREFIX_RETENTION to 6x the 'attention block size'" \
                 "line this boot prints." >&2
          fi
        elif [ "$CTX" = "long" ] && [ -z "${PREFIX_RETENTION+x}" ] && [ -z "${VLLM_PREFIX_CACHE_RETENTION_INTERVAL+x}" ]; then
          echo "[start_qwen] CTX=long: prefix retention stays dense; long documents cycled in turn or" \
               "conversations advanced in turn can evict each other (#174, #482). Set PREFIX_RETENTION=0" \
               "to keep replay boundaries only, or PREFIX_RETENTION= (empty) to keep dense explicitly" \
               "and silence this hint." >&2
        fi
        RETENTION=${VLLM_PREFIX_CACHE_RETENTION_INTERVAL-${PREFIX_RETENTION-$RETENTION}}
        EXTRA_ARGS="--prefix-cache-retention-interval ${RETENTION:-None} ${EXTRA_ARGS}" ;;
    esac
    unset VLLM_PREFIX_CACHE_RETENTION_INTERVAL
  fi
  # DFlash2 only: prefix caching and a CAPTURED (FULL) verify step do not mix on
  # that path. It is the capture, not the drafter: eager is clean, and so is
  # PIECEWISE, which keeps the compiled graphs and leaves only the multi-query
  # verify uncaptured.
  #   short prompts, de/en/code     FULL 78/125/202 tok/s
  #                                 PIECEWISE 74/102/176 tok/s          (-13..18%)
  # The long-context row that used to sit above this one -- FULL 1.97 tok/step / 38 tok/s
  # against PIECEWISE's 7.83 / 132, "3.5x" -- was measuring the residue bug, not the
  # capture mode, and a75ee4b fixed it. Re-measured at HEAD with only the capture
  # toggled (labd_bench --ctx 20000, dflash2 CTX=huge PREFIX_CACHE=1, decode tok/s):
  #   copy/code/edit/quote/summary/qa  FULL      167/111/85/55/48/43   all six 65.7
  #                                    PIECEWISE 166/111/83/62/49/43   all six 67.6
  # i.e. the same, with `quote` diverging the way greedy does. At this context length
  # the capture mode is not a speed decision in either direction.
  # Treat that -13..18% as an UPPER bound. @mjungnickel18 measures 0.2-2.3% for the
  # same comparison on bare metal when only runs with identical STEP COUNTS are
  # compared, and he is right that greedy runs which take a different number of steps
  # are not comparable -- mine did not control for that. Unresolved: I have not
  # re-measured with his method. The number that is not in dispute is the long-context
  # one above, where the gap is 3.5x and no amount of step-count matching closes it.
  # Read that -13..18% as SHORT PROMPTS ONLY. Past 8k the two modes are within
  # noise on bare metal (8k/16k/32k/50k: 112/78/69/58 FULL vs 109/86/73/56
  # PIECEWISE), so PIECEWISE is close to free at the lengths this mode is for.
  # Under GPU passthrough on a VM it costs 2-3x instead (PR #13): the uncaptured
  # verify is launch-bound, and launches are not free there.
  # The capture mode is fixed at boot, so CTX=huge takes the trade. Treat
  # CUDAGRAPH_MODE=FULL_AND_PIECEWISE as unsafe: what it does is corrupt one
  # prompt length in every 128 (gotcha 37, bench/bugb_sweep.py), which a coarse
  # sweep reads as a length threshold and a lucky sweep misses entirely.
  # This is NOT dflash2-only, which is what we used to claim here. SPEC=mtp with
  # CTX=huge captured FULL by default and has the same bug: at the residue that
  # matches its 4-token verify block it stops immediately, returning "" or "#"
  # with finish_reason=stop while every other residue is 794/794 verbatim. The
  # broken residue is R = 117 + k: 124 at DFLASH_TOKENS=7, 122 at 5, 120 at 3,
  # and the same 120 under mtp k=3. Equivalently the last 128-token tile has
  # 11-k free slots, i.e. verify block + free = 12 in every config measured.
  # k=5 is what rules out the attention block size as the driver -- same 2176
  # block as k=7, different residue. mtp and dflash2 at the same draft count
  # break identically, so the drafter is not implicated and every KVarN
  # speculator reaches it. It also needs a prefix-cache HIT to
  # fire at all, which is why PREFIX_CACHE=0 always looked clean (PR #13).
  # That was vLLM 0.27.1. On 0.31, bench/residue_sweep.py over all 128 residues at CTX=huge
  # SPEC=mtp with caching on through vLLM's default (no flags from this launcher, so neither
  # PIECEWISE nor the prefix match unit), under vLLM's FULL_AND_PIECEWISE capture and an 86%
  # prefix-cache hit rate, found 0 broken (2026-10-17). That run does not cover what this
  # block sets up. The same sweep through this block (PIECEWISE, the match unit, the
  # retention interval) also found 0 broken that day, and PIECEWISE stays below.
  # Correctness first, and it is close to free for MTP as well -- same depth
  # ladder, only the capture toggled, 8k/16k/32k/50k:
  #   FULL      87.8 / 86.1 / 70.4 / 63.5 tok/s
  #   PIECEWISE 93.5 / 83.8 / 70.3 / 59.6 tok/s
  # so PIECEWISE now covers the whole of CTX=huge, not just dflash2. The old
  # claim here that forcing it "would cost decode for nothing" was wrong twice.
  # SPEC=mtp keeps PIECEWISE for CORRECTNESS, not preference. Do not "optimise" this
  # away: under FULL, mtp at CTX=huge still breaks at one prompt length in 128 --
  # templated length == L (mod 128), L = k+1 = 4 -- with a prefix cache hit. Measured on
  # current main, fresh server, residues 3/4/5:
  #   residue 3   794/794    residue 4   0 chars, finish_reason=stop    residue 5   794/794
  # The LOCATION is deterministic; the DAMAGE is not. The same residue has returned an
  # empty answer here, a one-character answer, and -- on a third geometry (MAX_LEN=240000,
  # tool parser attached) -- 400 tokens of fluent Danish inventing a translation task,
  # 2 of 1146 characters matching the document. So do not test for a symptom; test
  # whether the copy came back (bench/verbatim.py).
  # @mjungnickel18 found it by sweeping all 128 residues (127 clean, one broken, and it
  # is 4); an earlier version of this comment claimed mtp was "correct under FULL" on
  # five sampled residues that did not include 4 -- five distinct samples miss a single
  # broken residue C(127,5)/C(128,5) = 123/128 = 96% of the time, not the 82% this
  # comment used to say. a75ee4b fixed the same shape for dflash2 but does not
  # cover this path.
  #
  # dflash2 does get FULL, and to the same evidence standard: ALL 128 residues swept
  # under FULL, self-hit measured, 0 broken -- so this is not the five-sample luck the
  # mtp claim was. On top of that FULL is 96.5% GSM8K against PIECEWISE's 95.0%, and
  # worth 2-3x under GPU passthrough (PR #13), where the uncaptured verify is
  # launch-bound rather than bandwidth-bound. THAT one is a preference and may be
  # revisited; the mtp line above may not, until residue 4 comes back verbatim.
  if [ "$CTX" = "huge" ] && [ "$SPEC" != "dflash2" ]; then
    CG_MODE=",\"cudagraph_mode\":\"${CUDAGRAPH_MODE:-PIECEWISE}\""
  fi
fi
# An explicit CUDAGRAPH_MODE is honoured on every path, including dflash2, which
# otherwise takes vLLM's default. Without this branch there was no way to ask a
# dflash2 server for PIECEWISE, so the FULL-against-PIECEWISE comparison this repo
# quotes could not be re-measured after a75ee4b changed what FULL does.
if [ -n "${CUDAGRAPH_MODE:-}" ] && [ -z "${CG_MODE:-}" ]; then
  CG_MODE=",\"cudagraph_mode\":\"$CUDAGRAPH_MODE\""
fi

# ASYNC_SCHED=0 (set above for a long DFlash2 verify block) runs the scheduler
# synchronously, which is the only path on which vLLM lets the worker choose how many draft
# tokens to put up for verification. Note --async-scheduling is already the default in
# 0.28.0: --no-async-scheduling is what turns it off.
# Array, not $( ... || echo ... ): errexit-safe via the fallback, but the
# unquoted expansion word-splits; match METRICS_ARGS below.
ASYNC_ARGS=(--no-async-scheduling)
[ "${ASYNC_SCHED:-1}" = 1 ] && ASYNC_ARGS=(--async-scheduling)

# Tool / function calling. Without BOTH flags vLLM rejects any request carrying
# `tools` with tool_choice "auto": 400 '"auto" tool choice requires
# --enable-auto-tool-choice and --tool-call-parser to be set'. TOOLS=0 turns it off.
#
# qwen3_coder is a deliberate choice for this model, not a vLLM default and not a
# leftover -- do NOT "correct" it to hermes. The parser has to match the format the
# chat template asks the model for, and Qwen3.8's asks for XML --
# <tool_call><function=NAME><parameter=K>V</parameter> -- NOT the JSON body that
# hermes, the usual answer for a Qwen model, reads. Getting that wrong does not
# error: the call comes back as ordinary content and the client sees no tool_calls,
# which reads as the model being bad at tools rather than as a misconfigured server.
# The name is the call format, not the checkpoint -- nothing here is Qwen3-Coder.
# qwen3_coder, qwen3_xml and mimo are three names for one Qwen3EngineToolParser in
# 0.28.0, which is the tool-side adapter of the same parser engine that
# --reasoning-parser qwen3 already uses (vllm/parser/qwen3.py).
TOOL_PARSER=${TOOL_PARSER:-qwen3_coder}
# Array, not $( [ ] && echo ): exits 1 when TOOLS is off (the shape #59 fixed)
# and word-splits $TOOL_PARSER; the array keeps the parser as one element.
TOOL_ARGS=()
# --tool-strict-level (new in vLLM 0.31): its default, auto, enforces a tool's argument schema only when the tool
# says strict: true, so a forced call (tool_choice=required) to a tool with no parameters invented arguments on
# 0.31 in 20 of 20 seeds where 0.30 sent {}; parameter holds every tool to its schema, as 0.30 did, and sent {}
# 20 of 20. TOOL_STRICT=auto restores upstream's default; a --tool-strict-level in EXTRA_ARGS wins.
[ "${TOOLS:-1}" = 1 ] && TOOL_ARGS=(--enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER" --tool-strict-level "${TOOL_STRICT:-parameter}")

# REQ_METRICS=1: per-request timing fields in every response plus usage on
# every request (--enable-per-request-metrics --enable-force-include-usage,
# issue #51; llama-swap reads them). Off by default only because the timing
# fields ride on the engine-stats path, so it cannot be paired with
# --disable-log-stats in EXTRA_ARGS. --enable-prompt-tokens-details is always
# on. Spec acceptance metrics are added only when speculation is enabled.
# Array, not $( [ ] && echo ): that substitution exits 1 when the test is
# false, which kills a launcher running under `set -e` silently (#59).
qwen_request_metrics_args "$SPEC"

# Shared image limits and tower placement, including the 24 GB offload default.
# launcher_common.sh: qwen_vision_args; measurements in docs/gotchas.md 8.
qwen_vision_args
# EMBED_UVA=1 keeps the quantized token embedding in pinned host RAM, read through a CUDA UVA view
# (patches/qwen3_5-embed-uva.patch, VLLM_EMBED_UVA). The freed VRAM goes to the KV pool: +15.7% tokens
# (204,336 to 236,479) at SPEC=mtp CTX=long on a 3090 at PCIe 4.0 x16, decode and prefill unchanged, for
# about 2.1 GiB of host RAM and 20 s of boot (#281). Off by default: a card with spare VRAM pays a PCIe
# read per decode step for nothing, and a narrow slot is unmeasured.
[ "${EMBED_UVA:-0}" = 1 ] && export VLLM_EMBED_UVA=1

# fp16 activations do not work with the speculative path, and the way you find that out
# is late and cryptic (#27): the split-KV verify kernel hardcodes tl.bfloat16 for the
# query cast and the dot accumulate (patches/spec-decode-attn.patch:217,236), so it
# fails to *compile* at first attention with "Both operands must be same dtype. Got bf16
# and fp16" -- a triton CompilationError that never names the dtype you set.
#
# Scope, stated honestly because an earlier version of this comment overreached: the
# BLOCKER I can point at is that kernel. @ahnguyen17 also hit a device-side assert in
# rejection_sample() with SPEC_ATTN=0, and I first wrote that up as a second bf16
# assumption -- it is not. rejection_sampler_utils.py contains zero bf16/fp16 literals;
# it promotes to tl.float32 on load and allocates its buffers float32/int64, so it is
# dtype-agnostic. That assert has some other cause (it was seen on a w8a16 GPTQ target
# whose GEMM path was already suspect, and a device-side assert reads like an
# out-of-bounds index, not a dtype mismatch), and it is not established.
#
# So this refuses the combination rather than claiming to enumerate why it breaks:
# fp16 + a speculator is untested here and its default path is bf16-only. SPEC=none is
# the escape hatch -- a limitation of these kernels, not of any checkpoint.
case " ${EXTRA_ARGS:-} " in
  *" --dtype float16 "*|*" --dtype=float16 "*|*" --dtype fp16 "*|*" --dtype=fp16 "*|*" --dtype half "*|*" --dtype=half "*)
    if [ "$SPEC" != "none" ] && [ "$SPEC" != "off" ] && [ "${FP16_SPEC_OK:-0}" != 1 ]; then
      echo "--dtype float16 needs SPEC=off: this repo's speculative path is bf16-only." >&2
      echo "  the split-KV verify attention casts to tl.bfloat16 (patches/spec-decode-attn.patch)," >&2
      echo "  so it fails to compile at the first attention. See issue #27." >&2
      echo "  FP16_SPEC_OK=1 overrides this (Turing/sm75 needs it, with SPEC_ATTN=0 so that" >&2
      echo "  kernel is never called); it is untested upstream, not a supported setting." >&2
      exit 1
    fi ;;
esac

export PATH="$REPO/venv/bin:$PATH"
# expandable_segments needs CUDA VMM, which WSL2's paravirt driver rejects during
# Marlin repack. It is the single most reported failure on Windows (#2, #26) and it
# does not announce itself as an allocator problem -- the same VMM rejection surfaces
# as "CUDA driver error: device not ready", "CUDA driver error: out of memory" (on a
# card with 23 GiB free for a 16 GiB model) or a torch stable-ABI error out of
# aten::empty, with dmesg carrying "dxgkio_make_resident: Ioctl failed: -12". So
# detect WSL and default it off there rather than documenting a workaround: three
# separate reporters found the note in docs/docker.md only after losing a day.
# Still overridable both ways, and untouched on native Linux, where gotcha 3 applies
# and turning it off costs you the top of the GPU_UTIL range.
if grep -qi microsoft /proc/sys/kernel/osrelease 2>/dev/null || [ -n "${WSL_DISTRO_NAME:-}" ]; then
  ALLOC_DEFAULT=expandable_segments:False
  if [ "${SPEC:-mtp}" = dflash2 ] && [ -z "${VLLM_WSL2_ENABLE_PIN_MEMORY:-}" ]; then
    export VLLM_WSL2_ENABLE_PIN_MEMORY=1
    echo "WSL detected + SPEC=dflash2: VLLM_WSL2_ENABLE_PIN_MEMORY=1 (V2 runner needs pinned UVA buffers here; set it explicitly to override)"
  fi
  [ -z "${PYTORCH_CUDA_ALLOC_CONF:-}" ] && echo \
    "WSL detected: PYTORCH_CUDA_ALLOC_CONF=$ALLOC_DEFAULT (VMM breaks Marlin repack under the paravirt driver; set it explicitly to override)"
else
  ALLOC_DEFAULT=expandable_segments:True
fi
# The CPU offload tier (--kv-offloading-size in EXTRA_ARGS, or any --kv-transfer-config) is a KV connector, and
# vLLM 0.28 refuses every KV connector under expandable_segments:True unless the cumem allocator is on: the VMM
# allocator can move KV pages out from under the connector's pinned copies. On WSL2 the default above already
# avoids it; on native it is the default, so the tier could not boot with the launcher's defaults (#95).
if qwen_has_kv_connector; then
  [ -z "${PYTORCH_CUDA_ALLOC_CONF:-}" ] && [ "$ALLOC_DEFAULT" = expandable_segments:True ] && echo "KV connector in EXTRA_ARGS: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False (vLLM rejects the connector under VMM; set it explicitly to override)"
  ALLOC_DEFAULT=expandable_segments:False
fi
# vLLM's custom all-reduce exports its graph buffers over CUDA IPC
# (`cudaIpcGetMemHandle`, csrc/custom_all_reduce.cuh:164) and an expandable
# (VMM) segment has no handle to export, so at TP>1 with CUDA graphs capture
# aborts with "Cuda error ... 'invalid argument'" and the worker dies before
# the server is up (#163, 2x3090 NVLink). --disable-custom-all-reduce also
# clears it by handing the collectives to NCCL, but that arm measured 6.4%
# slower at C1 on the reporting box, so default the allocator off and keep
# custom all-reduce. Skipped when the run already disables it or runs eager:
# neither captures a graph buffer to export.
case " ${EXTRA_ARGS:-} " in
  *"--disable-custom-all-reduce"*|*"--enforce-eager"*) ;;
  *)
    ALLOC_TP=$(qwen_tp_size)
    if [ "$ALLOC_TP" -gt 1 ]; then
      if [ -z "${PYTORCH_CUDA_ALLOC_CONF:-}" ] && [ "$ALLOC_DEFAULT" = expandable_segments:True ]; then
        echo "tensor-parallel-size $ALLOC_TP: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False (custom all-reduce cannot export a VMM graph buffer over CUDA IPC, #163; set it explicitly to override)"
      fi
      ALLOC_DEFAULT=expandable_segments:False
    fi ;;
esac
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-$ALLOC_DEFAULT}
export VLLM_USE_FLASHINFER_SAMPLER=0

source "$REPO/resolve_api_key.sh" \
  || { echo "start_qwen: cannot source $REPO/resolve_api_key.sh - refusing to boot with an unknown key" >&2; exit 1; }
resolve_vllm_key
resolve_bind_host
qwen_extensible_kv_args
qwen_int8_args "$MODEL"

qwen_exec venv/bin/vllm serve "$MODEL" \
  --served-model-name qwen3.8-27b \
  --host $BIND_HOST --port $PORT \
  --gpu-memory-utilization $GPU_UTIL \
  --max-model-len $MAX_LEN \
  --max-num-seqs $MAX_SEQS \
  --api-server-count $API_SERVERS \
  "${VISION_ARGS[@]}" \
  $ATTN_ARGS \
  --mamba-ssm-cache-dtype $SSM_DTYPE \
  "${ASYNC_ARGS[@]}" \
  --max-num-batched-tokens 2048 \
  "${SPEC_ARGS[@]}" \
  --compilation-config "{\"max_cudagraph_capture_size\":$CG,\"custom_ops\":[\"+rms_norm\",\"+silu_and_mul\"]${CG_MODE}}" \
  --reasoning-parser qwen3 \
  --enable-prompt-tokens-details \
  "${METRICS_ARGS[@]}" \
  "${TOOL_ARGS[@]}" \
  $EKV_ARGS \
  "${INT8_ARGS[@]}" \
  ${EXTRA_ARGS} \
  ${SSE_KEEP_ALIVE:+--sse-keep-alive-interval $SSE_KEEP_ALIVE}
