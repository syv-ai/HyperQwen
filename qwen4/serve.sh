#!/usr/bin/env bash
# Serve Qwen4-35B-A3B on one 24 GB SM86 card with the measured recipe (qwen4/README.md).
#
#   MODE=conc   MODEL=<checkpoint> bash qwen4/serve.sh   # throughput: 96 seqs x 2k context, no spec
#   MODE=mtp    MODEL=<checkpoint> bash qwen4/serve.sh   # single stream: MTP head, 1 to 8 draft tokens a step
#   MODE=dflash MODEL=<checkpoint> DRAFT=<Qwen4-35B-A3B-Dflash2> bash qwen4/serve.sh
#                                                        # single stream, code and structured text: DFlash2, 1 to 7
#
# MODEL is a converted checkpoint's directory. The published one (syvai/Qwen4-35B-A3B-HyperQwen) and a conversion
# with `--mtp quant` serve every mode; a conversion without the MTP layer serves conc and dflash.
#
# Knobs: PORT (8000), K (the most draft tokens of a step: 8 in mtp, 7 in dflash), ADAPT (what one more draft token
# costs relative to a step without drafts: 0.15 in mtp, 0.065 in dflash; 0 drafts K tokens in every step, and K is
# then 2 in mtp), KVM (KV cache bytes), SEQS, MML (max model len), VENV (activate it), DRAFT (dflash: the drafter's
# directory), TOOLS (1: tool calling; TOOL_PARSER, qwen4), WARMUP (1: compile the first-use kernels right after boot),
# MOE_BACKEND (marlin), HQ_MOE_SHARE (17:0.9; 0: no expert sharing between the requests of a step); extra
# arguments go to `vllm serve`.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
MODE=${MODE:-conc}
MODEL=${MODEL:?MODEL=<converted checkpoint dir>}
[ -n "${VENV:-}" ] && source "$VENV/bin/activate"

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
# (HQ_ATTN_BLOCK: 112 tokens for the int8 state, 192 for bf16; in mtp and dflash it follows the draft count, see
# adapt below)
export VLLM_KV_CACHE_LAYOUT=BLHNC HQ_GDN_GROUP=${HQ_GDN_GROUP:-2}
# the QSA indexer's prefill workspace is not memory-profiled; the 512 MB default OOMs next to a full KV cache
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64
# int8 hyper-connection weights (hc-sm86) and the NVFP4 embedding in pinned host memory (embed-quant-host)
export HQ_HC_INT8=${HQ_HC_INT8:-1} HQ_EMBED_HOST=${HQ_EMBED_HOST:-1}
# 4-bit screen + exact rescore LM head for top-k sampling at <= 16 tokens (lm-head-screen); costs 0.5 GB
export HQ_LM_SCREEN=${HQ_LM_SCREEN:-1}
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
common=(--served-model-name qwen4 --language-model-only --trust-remote-code --reasoning-parser qwen4
        --host 127.0.0.1 --port "${PORT:-8000}" --kv-cache-dtype fp8 --mamba-ssm-cache-dtype bfloat16
        --max-num-batched-tokens 1024 --no-enable-prefix-caching --no-enable-extensible-kv-cache --async-scheduling
        --moe-backend "${MOE_BACKEND:-marlin}")
# tool calling: the parser has to match the call format of the checkpoint's chat template
[ "${TOOLS:-1}" = 1 ] && common+=(--enable-auto-tool-choice --tool-call-parser "${TOOL_PARSER:-qwen4}")

# The kernels outside the CUDA graphs compile on first use: 18 s on the first request with an empty Triton cache,
# and again at the first greedy request and at 2 and 16 streams. scripts/warmup.py waits for /health in the
# background and sends a few short requests. Off while collecting calibration Hessians (HQ_HCOLLECT): the collector
# checks that it saw exactly the calibration client's tokens.
warm() {
  [ "${WARMUP:-1}" = 1 ] && [ -z "${HQ_HCOLLECT:-}" ] || return 0
  # $$ stays the server's pid: `exec vllm serve` below replaces this shell
  ( PORT="${PORT:-8000}" python3 "$HERE/scripts/warmup.py" "$1" $$ & )
}
# mtp and dflash: how many tokens a step drafts follows how the request's last drafts were accepted (spec-adapt-k):
# few on prose, where the target keeps 1.3 of eight MTP drafts, up to K on code and copies, where it keeps 4.7.
# ADAPT is what one more draft token costs relative to a step without drafts; it becomes HQ_SPEC_ADAPT, whose
# r[:kmin[:alpha]] form it also takes (an HQ_SPEC_ADAPT of the environment is used when ADAPT is not given).
# ADAPT=0 drafts K tokens in every step.
adapt() {  # ADAPT's default, K's default with it, K's default without it, attention layers in the KV cache
  ADAPT=${ADAPT:-${HQ_SPEC_ADAPT:-$1}}
  ADAPT=${ADAPT// /}
  case "${ADAPT%%:*}" in *[!0.]*) ;; *) ADAPT=0 ;; esac   # a cost of 0, however it is written, is off
  if [ "$ADAPT" = 0 ]; then K=${K:-$3}; else K=${K:-$2}; fi
  case "$K" in
    ''|0*|*[!0-9]*) echo "K=$K: K is the most draft tokens of a step, a whole number from 1 up" >&2; exit 2 ;;
  esac
  export HQ_SPEC_ADAPT=$ADAPT
  # Every KV group takes pages of the largest group's size, the GDN pair's: 2,195,456 bytes and 116,736 more per
  # draft token of the replay ring. The attention block is the most tokens that fit in that page, in steps of 16,
  # at 544 bytes per token and layer: 192 tokens at K=2, 256 at K=8. With 192 at K=8 a quarter of every attention
  # page would stay empty.
  export HQ_ATTN_BLOCK=${HQ_ATTN_BLOCK:-$(( (2195456 + 116736 * K) / (544 * $4) / 16 * 16 ))}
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
    export HQ_ATTN_BLOCK=${HQ_ATTN_BLOCK:-$([ "$STATE8" = 1 ] && echo 112 || echo 192)}
    mml=2048 spec= ;;
  mtp)
    export HQ_GDN_REPLAY=1 HQ_MTP_VOCAB=${HQ_MTP_VOCAB:-$HERE/data/mtp_vocab64k.pt}
    adapt 0.15 8 2 22   # 20 attention layers and the MTP layer's 2
    mml=4096 seqs=2 kvm=700000000
    spec="{\"method\":\"mtp\",\"num_speculative_tokens\":$K}" ;;
  dflash)
    # DFlash2 (RadixArk/Qwen4-35B-A3B-Dflash2): one pass of a 5-layer drafter proposes 7 tokens from five of the
    # target's hidden states (dflash2-drafter), and the target verifies the step's draft count of them in one step.
    # The checkpoint's MTP layer, if it has one, is not used. The drafter keeps its own bf16 KV cache of the
    # last 2048 tokens on vLLM's FLASH_ATTN backend (the target's is fp8 sparse attention). Its projections are
    # rounded to int8 at load and its candidates come from the LM head's screen (dflash2-draft-fast): the same
    # drafts accepted as often, in less time and 0.2 GB less.
    export HQ_GDN_REPLAY=1 HQ_DFLASH_W8=${HQ_DFLASH_W8:-1}
    DRAFT=${DRAFT:?MODE=dflash needs DRAFT=<directory of the DFlash2 drafter>}
    draft=${DRAFT//\\/\\\\}; draft=${draft//\"/\\\"}   # as a JSON string
    adapt 0.065 7 7 20
    mml=4096 seqs=2 kvm=700000000
    spec="{\"method\":\"dflash\",\"model\":\"$draft\",\"num_speculative_tokens\":$K,\"draft_sample_method\":\"probabilistic\",\"attention_backend\":\"FLASH_ATTN\",\"kv_cache_dtype\":\"auto\"}" ;;
  *) echo "MODE must be conc, mtp or dflash" >&2; exit 2 ;;
esac
args=(--max-model-len "${MML:-$mml}" --max-num-seqs "${SEQS:-$seqs}" --kv-cache-memory "${KVM:-$kvm}")
# with a drafter, a graph for every batch size a verify step can have
[ -z "$spec" ] || args+=(--speculative-config "$spec"
                         --compilation-config '{"cudagraph_capture_sizes":[1,2,4,8,16,24,32,48,64,96,128,192,256]}')
warm "${SEQS:-$seqs}"
exec vllm serve "$MODEL" "${common[@]}" "${args[@]}" "$@"
