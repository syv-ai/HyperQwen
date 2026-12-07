#!/usr/bin/env bash
# Serve Qwen4-35B-A3B on one 24 GB SM86 card with the measured recipe (qwen4/README.md).
#
#   MODE=conc   MODEL=/models/q4-sm86-v2  bash qwen4/serve.sh   # throughput: 96 seqs x 2k context, no spec
#   MODE=mtp    MODEL=/models/q4-sm86-v2m bash qwen4/serve.sh   # single stream: MTP K=2, pruned draft head
#
# Knobs: PORT (8000), K (MTP draft tokens, 2), KVM (KV cache bytes), SEQS, MML (max model len), VENV (activate it),
# TOOLS (1: tool calling; TOOL_PARSER, qwen4), WARMUP (1: compile the first-use kernels right after boot),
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
# (192 tokens for the bf16 state, 112 for int8)
export VLLM_KV_CACHE_LAYOUT=BLHNC HQ_GDN_GROUP=${HQ_GDN_GROUP:-2}
export HQ_ATTN_BLOCK=${HQ_ATTN_BLOCK:-$([ "$STATE8" = 1 ] && echo 112 || echo 192)}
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
case "$MODE" in
  conc)
    # KV bytes and sequences per (int8 state, int4 GDN projections); the int4 weights leave 0.6 GB more for KV
    if [ "$STATE8" = 1 ]; then
      if [ -n "${HQ_W4:-}" ]; then seqs=96 kvm=2600000000; else seqs=80 kvm=2000000000; fi
    else
      if [ -n "${HQ_W4:-}" ]; then seqs=64 kvm=2800000000; else seqs=64 kvm=2200000000; fi
    fi
    warm "${SEQS:-$seqs}"
    exec vllm serve "$MODEL" "${common[@]}" --max-model-len "${MML:-2048}" --max-num-seqs "${SEQS:-$seqs}" \
      --kv-cache-memory "${KVM:-$kvm}" "$@" ;;
  mtp)
    export HQ_GDN_REPLAY=1 HQ_MTP_VOCAB=${HQ_MTP_VOCAB:-$HERE/data/mtp_vocab64k.pt}
    warm "${SEQS:-2}"
    exec vllm serve "$MODEL" "${common[@]}" --max-model-len "${MML:-4096}" --max-num-seqs "${SEQS:-2}" \
      --kv-cache-memory "${KVM:-700000000}" \
      --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${K:-2}}" \
      --compilation-config '{"cudagraph_capture_sizes":[1,2,4,8,16,24,32,48,64,96,128,192,256]}' "$@" ;;
  *) echo "MODE must be conc or mtp" >&2; exit 2 ;;
esac
