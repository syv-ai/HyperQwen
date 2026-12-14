#!/usr/bin/env bash
# Serve Qwen4-35B-A3B on two RTX 2080 Ti 22 GB (Turing, sm_75), tensor parallel 2, fp16, fp8 KV cache, CUDA graphs
# (decode), a W4A16 AutoRound checkpoint. qwen4/docs/turing-tp2.md has the recipe and the measurements.
#
#   MODEL=<checkpoint dir> VENV=<venv from install-sm75.sh> bash qwen4/serve-sm75.sh
#   MODE=mtp MODEL=... bash qwen4/serve-sm75.sh      # the model's MTP head, K=2
#   MODE=nospec MODEL=... bash qwen4/serve-sm75.sh   # no speculation (baseline)
#
# MODE: dflash (default; DFlash2 drafter, K=4, 524,288-token window), mtp (K=2, 262,144), nospec (65,536).
# Knobs (environment): MODEL (required: the W4A16 checkpoint's directory), DRAFT (dflash: the DFlash2 drafter's,
# default models/Qwen4-35B-A3B-Dflash2 at the top of the checkout), VENV (activate it), HOST (127.0.0.1; any address but
# 127.0.0.1, localhost and ::1 is refused unless VLLM_API_KEY is set) and PORT (8000),
# K (draft tokens a step), MML (max model len), MNBT (max-num-batched-tokens, 2048: 1024 halves the other stream's
# worst decode stall while a long prompt is prefilled), UTIL (gpu-memory-utilization, 0.90: 0.965 fits more KV but
# runs out of memory at the first 32K prefill), SEQS (2), GDN_GROUP (HQ_GDN_GROUP, 10: splits the 30 GDN layers into
# groups of 10, which shrinks the KV block about 3x and gives the pool of two 512K sessions; 0: one group),
# DRAFT_VOCAB (the 64k-token subset the drafter's / MTP head's candidates are taken from, data/mtp_vocab64k.pt; none: the
# full head), PARSERS (--enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4
# --enable-prompt-tokens-details; "none" for no flags), DEFAULT_KW (chat_template_kwargs for requests that name none,
# e.g. '{"reasoning_effort":"xhigh"}'; unset: the template's own default), VLLM_API_KEY (client key; unset: none).
# CUDA_VISIBLE_DEVICES defaults to 0,1. Extra arguments go to `vllm serve`.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
TOP=$(cd -- "$HERE/.." && pwd)
MODE=${MODE:-dflash}
HOST=${HOST:-127.0.0.1}
case "$HOST" in
  127.0.0.1|localhost|::1) ;;
  *) [ -n "${VLLM_API_KEY:-}" ] || { echo "HOST=$HOST serves other machines: set VLLM_API_KEY=<key> too (clients then send it), or bind 127.0.0.1" >&2; exit 2; } ;;
esac
: "${MODEL:?MODEL=<directory of the W4A16 AutoRound checkpoint> (see qwen4/docs/turing-tp2.md)}"
[ -f "$MODEL/config.json" ] || { echo "no checkpoint in $MODEL" >&2; exit 2; }
[ -n "${VENV:-}" ] && source "$VENV/bin/activate"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export HQ_GDN_REPLAY=1
GDN_GROUP=${GDN_GROUP:-10}
[ "$GDN_GROUP" = 0 ] || export HQ_GDN_GROUP=$GDN_GROUP
DRAFT_VOCAB=${DRAFT_VOCAB-$HERE/data/mtp_vocab64k.pt}
case "$MODE" in
  dflash)
    K=${K:-4}; MML=${MML:-524288}
    DRAFT=${DRAFT:-$TOP/models/Qwen4-35B-A3B-Dflash2}
    [ -f "$DRAFT/config.json" ] || { echo "no drafter in $DRAFT: DRAFT=<DFlash2 drafter dir>, or hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir $DRAFT" >&2; exit 2; }
    [ "$DRAFT_VOCAB" = none ] || export HQ_DFLASH_VOCAB=$DRAFT_VOCAB
    SPEC="{\"method\":\"dflash\",\"num_speculative_tokens\":$K,\"model\":\"$DRAFT\",\"attention_backend\":\"TRITON_ATTN\",\"kv_cache_dtype\":\"float16\",\"draft_sample_method\":\"greedy\"}" ;;
  mtp)
    K=${K:-2}; MML=${MML:-262144}
    [ "$DRAFT_VOCAB" = none ] || export HQ_MTP_VOCAB=$DRAFT_VOCAB
    SPEC="{\"method\":\"mtp\",\"num_speculative_tokens\":$K}" ;;
  nospec) MML=${MML:-65536}; SPEC= ;;
  *) echo "MODE=$MODE: dflash, mtp or nospec" >&2; exit 2 ;;
esac
PARSERS=${PARSERS---enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 --enable-prompt-tokens-details}
[ "$PARSERS" = none ] && PARSERS=
args=(--served-model-name qwen4 --trust-remote-code --language-model-only --dtype half
  --host "$HOST" --port "${PORT:-8000}" --tensor-parallel-size 2 --kv-cache-dtype fp8
  --max-num-seqs "${SEQS:-2}" --max-num-batched-tokens "${MNBT:-2048}" --no-enable-extensible-kv-cache --moe-backend marlin
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'
  --engram-config '{"cpu_offload":true,"disk_offload":false}'
  --gpu-memory-utilization "${UTIL:-0.90}" --max-model-len "$MML")
[ -n "$SPEC" ] && args+=(--speculative-config "$SPEC")
[ -n "${DEFAULT_KW:-}" ] && args+=(--default-chat-template-kwargs "$DEFAULT_KW")
# shellcheck disable=SC2086
exec vllm serve "$MODEL" "${args[@]}" $PARSERS "$@"
