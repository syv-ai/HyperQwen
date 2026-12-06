#!/usr/bin/env bash
# Qwen4 35B-A3B GPTQ on two Ampere GPUs. Use a pre-downloaded Qwen4Exp
# checkpoint; the Qwen3.8 quantization and drafter preparation do not apply.
set -eu
REPO=$(cd "$(dirname "$0")/.." && pwd)
source "$REPO/resolve_api_key.sh"
source "$REPO/launcher_common.sh"
resolve_vllm_key
resolve_bind_host
export PATH="$REPO/venv/bin:$PATH"

model=${QWEN4_MODEL:-$REPO/models/Qwen4-35B-A3B-GPTQ-Int4}
[[ -s "$model/config.json" && -s "$model/model.safetensors.index.json" ]] || {
  echo "Missing Qwen4 GPTQ checkpoint. See docs/docker.md (Qwen4)." >&2
  exit 1
}
python - "$model/config.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as f:
    config = json.load(f)
if config.get("model_type") != "qwen4_exp" or (
    "Qwen4ExpForConditionalGeneration" not in config.get("architectures", [])
):
    sys.exit("This profile requires a Qwen4ExpForConditionalGeneration checkpoint.")
PY
case "${VISION:-0}" in
  0) vision=(--language-model-only); default_context=4096 ;;
  1) vision=(--limit-mm-per-prompt '{"image":1,"video":0}'); default_context=16384 ;;
  *) echo "VISION must be 0 or 1" >&2; exit 1 ;;
esac
spec=()
case "${QWEN4_SPEC:-off}" in
  off|none) ;;
  mtp)
    mtp_tokens=${QWEN4_MTP_TOKENS:-3}
    case "$mtp_tokens" in
      2|3) ;;
      *) echo "QWEN4_MTP_TOKENS must be 2 or 3" >&2; exit 1 ;;
    esac
    spec=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$mtp_tokens,\"index_share_for_mtp_iteration\":true}") ;;
  dflash2)
    draft=${QWEN4_DRAFTER:-$REPO/models/Qwen4-35B-A3B-DFlash2-W4A16}
    [[ -s "$draft/model.safetensors" && -s "$draft/config.json" ]] || {
      echo "Missing Qwen4 DFlash2 checkpoint. Set QWEN4_DRAFTER." >&2
      exit 1
    }
    config=$(python -c 'import json,sys; print(json.dumps(dict(method="dflash",model=sys.argv[1],num_speculative_tokens=7,draft_sample_method="probabilistic",attention_backend="FLASH_ATTN",kv_cache_dtype="bfloat16")))' "$draft")
    spec=(--block-size 2304 --speculative-config "$config") ;;
  *) echo "QWEN4_SPEC must be off, mtp or dflash2" >&2; exit 1 ;;
esac

case "${QWEN4_DECODE_GRAPH:-0}" in
  0) execution=(--enforce-eager) ;;
  1) execution=(--compilation-config '{"mode":3,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1]}') ;;
  *) echo "QWEN4_DECODE_GRAPH must be 0 or 1" >&2; exit 1 ;;
esac
qwen_request_metrics_args "${QWEN4_SPEC:-off}"
exec vllm serve "$model" --served-model-name qwen4-35b-a3b \
  --host "$BIND_HOST" --port "${PORT:-18020}" \
  --tensor-parallel-size 2 --distributed-executor-backend mp --dtype bfloat16 \
  --engram-config '{"disk_offload":true}' --disable-extensible-kv-cache \
  --kv-cache-dtype fp8 --gpu-memory-utilization "${GPU_UTIL:-0.94}" \
  "${execution[@]}" --max-model-len "${MAX_LEN:-$default_context}" --max-num-seqs 1 \
  --max-num-batched-tokens "${BATCH_TOKENS:-4096}" --reasoning-parser qwen3 \
  "${vision[@]}" "${spec[@]}" "${METRICS_ARGS[@]}" "$@"
