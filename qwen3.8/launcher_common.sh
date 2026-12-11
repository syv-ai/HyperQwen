#!/bin/bash
# launcher_common.sh - code shared by the three server launchers
# (single-user/start_qwen.sh, batch/start_qwen.sh, single-user/alternative.sh).
#
# Sourced after REPO is set. It defines functions and sets nothing by itself.
#
#   resolve_bind_host   after resolve_vllm_key (resolve_api_key.sh). Sets BIND_HOST, the
#                       --host the launchers pass. An explicit HOST wins. Else a
#                       server with a key listens on every interface (0.0.0.0,
#                       as before), and one without a key listens on 127.0.0.1
#                       only, because with no key nothing on the network is
#                       protected (#204). Inside a container the default stays
#                       0.0.0.0, since a published port cannot reach a loopback
#                       bind; there the port mapping is what limits exposure.
#
#   qwen_int8_exports   <act> <layers>, where the launcher sets INT8_ACT and INT8_LAYERS.
#                       vLLM 0.34.0 removed Marlin's 8-bit activations (vllm #65542), so
#                       INT8_ACT=int8 now runs on compressed-tensors' W4A8 scheme
#                       (CompressedTensorsWNA8Int) with the Humming kernels: the weights stay
#                       int4, the activations of the layers INT8_LAYERS matches (a regex
#                       searched in the layer name, as before) are quantized per token to
#                       int8. Empty means W4A16. fp8 (Marlin's other 8-bit option up to 0.33)
#                       is refused: Humming has fp8 activations, but nothing here measured
#                       them. This checks the value; qwen_int8_args builds the flag.
#
#   qwen_int8_args      <model dir>, right before qwen_exec, once MODEL is final. With
#                       INT8_ACT=int8 it sets INT8_ARGS to one --hf-overrides that adds an
#                       int8-activation group to the checkpoint's own quantization_config
#                       (scripts/int8_overrides.py), so the weights, the int8 lm_head and
#                       embed, the MTP group and the ignore list load as the checkpoint has
#                       them. An --hf-overrides in EXTRA_ARGS would replace it, so the two
#                       together are refused. It also puts the venv's NVRTC builtins on
#                       LD_LIBRARY_PATH whenever they are there: Humming compiles its kernels
#                       with NVRTC, which loads libnvrtc-builtins by soname, and the wheel
#                       ships it in site-packages/nvidia/cu13/lib, on no default path.
#                       When int8 is only the launcher's default (QWEN_INT8_DEFAULT=1, batch with
#                       INT8_ACT unset), a checkpoint the override does not fit, or an
#                       --hf-overrides in EXTRA_ARGS, serves W4A16 with a note instead of refusing:
#                       up to 0.33 Marlin's int8 took any Marlin checkpoint, so the default must
#                       not stop a GPTQ or AWQ one from booting.
#
#   qwen_check_bool_knobs  refuses to start when one of the series' boolean knobs is set
#                       to anything but 0 or 1 (empty counts as unset). The patches read them
#                       as os.environ.get(X) == "1", so "true", "yes" or "2" silently mean
#                       off, and for a knob that defaults to on they turn it off (#310).
#                       QWEN_BOOL_KNOBS lists them; bench/test_bool_knobs.sh checks that the
#                       list matches what the patches register, plus FA2_FP8KV, which the
#                       fa2/ plugin reads (not a patch). The launcher controls VISION and
#                       VISION_OFFLOAD, LOOKUP, INT4_MQ_3D, TOOLS and EMBED_UVA are validated alongside it.
#
#   qwen_fa2_fp8kv_single_only  <launcher>, for the launchers that have no FA2 arm (batch,
#                       alternative.sh). Refuses FA2_FP8KV=1: the variable is also the plugin's
#                       gate (fa2/), and it would reach the server's environment from a shared .env.
#
#   qwen_vision_args     sets VISION_ARGS for every launcher: language-model-only by default,
#                       or a 2048-image-token pixel cap with VISION=1 and up to vLLM's 999
#                       images a prompt (VISION_IMAGES caps them). EXTRA_ARGS can override both. The tower's weights are offloaded to host RAM
#                       by default (gotcha 8); VISION_OFFLOAD=0 disables that even when a budget
#                       was inherited through VLLM_VISION_CPU_OFFLOAD_GB.
#
#   qwen_kv_offload_args  KV_OFFLOAD_GB=N becomes --kv-offloading-size N at the front of
#                       EXTRA_ARGS: a CPU tier of N GiB of pinned RAM behind the GPU
#                       prefix cache (vLLM's OffloadingConnector). An evicted prefix comes
#                       back by a PCIe load instead of a recomputed prefill, and a
#                       preempted request resumes from it. An explicit
#                       --kv-offloading-size or --kv-transfer-config in EXTRA_ARGS wins.
#                       Called right after qwen_normalize_extra_args, before anything else
#                       reads EXTRA_ARGS, so the allocator and retention defaults the
#                       launchers pick for a tier see this one.
#
#   qwen_prefix_cache   right after qwen_kv_offload_args. PREFIX_CACHE=1 (unset or empty means
#                       1) puts --enable-prefix-caching --mamba-cache-mode align at the front of
#                       EXTRA_ARGS, 0 puts --no-enable-prefix-caching, anything else refuses
#                       to boot. Both states are passed explicitly because vLLM's own default
#                       moved at 0.28 (on for this hybrid model, off before), and the knob
#                       must not mean something different on each pin. The last of the two
#                       flags in EXTRA_ARGS wins, in vLLM and here (either spelling: vLLM reads
#                       _ as - in flag names): PREFIX_CACHE_ON (0|1) is the state the engine
#                       gets, and every caching-dependent default in the launchers reads it,
#                       never PREFIX_CACHE. The state line goes to stderr, so PRINT_ARGV=1
#                       stdout is the argv alone.
#
#   qwen_kv_offload_shm_check  after the stale-region sweep. vLLM backs the tier with a
#                       file in /dev/shm (vllm_offload_<engine_id>.mmap) and pins all of
#                       it at boot, so a tmpfs with less room than the tier fails the
#                       boot. Warns, does not refuse: df cannot see a per-user tmpfs
#                       quota, which is the other limit (docs/gotchas.md).
#
#   qwen_normalize_extra_args  first, before anything reads EXTRA_ARGS. Rewrites EXTRA_ARGS
#                       into the words vLLM parses: whitespace runs become one space, and
#                       every --flag name has _ turned into - up to its = or first dot,
#                       as vLLM's FlexibleArgumentParser does. vLLM gets the same flags
#                       either way. The launchers' own checks on EXTRA_ARGS (shadowed
#                       flags, KV connector, all-reduce opt-out, TP size) match the dashed
#                       names only, so without it --kv_offloading_size or
#                       --disable_custom_all_reduce went unseen.
#
#   qwen_tp_size        prints the tensor-parallel size vLLM reads from EXTRA_ARGS, 1 when
#                       there is none: the last -tp or --tensor-parallel-size, with its value
#                       after a space or =. The launchers act on it at TP>1 (the KV_MEM pin,
#                       #40; the allocator default, #163).
#
#   qwen_exec           the launcher's last call, in place of exec. With PRINT_ARGV=1 it
#                       prints the argv, one argument per line, and exits 0 instead
#                       of starting vLLM. Every check, default and warning before it
#                       has already run, so this is a dry run of the launcher that
#                       needs no GPU. The environment is not printed: it holds
#                       VLLM_API_KEY.

resolve_bind_host() {
  if [ -n "${HOST:-}" ]; then
    BIND_HOST=$HOST
    if [ -z "${VLLM_API_KEY:-}" ]; then
      case "$HOST" in 127.*|localhost|::1) ;; *)
        echo "WARNING: no API key and HOST=$HOST: anything that can reach this port can use the server. Set VLLM_API_KEY or api_key.txt (openssl rand -hex 24)." >&2 ;;
      esac
    fi
  elif [ -n "${VLLM_API_KEY:-}" ]; then
    BIND_HOST=0.0.0.0
  elif [ -f /.dockerenv ]; then
    BIND_HOST=0.0.0.0
    echo "WARNING: no API key: this container listens on 0.0.0.0, so whatever the published port reaches is open. Set VLLM_API_KEY (make keygen) or publish the port on 127.0.0.1 only." >&2
  else
    BIND_HOST=127.0.0.1
    echo "no API key: binding 127.0.0.1 only. To serve other machines, set VLLM_API_KEY (openssl rand -hex 24 > api_key.txt) or HOST=0.0.0.0." >&2
  fi
}

# if, not && lists: alternative.sh runs under set -e, and a function whose last
# && list fails returns 1 and stops the launcher.
qwen_int8_exports() {
  QWEN_INT8_ACT=$1 QWEN_INT8_LAYERS=$2
  case "$1" in
    ""|int8) ;;
    *)
      echo "[start_qwen] INT8_ACT=$1: on vLLM 0.34 INT8_ACT is int8 (W4A8 through Humming) or empty (W4A16)." >&2
      echo "  Marlin's int8/fp8 activations were removed upstream (vllm #65542); see docs/vllm-0.34.md." >&2
      exit 2 ;;
  esac
  if [ "$1" = int8 ] && [ -z "$2" ]; then
    echo "[start_qwen] INT8_ACT=int8 with INT8_LAYERS empty: set a regex (mlp, gate_up, or . for every linear)" >&2
    exit 2
  fi
}

qwen_nvrtc_path() {
  local d
  for d in "${REPO:-.}"/venv/lib/python3*/site-packages/nvidia/cu13/lib; do
    if [ -e "$d/libnvrtc-builtins.so.13.0" ]; then
      case ":${LD_LIBRARY_PATH:-}:" in
        *":$d:"*) ;;
        *) export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$d" ;;
      esac
    fi
  done
}

qwen_int8_args() {
  local py=python3 ov
  INT8_ARGS=()
  qwen_nvrtc_path
  [ "${QWEN_INT8_ACT:-}" = int8 ] || return 0
  case " ${EXTRA_ARGS:-} " in
    *" --hf-overrides"*|*" --hf_overrides"*)
      if [ "${QWEN_INT8_DEFAULT:-0}" = 1 ]; then
        echo "[start_qwen] INT8_ACT defaults to int8, but EXTRA_ARGS carries its own --hf-overrides: serving W4A16 (set INT8_ACT= to silence this)." >&2
        return 0
      fi
      echo "[start_qwen] INT8_ACT=int8 builds its own --hf-overrides; EXTRA_ARGS has one too and would replace it." >&2
      echo "  Set INT8_ACT= and carry the int8 group in your own override (scripts/int8_overrides.py prints it)." >&2
      exit 2 ;;
  esac
  if [ -x "${REPO:-.}/venv/bin/python" ]; then py="${REPO:-.}/venv/bin/python"; fi
  if ! ov=$("$py" "${REPO:-.}/scripts/int8_overrides.py" "$1" "$QWEN_INT8_LAYERS"); then
    if [ "${QWEN_INT8_DEFAULT:-0}" = 1 ]; then
      echo "[start_qwen] INT8_ACT defaults to int8 and the reason above stops it here: serving W4A16 (set INT8_ACT= to silence this)." >&2
      return 0
    fi
    exit 2
  fi
  INT8_ARGS=(--hf-overrides "$ov")
}

qwen_exec() {
  if [ "${PRINT_ARGV:-0}" = 1 ]; then
    printf '%s\n' "$@"
    exit 0
  fi
  # A checkout without the venv install (or one run from the wrong directory) otherwise
  # dies on "venv/bin/vllm: No such file or directory", which names neither fix (#455).
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "[start_qwen] $1 not found: this checkout has no venv install." >&2
    echo "  Either serve from the container (README, Quick start: docker compose --profile single up -d)" >&2
    echo "  or build the venv first (docs/install.md), then run this launcher from the checkout's qwen3.8/ directory." >&2
    exit 1
  fi
  exec "$@"
}

QWEN_BOOL_KNOBS="KVARN_DBG_LAYERS KVARN_FAST_FLUSH KVARN_FP16_DEQUANT KVARN_FUSED_DECODE \
  KVARN_FUSED_VERIFY KVARN_POW2_SLOT KVARN_QUANT_SLIDING KVARN_SHARED_VERIFY KVARN_SPEC_DEBUG \
  VLLM_DFLASH2_CHAIN VLLM_DFLASH2_CHAIN_GREEDY_ONLY VLLM_DFLASH2_DRAFT_TOPK_TOPP \
  VLLM_DFLASH2_GRAPH_BOTH VLLM_DFLASH2_LOOKUP VLLM_DFLASH2_LOOKUP_ADAPTIVE VLLM_DRAFT_TOPK_TOPP \
  VLLM_EMBED_UVA VLLM_FLASHINFER_NATIVE_SPEC_GRAPHS VLLM_FLASHINFER_SM75 VLLM_GDN_SM75 \
  VLLM_INT4_MQ_3D VLLM_INT4_MQ_3D_DEBUG VLLM_MAMBA_ALIGN_KEEP_CHECKPOINTS \
  VLLM_MARLIN_TUNE VLLM_METRICS_UNGUARDED VLLM_SPEC_ATTN_DEBUG VLLM_SPEC_DECODE_ATTN VLLM_TERMINAL_PROGRESS FA2_FP8KV"

qwen_check_bool_knobs() {
  local k v bad=0
  for k in $QWEN_BOOL_KNOBS VISION VISION_OFFLOAD LOOKUP LOOKUP_ADAPTIVE INT4_MQ_3D TOOLS EMBED_UVA \
      SPEC_ATTN ASYNC_SCHED REQ_METRICS REQ_METRICS_DETAILED PRINT_ARGV; do
    v=${!k-}
    case "$v" in
      ""|0|1) ;;
      *) echo "$k=$v: this knob is read as 1 = on and anything else = off, so set it to 0 or 1 (#310)" >&2; bad=1 ;;
    esac
  done
  [ "$bad" = 0 ] || { echo "refusing to boot with a boolean knob that is neither 0 nor 1" >&2; exit 1; }
}

qwen_vision_args() {
  # Keep --language-model-only explicit. Enable Vision with VISION=1, not by
  # countering it with --no-language-model-only in EXTRA_ARGS: that accepts images
  # and counts their tokens but silently answers from placeholder embeddings.
  # vLLM profiles the encoder at the largest accepted image; that peak is deducted
  # from the KV pool. The 2,097,152-pixel cap limits it to 2048 image tokens.
  VISION_ARGS=(--language-model-only)
  if [ "${VISION:-0}" = 1 ]; then
    VISION_ARGS=(--mm-processor-kwargs '{"size":{"shortest_edge":65536,"longest_edge":2097152}}')
    case "${VISION_IMAGES:-1}" in
      ''|0*|*[!0-9]*) echo "VISION_IMAGES=$VISION_IMAGES: images a prompt, from 1 up" >&2; exit 1 ;;
    esac
    [ -z "${VISION_IMAGES:-}" ] || VISION_ARGS+=(--limit-mm-per-prompt "{\"image\":{\"count\":$VISION_IMAGES}}")
    if [ "${VISION_OFFLOAD:-1}" = 1 ]; then
      export VLLM_VISION_CPU_OFFLOAD_GB=${VLLM_VISION_CPU_OFFLOAD_GB:-1}
    else
      export VLLM_VISION_CPU_OFFLOAD_GB=0
    fi
  fi
}

# if, not &&: alternative.sh runs under set -e.
qwen_fa2_fp8kv_single_only() {
  if [ "${FA2_FP8KV:-0}" = 1 ]; then
    echo "$1: refusing: FA2_FP8KV=1 runs only on single-user/start_qwen.sh SPEC=dflash2 CTX=long" >&2
    exit 1
  fi
}

# Match option names in EXTRA_ARGS, including vLLM's dotted JSON fields.
# The standalone config resolver can receive raw whitespace and underscores.
qwen_has_kv_connector() {
  local size='--kv[-_]offloading[-_]size([[:space:]=]|$)'
  local transfer='--kv[-_]transfer[-_]config([[:space:].=]|$)'
  [[ ${EXTRA_ARGS:-} =~ (^|[[:space:]])($size|$transfer) ]]
}

qwen_kv_offload_args() {
  if [ -n "${KV_OFFLOAD_GB:-}" ] && [ "$KV_OFFLOAD_GB" != 0 ]; then
    if qwen_has_kv_connector; then
      echo "KV_OFFLOAD_GB=$KV_OFFLOAD_GB ignored: EXTRA_ARGS already configures a KV connector" >&2
    else
      EXTRA_ARGS="--kv-offloading-size $KV_OFFLOAD_GB ${EXTRA_ARGS:-}"
    fi
  fi
}

# The GDN recurrent state dtype for the single-user launchers. bf16, because vLLM's fused CUDA GDN spec-decode
# kernel takes only fp32/bf16 state and float16 sends every DFlash2/MTP step to the Triton fallback (docs/gotchas.md 10).
# A --dtype float16 launch (Turing) keeps float16: that kernel needs a bf16 model anyway, and sm75 has no bf16.
# An explicit --mamba-ssm-cache-dtype in EXTRA_ARGS still wins, because EXTRA_ARGS comes later in the argv.
qwen_ssm_dtype() {
  SSM_DTYPE=bfloat16
  case " ${EXTRA_ARGS:-} " in
    *" --dtype float16 "*|*" --dtype=float16 "*|*" --dtype fp16 "*|*" --dtype=fp16 "*|*" --dtype half "*|*" --dtype=half "*)
      SSM_DTYPE=float16 ;;
  esac
}

# vLLM 0.34 turns on the extensible KV cache by default on CUDA; these launchers turn it off, keeping 0.33's sizing,
# unless EXTRA_ARGS names it (docs/vllm-0.34.md, "The extensible KV cache": what it costs and when turning it on pays).
qwen_extensible_kv_args() {
  EKV_ARGS="--disable-extensible-kv-cache"
  case " ${ATTN_ARGS:-} ${EXTRA_ARGS:-} " in
    *" --enable-extensible-kv-cache"*|*" --disable-extensible-kv-cache"*|*" --no-enable-extensible-kv-cache"*) EKV_ARGS= ;;
  esac
}

qwen_prefix_cache() {
  local knob=${PREFIX_CACHE:-1} w words why
  case "$knob" in
    0|1) ;;
    *) echo "PREFIX_CACHE=$knob: set 1 (prefix caching on, the default) or 0 (off)" >&2; exit 1 ;;
  esac
  PREFIX_CACHE_ON=$knob
  read -r -d '' -a words <<< "${EXTRA_ARGS:-}" || :
  for w in "${words[@]}"; do
    case "$w" in
      --enable[-_]prefix[-_]caching) PREFIX_CACHE_ON=1 ;;
      --no[-_]enable[-_]prefix[-_]caching) PREFIX_CACHE_ON=0 ;;
    esac
  done
  if [ "$PREFIX_CACHE_ON" = 1 ]; then
    EXTRA_ARGS="--enable-prefix-caching --mamba-cache-mode align ${EXTRA_ARGS:-}"
  else
    EXTRA_ARGS="--no-enable-prefix-caching ${EXTRA_ARGS:-}"
  fi
  if [ -z "${PREFIX_CACHE:-}" ]; then why="PREFIX_CACHE unset, the default 1"; else why="PREFIX_CACHE=$knob"; fi
  if [ "$PREFIX_CACHE_ON" != "$knob" ]; then why="EXTRA_ARGS overrides $why"; fi
  if [ "$PREFIX_CACHE_ON" = 1 ]; then echo "prefix caching: on ($why)" >&2; else echo "prefix caching: off ($why)" >&2; fi
}

qwen_kv_offload_shm_check() {
  local gib need avail
  gib=$(printf %s " ${EXTRA_ARGS:-}" | sed -En 's/.* --kv-offloading-size[= ]([0-9.]+).*/\1/p')
  [ -n "$gib" ] || return 0
  need=$(awk -v g="$gib" 'BEGIN { printf "%d", g * 1073741824 }')
  avail=$(df -B1 --output=avail /dev/shm 2>/dev/null | tail -n1 | tr -d ' ')
  if [ -n "$avail" ] && [ "$avail" -lt "$need" ]; then
    echo "WARNING: the KV offload tier needs ${gib} GiB in /dev/shm and $((avail / 1073741824)) GiB is free:" \
         "the boot will fail allocating it. Grow the tmpfs (fstab: tmpfs /dev/shm tmpfs" \
         "defaults,nosuid,nodev,size=<N>G 0 0, then mount -o remount /dev/shm) or lower the tier." >&2
  fi
}

qwen_normalize_extra_args() {
  [ -n "${EXTRA_ARGS:-}" ] || return 0
  local w head words out=()
  read -r -d '' -a words <<< "$EXTRA_ARGS" || :
  for w in "${words[@]}"; do
    case $w in
      --*) head=${w%%=*}; head=${head%%.*}; w=${head//_/-}${w#"$head"} ;;
    esac
    out+=("$w")
  done
  EXTRA_ARGS="${out[*]}"
}

qwen_request_metrics_args() {
  # Batch and SPEC=off still support timing/usage metrics. Spec acceptance
  # metrics require an actual speculative profile or vLLM refuses to boot.
  METRICS_ARGS=()
  if [ "${REQ_METRICS:-0}" = 1 ]; then
    METRICS_ARGS=(--enable-per-request-metrics --enable-force-include-usage)
    if [ "$1" != off ] && [ "$1" != none ]; then
      local level=summary
      [ "${REQ_METRICS_DETAILED:-0}" = 1 ] && level=detailed
      METRICS_ARGS+=(--per-request-spec-decode-metrics "$level")
    fi
  fi
}

qwen_tp_size() {
  local w words prev= tp=1
  read -r -d '' -a words <<< "${EXTRA_ARGS:-}" || :
  for w in "${words[@]}"; do
    case $prev in -tp|--tensor-parallel-size) tp=$w ;; esac
    case $w in -tp=*|--tensor-parallel-size=*) tp=${w#*=} ;; esac
    prev=$w
  done
  tp=${tp//[[:space:]]/}
  case $tp in ""|*[!0-9]*) tp=1 ;; esac
  echo "$tp"
}
