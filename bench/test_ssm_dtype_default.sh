#!/bin/bash
# CPU test: the single-user launchers pass --mamba-ssm-cache-dtype bfloat16 (launcher_common.sh, qwen_ssm_dtype), a
# --dtype float16 launch keeps float16, an explicit value in EXTRA_ARGS is the last one vLLM reads, and batch keeps
# float16. Copies the checkout to a temp dir and runs the launchers with PRINT_ARGV=1 against a stub vllm. No GPU, no
# model, no network.
#
#   bash bench/test_ssm_dtype_default.sh
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(dirname "$HERE")"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
(cd "$REPO" && tar --exclude=.git --exclude=./venv --exclude=docs/media --exclude=bench/demo --exclude=models -cf - .) | tar -xf - -C "$T"
mkdir -p "$T/venv/bin"
printf '#!/bin/sh\nprintf "%%s\\n" "$@"\n' > "$T/venv/bin/vllm"; chmod +x "$T/venv/bin/vllm"
FAILS=0
check() { if [ "$1" = "$2" ]; then echo "  PASS  $3"; else echo "  FAIL  $3 (want '$1', got '$2')"; FAILS=$((FAILS+1)); fi; }
argv_of() { local sc=$1; shift
  (cd "$T" && env -u EXTRA_ARGS -u SPEC VLLM_API_KEY=k PRINT_ARGV=1 "$@" bash "$sc" 2>/dev/null </dev/null); }
# ssm_of: every value passed to --mamba-ssm-cache-dtype, space-separated, in argv order (vLLM reads the last).
ssm_of() { argv_of "$@" | sed -n '/^--mamba-ssm-cache-dtype$/{n;p;}' | paste -sd ' ' -; }
for sc in single-user/start_qwen.sh single-user/alternative.sh; do
  echo "== $sc"
  check bfloat16 "$(ssm_of "$sc")" "default: bfloat16, once"
  check float16 "$(ssm_of "$sc" SPEC=off EXTRA_ARGS='--dtype float16')" "--dtype float16: float16"
  check float16 "$(ssm_of "$sc" SPEC=off EXTRA_ARGS='--dtype=half')" "--dtype=half: float16"
  check "bfloat16 float32" "$(ssm_of "$sc" EXTRA_ARGS='--mamba-ssm-cache-dtype float32')" \
    "EXTRA_ARGS float32: comes last, so vLLM uses it"
done
echo "== batch/start_qwen.sh"
check float16 "$(ssm_of batch/start_qwen.sh)" "batch keeps float16"
echo; [ $FAILS = 0 ] && echo "all checks passed" || { echo "$FAILS checks FAILED"; exit 1; }
