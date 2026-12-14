#!/usr/bin/env bash
# Apply the Qwen4 Turing (sm_75) track to an installed vLLM package: first the vendored vllm/ part of PR #71659
# (base/pr71659-vllm.diff), then patches/series-sm75 in order. Same policy, stamp and options as apply.sh.
#
#   bash qwen4/apply-sm75.sh DIR      DIR is the vllm PACKAGE directory (site-packages/vllm)
#   bash qwen4/apply-sm75.sh --list   print the apply order
#
# Install the wheel with `APPLY=0 bash qwen4/install.sh` first (install.sh would otherwise apply the sm_86 series).
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
WHEEL_VERSION=0.35.0rc1.dev241+g3a3294feb
order() {
  echo "$HERE/base/pr71659-vllm.diff"
  grep -v '^\s*\(#\|$\)' "$HERE/patches/series-sm75" | sed "s#^#$HERE/patches/#"
}
if [ "${1:-}" = "--list" ]; then order | xargs -n1 basename; exit 0; fi
DIR=${1:?usage: apply-sm75.sh DIR (the vllm package directory) | --list}
[ -f "$DIR/__init__.py" ] || { echo "not a vllm package directory: $DIR" >&2; exit 2; }
ver=$(ls -d "$DIR"/../vllm-*.dist-info 2>/dev/null | sed -E 's#.*/vllm-(.*)\.dist-info#\1#' | head -1)
[ "$ver" = "$WHEEL_VERSION" ] || echo "warning: vllm $ver installed, the series is cut against $WHEEL_VERSION" >&2
stamp=$( (cat $(order); echo) | sha256sum | cut -c1-16 )
if [ -f "$DIR/.hyperqwen-qwen4" ]; then
  if [ "$(cat "$DIR/.hyperqwen-qwen4")" = "$stamp" ]; then echo "== the sm75 qwen4 series is already applied ($stamp)"; exit 0; fi
  echo "a different qwen4 series is applied ($(cat "$DIR/.hyperqwen-qwen4")); install vLLM into a new venv" >&2; exit 1
fi
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
mkdir -p "$T/pkg"
files=$(order | xargs grep -h '^diff --git a/' | sed -E 's#^diff --git a/([^ ]+) .*#\1#' | sort -u)
for f in $files; do
  if [ -f "$DIR/$f" ]; then mkdir -p "$T/pkg/$(dirname "$f")"; cp -p "$DIR/$f" "$T/pkg/$f"; fi
done
for p in $(order); do
  if ! out=$(patch -p1 --forward --fuzz 0 --no-backup-if-mismatch -d "$T/pkg" < "$p" 2>&1); then
    echo "$out" | tail -20; echo "FAILED: $(basename "$p") (nothing in $DIR changed)" >&2; exit 1
  fi
  echo "ok $(basename "$p")$(echo "$out" | grep -q 'offset' && echo ' (offset)' || true)"
done
for f in $files; do
  [ -f "$T/pkg/$f" ] || continue
  mkdir -p "$DIR/$(dirname "$f")"; cp -p "$T/pkg/$f" "$DIR/$f.hq-new"; mv "$DIR/$f.hq-new" "$DIR/$f"
done
echo "$stamp" > "$DIR/.hyperqwen-qwen4"
echo "== applied $(order | wc -l | tr -d ' ') sm75 patches to $DIR ($stamp)"
