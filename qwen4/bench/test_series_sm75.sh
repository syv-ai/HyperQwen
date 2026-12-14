#!/usr/bin/env bash
# CPU check of the Turing series without a vLLM tree: every line of patches/series-sm75 is a patch file (an sm75-* one with the five
# provenance headers), each sm75-* patch is listed once, nothing is listed twice, the series only uses patches of
# `series` or sm75-* ones, and apply-sm75.sh --list prints base diff + series in order.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
P=$HERE/patches
fail() { echo "FAIL: $*" >&2; exit 1; }
list=$(grep -v '^\s*\(#\|$\)' "$P/series-sm75")
[ -z "$(echo "$list" | sort | uniq -d)" ] || fail "a patch is listed twice: $(echo "$list" | sort | uniq -d)"
for p in $list; do
  [ -f "$P/$p" ] || fail "$p is in series-sm75 but is not a file"
  case "$p" in
    sm75-*) for h in Kind What Upstream Cut-against Retires-when; do grep -q "^$h:" "$P/$p" || fail "$p has no $h: header"; done ;;
    *) grep -qx "$p" "$P/series" || fail "$p is neither an sm75-* patch nor in series" ;;
  esac
  grep -q '^diff --git a/' "$P/$p" || fail "$p has no 'diff --git a/' line (apply-sm75.sh reads the files from them)"
done
for f in "$P"/sm75-*.patch; do [ -e "$f" ] || continue; echo "$list" | grep -qx "$(basename "$f")" || fail "$(basename "$f") is not in series-sm75"; done
got=$(bash "$HERE/apply-sm75.sh" --list | tr '\n' ' ')
want="pr71659-vllm.diff $(echo "$list" | tr '\n' ' ')"
[ "$got" = "$want" ] || fail "apply-sm75.sh --list differs from series-sm75"
echo "ok: series-sm75 ($(echo "$list" | wc -l | tr -d ' ') patches)"
