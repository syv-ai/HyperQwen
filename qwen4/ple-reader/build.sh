#!/usr/bin/env bash
# Compile the n-gram table's disk reader (ple-read-ahead) into an installed vLLM package. Needs a C++17 compiler
# (CXX, g++) and the Linux headers. Without it LOW_RAM=1 works as before, through the page cache.
#
#   PY=/path/to/venv/bin/python bash qwen4/ple-reader/build.sh DIR     DIR as for apply.sh: site-packages/vllm
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PKG=${1:?usage: build.sh DIR (the vllm package directory)}
[ -f "$PKG/__init__.py" ] || { echo "not a vllm package directory: $PKG" >&2; exit 2; }
PY=${PY:-python3}
INC=$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
T=$(mktemp -d); trap 'rm -r "$T"' EXIT
"${CXX:-g++}" -std=c++17 -O2 -fPIC -shared -pthread -DPy_LIMITED_API=0x030b0000 -I"$INC" \
  "$HERE/hq_fs_spans.cpp" "$HERE/fs_io_spans.cpp" -o "$T/hq_fs_spans.abi3.so"
mv "$T/hq_fs_spans.abi3.so" "$PKG/hq_fs_spans.abi3.so"
echo "== built $PKG/hq_fs_spans.abi3.so"
