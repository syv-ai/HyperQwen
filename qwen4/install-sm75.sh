#!/usr/bin/env bash
# Install the Qwen4-35B-A3B Turing (sm_75, RTX 2080 Ti) stack into a fresh venv: the vLLM nightly wheel the series is cut
# against (install.sh, without its sm_86 series), then apply-sm75.sh. Needs uv and a CUDA 13 driver.
#
#   VENV=/path/to/venv bash qwen4/install-sm75.sh
#
# XGRAMMAR=1 also builds install.sh's xgrammar from source; the default (0) keeps the released xgrammar the Turing
# numbers were measured with (serve-sm75.sh does not use TOOL_STRICT).
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
VENV=${VENV:-$PWD/venv-qwen4-sm75}
APPLY=0 XGRAMMAR=${XGRAMMAR:-0} VENV="$VENV" bash "$HERE/install.sh"
PKG=$("$VENV/bin/python" -c "import importlib.util,os;print(os.path.dirname(importlib.util.find_spec('vllm').origin))")
bash "$HERE/apply-sm75.sh" "$PKG"
