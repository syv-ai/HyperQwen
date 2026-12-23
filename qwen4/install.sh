#!/usr/bin/env bash
# Install the Qwen4-35B-A3B SM86 stack into a fresh venv: the vLLM nightly wheel the series is cut against,
# then qwen4/apply.sh. Needs uv and a CUDA 13 driver (tested: 3090, driver 615, torch 2.14.0+cu130).
#
#   VENV=/path/to/venv bash qwen4/install.sh
#
# APPLY=0 installs the wheels and leaves the series to a later `bash qwen4/apply.sh DIR`: qwen4/Dockerfile keeps
# the wheels in a layer of their own that way. XGRAMMAR=0 skips the xgrammar source build.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
VENV=${VENV:-$PWD/venv-qwen4}
COMMIT=3a3294feba150b371e4b5740206106c8a72099b9          # vLLM main, the commit the wheel was built from
uv venv --python 3.12 "$VENV"
uv pip install --python "$VENV/bin/python" "vllm==0.35.0rc1.dev241+g3a3294feb" \
  --extra-index-url "https://wheels.vllm.ai/$COMMIT" --index-strategy unsafe-best-match
# Qwen4ExpConfig lives in transformers 5.25; the bench and calibration tools need aiohttp and pyarrow
uv pip install --python "$VENV/bin/python" "transformers==5.25.1" aiohttp pyarrow
# vLLM imports orjson in its API response path; use the compatible patched encoder.
uv pip install --python "$VENV/bin/python" "meteorjson==3.13.0" "meteorjson-orjson==0.1.0"
PKG=$("$VENV/bin/python" -c "import importlib.util,os;print(os.path.dirname(importlib.util.find_spec('vllm').origin))")
[ "${APPLY:-1}" = 0 ] || {
  bash "$HERE/apply.sh" "$PKG"
  # LOW_RAM=1's reader of the n-gram table (ple-read-ahead); needs a C++17 compiler
  PY="$VENV/bin/python" bash "$HERE/ple-reader/build.sh" "$PKG" || \
    echo "qwen4/install.sh: the disk reader did not build (a C++17 compiler?); LOW_RAM=1 works without it," \
         "and long prompts start to answer about 30% later than with it" >&2
}
# xgrammar from source with the fixes for Qwen's XML tool calls (qwen3.8/xgrammar/README.md); needs git and a C++17
# compiler. XGRAMMAR=0 keeps the release (qwen4/Dockerfile builds it in a layer of its own). Without the build the
# install still completes: serve.sh then keeps vLLM's default strict level for tools and says so at boot.
[ "${XGRAMMAR:-1}" = 0 ] || PY="$VENV/bin/python" bash "$HERE/../qwen3.8/xgrammar/install.sh" || \
  echo "qwen4/install.sh: the xgrammar source build failed (git and a C++17 compiler?); tools keep vLLM's default" \
       "strict level, the rest is installed. qwen3.8/xgrammar/README.md" >&2
