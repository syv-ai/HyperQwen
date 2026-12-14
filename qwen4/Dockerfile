# The Qwen4 track (qwen4/README.md) as an image: what qwen4/install.sh makes, frozen. A Python 3.12 venv at
# /app/venv with the vLLM nightly the series is cut against (torch 2.14 / cu130), base/pr71659-vllm.diff and
# patches/series applied by qwen4/apply.sh, and the track's CPU tests run at build time: a patch that stops
# applying fails the build.
#
#   cd qwen4 && docker compose up -d                            (qwen4/README.md, "Quick start")
#   docker build -f qwen4/Dockerfile -t hyperqwen-qwen4 .       (the build context is the repository root)
#
# The base image is CUDA "base" plus nvcc, cudart-dev and curand-dev, not "devel". The wheels bring their own CUDA
# libraries, but FlashInfer compiles its sampling module with nvcc on the first boot, and that build includes
# curand.h and links libcudart: without them it stops at "sampling.cuh:21:10: fatal error: curand.h" (the
# package list is the one of PR #499's Docker Desktop report). Triton compiles its launchers with gcc against the
# Python headers. What the first boot compiles lands in the /cache volume, which is HOME.
FROM nvidia/cuda:13.0.3-base-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3.12 python3.12-dev \
      cuda-nvcc-13-0 cuda-cudart-dev-13-0 libcurand-dev-13-0 \
      build-essential patch curl ca-certificates git \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /usr/local/bin/uv

WORKDIR /app
# The wheels, in a layer of their own: it changes with install.sh's pins, not with a patch.
COPY qwen4/install.sh qwen4/install.sh
RUN UV_NO_CACHE=1 UV_COMPILE_BYTECODE=1 VENV=/app/venv APPLY=0 XGRAMMAR=0 bash qwen4/install.sh
# xgrammar from source, shared with the qwen3.8 track: tools held to their schema (TOOL_STRICT=parameter)
COPY qwen3.8/xgrammar/ qwen3.8/xgrammar/
RUN UV_NO_CACHE=1 PIP_NO_CACHE_DIR=1 PY=/app/venv/bin/python bash qwen3.8/xgrammar/install.sh

# The series, then what a build without a GPU can check: every file of the patched package compiles, vLLM imports,
# the track's CPU tests pass, the launcher refuses a bad knob before it starts anything, nvcc is the one
# serve.sh expects (it knows --compress-mode, which FlashInfer's build passes), and the entrypoint fetches what it
# should when it should (against a stub Hub).
COPY qwen4/ qwen4/
# The Turing track (patches/series-sm75, docs/turing-tp2.md) is not in the image, but it takes 22 of the series'
# patches and is cut against the same wheel: apply-sm75.sh on a copy of the unpatched package (with the dist-info
# whose version it checks) fails the build when a change to a shared patch stops it applying; the copy is dropped.
RUN set -e; PKG=$(venv/bin/python -c 'import importlib.util, os; print(os.path.dirname(importlib.util.find_spec("vllm").origin))'); \
    S=$(mktemp -d); cp -a "$PKG" "$S/vllm"; cp -a "$PKG"/../vllm-*.dist-info "$S/"; \
    bash qwen4/apply-sm75.sh "$S/vllm"; \
    venv/bin/python -m compileall -q "$S/vllm"; \
    rm -rf "$S"; \
    bash qwen4/bench/test_series_sm75.sh; \
    bash qwen4/bench/test_serve_sm75.sh
RUN set -e; PKG=$(venv/bin/python -c 'import importlib.util, os; print(os.path.dirname(importlib.util.find_spec("vllm").origin))'); \
    bash qwen4/apply.sh "$PKG"; \
    venv/bin/python -m compileall -q "$PKG"; \
    venv/bin/python -c 'import vllm; print("vllm", vllm.__version__)'; \
    venv/bin/python qwen4/bench/test_json_response_backend.py; \
    venv/bin/python qwen4/bench/test_spec_adapt.py; \
    venv/bin/python qwen4/bench/test_add_vision.py; \
    venv/bin/python qwen4/bench/test_lm_head_screen_tp.py; \
    venv/bin/python qwen4/bench/test_host_alloc.py; \
    venv/bin/python qwen4/bench/test_unique_items.py; \
    venv/bin/python qwen4/bench/test_per_group_offload.py; \
    venv/bin/python qwen4/bench/test_head_block.py; \
    venv/bin/python qwen4/bench/test_marlin_moe_scales.py; \
    nvcc --help | grep -q -e --compress-mode; \
    if PATH=/app/venv/bin:$PATH MODE=mtp K=abc MODEL=/none bash qwen4/serve.sh 2>/dev/null; then exit 1; fi; \
    bash qwen4/bench/test_docker_entrypoint.sh

# HOME is a volume: FlashInfer's compiled modules (~/.cache/flashinfer), Triton's kernels (~/.triton) and vLLM's
# torch.compile cache (~/.cache/vllm). /models holds what the entrypoint fetches on the first start.
RUN mkdir -p /cache /models && chmod 1777 /cache
ENV HOME=/cache PATH=/app/venv/bin:$PATH VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
VOLUME ["/cache", "/models"]
EXPOSE 8000
ENTRYPOINT ["bash", "qwen4/docker-entrypoint.sh"]
CMD ["serve"]
