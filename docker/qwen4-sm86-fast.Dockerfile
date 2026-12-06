FROM ghcr.io/syv-ai/hyperqwen:sha-ecec722@sha256:ba8e7cccd6f3284b1450d5b3c8f09a23ceef8553714a865d40d8245b70d8f426

# The frozen base contains vLLM 0.34 and the main patch series. Add the
# Qwen4Exp DFlash2 hook and the checkpoint author's quantized head loader.
COPY patches/qwen4-dflash-attention-input.patch /tmp/qwen4-dflash.patch
RUN set -eu; cd "$(/app/venv/bin/python -c 'import importlib.util; print(importlib.util.find_spec("vllm").submodule_search_locations[0])')"; \
    curl -fsSL --retry 3 https://huggingface.co/quant-mind/Qwen4-35B-A3B-SM86-Fast/resolve/0864e16f4bd65f5be0978c98f89f0bee08137732/reproduce/qwen4_exp-quant-head-draft-vocab.patch -o /tmp/qwen4-head.patch; \
    echo '8886e9a463ecb916cdf1c6a04138eade5024ae173b44c9fea0e37ef54e21f602  /tmp/qwen4-head.patch' | sha256sum -c -; \
    patch --batch --forward --fuzz=0 -p1 < /tmp/qwen4-dflash.patch; \
    patch --batch --forward --fuzz=0 -p1 < /tmp/qwen4-head.patch; \
    /app/venv/bin/python -m py_compile model_executor/models/config.py models/qwen4_exp/nvidia/model.py models/qwen4_exp/nvidia/mtp.py; \
    rm /tmp/qwen4-head.patch /tmp/qwen4-dflash.patch

COPY docker/entrypoint.sh /app/docker/entrypoint.sh
COPY single-user/start_qwen4.sh /app/single-user/start_qwen4.sh
ENV QWEN4_MODEL=/app/models/Qwen4-35B-A3B-SM86-Fast \
    QWEN4_SPEC=dflash2 QWEN4_DECODE_GRAPH=1 VISION=1
CMD ["qwen4"]
