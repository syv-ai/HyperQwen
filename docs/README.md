# All guides

Everything that used to be in the main README, in the folder it belongs to.

The Qwen3.8-27B guides run their commands from [`qwen3.8/`](../qwen3.8/), that model's directory in the checkout,
and name files relative to it: `single-user/start_qwen.sh` is `qwen3.8/single-user/start_qwen.sh`.

[← back to the main README](../README.md)

**Running it**

| | |
|---|---|
| [docs/quickstart.md](quickstart.md) | The Docker path to a running Qwen3.8-27B server, step by step. |
| [docs/setups.md](setups.md) | Which of the five Qwen3.8-27B setups (A to E) fits, and the numbers behind each. |
| [batch/](../qwen3.8/batch/) · [single-user/](../qwen3.8/single-user/) | The two serving modes: full benchmark tables, every env knob, systemd units. |
| [qwen4/](../qwen4/README.md) | Qwen4-35B-A3B on one 24 GB card: the setup guide. Its [results, long contexts, knobs, patch series and benchmarks](../qwen4/README.md#more) are pages of their own under `qwen4/docs/`. |
| [docs/install.md](install.md) | The bare-metal venv install, for when you are not using the container. |
| [docs/debian-13-native.md](debian-13-native.md) | Native Debian 13 install: managed Python, pip CUDA and a verified two-card TP=2 DFlash2 service; one-card example unverified. |
| [docs/docker.md](docker.md) | The container image, and an independent WSL2 reproduction. |
| [docs/clients.md](clients.md) | Pointing coding agents and OpenAI-protocol clients at the server. |
| [docs/multi-gpu.md](multi-gpu.md) | What transfers to a second card, and which tensor-parallel shapes this model allows. |
| [docs/third-party-checkpoints.md](third-party-checkpoints.md) | Serving a checkpoint other than the base model, and what has to be re-prepared. |

**How it works, and how fast**

| | |
|---|---|
| [docs/optimizations.md](optimizations.md) | Every optimization in full: why it was needed, what it measured, which patch implements it — including what each step buys in tokens per second, the two speculative-decoding modes, and the lookup drafter. |
| [docs/benchmarks.md](benchmarks.md) | The comparison against ninfer-3090, and quality per configuration. |
| [docs/quality.md](quality.md) | IFBench, perplexity and GSM8K per configuration. |
| [docs/long-context.md](long-context.md) | 262k context with the KVarN 4/2-bit KV cache, `CTX=huge` with DFlash2 at 240k, vLLM's own per-token-head KV modes, the int8 KV route on the pth-flash-attn kernel (`PTH_FA=1`, `SPEC=mtp` or `SPEC=dflash2` at `CTX=long`), and the experimental int4 route. |
| [docs/reproductions/](reproductions/README.md) | Other people's hardware running this stack, reports and full write-ups. |
| [docs/roadmap.md](roadmap.md) | What is portable to other models and cards already, what is not, and what comes next. |
| [docs/field-tests.md](field-tests.md) | The 30-minute protocol for a comparable run on your card, and the cards most wanted. |
| [docs/gotchas.md](gotchas.md) | Things that each cost us hours — read before debugging something that looks like a vLLM bug. |

**Building it**

| | |
|---|---|
| [PATCHES.md](../qwen3.8/PATCHES.md) | One line per patch in `patches/`: what it does, its upstream reference, and what retires it. |
| [docs/spec-decode-scratch-token-units.md](spec-decode-scratch-token-units.md) | Why the speculative-decode scratch buffer is sized in tokens, and the int4 MQ-3D verify kernel — the design notes behind two of the patches. |
| [prepare/](../qwen3.8/prepare/) | The one-time model-preparation scripts (also `docker compose run --rm prepare`). |
| [drafter/](../qwen3.8/drafter/) | How the draft vocabulary, the int4 drafters and the DFlash2 requantization were built — including what did not work. |
| [kvarn/](../qwen3.8/kvarn/) | The KVarN 4/2-bit KV cache port. |
| [fa2/](../qwen3.8/fa2/) | The fp8-KV FlashAttention-2 source port (optional; `bash fa2/install.sh` builds it, `FA2_FP8KV=1` selects it). |
| [pthfa/](../qwen3.8/pthfa/README.md) | The vendored source of [pth-flash-attn](https://github.com/noon-at-cgn/pth-flash-attn) v0.1.0, the int8-KV attention kernel (optional; `bash pthfa/install.sh` builds it, `PTH_FA=1` selects it, and it is the default for `SPEC=mtp CTX=long` and `SPEC=dflash2 CTX=long` on a compute capability 8.6 GPU). |
| [xgrammar/](../qwen3.8/xgrammar/) | A source build of xgrammar with the bounded-string fix for Qwen tool calls (`bash xgrammar/install.sh`); without it a tool schema's `maxLength` drops decode to ~7 tok/s under `TOOL_STRICT=parameter`. |
