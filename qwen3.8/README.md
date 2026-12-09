# Qwen3.8-27B

<div align="center">

<p>
<a href="https://github.com/vllm-project/vllm"><img alt="vLLM 0.34.0" src="https://img.shields.io/badge/vLLM-0.34.0-5C3EE8"></a>
</p>

<a href="../docs/media/demo.mp4"><img src="../docs/media/demo.avif" alt="HyperQwen on one RTX 3090: one request against stock vLLM, replayed from recorded token arrivals, then 64 requests at once" width="100%"></a>

<sub>One request against stock vLLM, replayed in real time from recorded token arrivals, then 64 at once.
<a href="../docs/media/demo.mp4">1080p60 MP4</a> · <a href="bench/demo">how it is made</a></sub>

</div>

**Qwen3.8-27B on one 24 GB consumer GPU, behind an OpenAI-compatible API with key auth.** On an RTX 3090 at
250 W it decodes 127 tok/s for one user and ~1,035 tok/s over 64 requests, with up to 240k tokens of context.
Underneath it is vLLM with a patch series and a one-time model preparation. The guides are in
[docs/](../docs/README.md), the other model in the [main README](../README.md).

## Setups

<a id="which-setup-do-i-want"></a>

| Setup | Made for | Change in `.env` | Start with | On one RTX 3090 at 250 W |
| --- | --- | --- | --- | --- |
| **A · batch** | API backends, pipelines, 8+ requests at once | nothing | `--profile batch` | ~1,035 tok/s aggregate at 64 concurrent |
| **B · single** | one or a few people chatting | nothing | `--profile single` | 127 tok/s single stream, 64k context |
| **C · reproduction** | answers that quote the prompt: code edits, RAG, rewrites, translation | add `DFLASH_TOKENS=15` | `--profile single` | 381 tok/s while quoting, at 4 slots and 56k |
| **D · long context** | prompts up to 150k tokens | `SPEC=mtp` and `CTX=long` | `--profile single` | 150k context, ~95-100 tok/s |
| **E · huge context** | 200k tokens and beyond | add `CTX=huge` | `--profile single` | 240k context, 67 tok/s mixed and 164 while quoting |

[Which setup do I want?](../docs/setups.md) · [single-user/](single-user/) · [batch/](batch/) ·
[the numbers behind the table](../docs/setups.md#the-numbers-behind-that)

## Quick start

Everything runs from this directory:

```bash
git clone https://github.com/syv-ai/HyperQwen && cd HyperQwen/qwen3.8
cp .env.example .env                      # PowerShell: Copy-Item .env.example .env

docker compose --profile single up -d     # one or a few people chatting
docker compose --profile batch  up -d     # API backend, many concurrent requests
```

First start pulls the image (9.5 GB) and requantizes the model (~20 GB, once,
into `./models`), then serves on `:18020`. One GPU runs one mode at a time.
While the model downloads, compose shows `prepare-1 Waiting` and the server
container stays at `Starting`; on a slow link that is tens of minutes, not a hang.
Follow it with `docker compose logs -f prepare` (then `make logs` for the server).
The model needs one card with 24 GB or more, or two cards together: on 16 GB or smaller cards, see
[docs/multi-gpu.md](../docs/multi-gpu.md) before the first start.

- **Before exposing it** — compose publishes the port on `127.0.0.1` only (`BIND` in `.env`, default `127.0.0.1`), so another machine cannot reach it until you set a key and `BIND=0.0.0.0`; outside a container, no key means the server binds `127.0.0.1` only:
  `echo "VLLM_API_KEY=$(openssl rand -hex 24)" >> .env && echo BIND=0.0.0.0 >> .env`
- **A checkout from before `qwen3.8/` existed** — [what to move](#coming-from-an-older-checkout)
- **Linux** — Docker CE with the NVIDIA Container Toolkit, not the snap Docker;
  `sudo docker run --rm --gpus all ubuntu nvidia-smi` should list your cards first
  ([docs/docker.md](../docs/docker.md)). No Docker: [docs/install.md](../docs/install.md)
- **Docker Desktop on WSL2** — keep `VLLM_WSL2_ENABLE_PIN_MEMORY=1` in `.env`, or
  the V2 runner aborts with `RuntimeError: UVA is not available`
- **No compose, or no Docker at all** —
  [docs/docker.md](../docs/docker.md#plain-docker-no-compose) ·
  [docs/install.md](../docs/install.md)

[Full quickstart](../docs/quickstart.md) · [Bare-metal venv](../docs/install.md) ·
[Native Debian 13](../docs/debian-13-native.md) · [Docker details and WSL2](../docs/docker.md) ·
[Client setup](../docs/clients.md)

## What is where

| | |
| --- | --- |
| **Serving** | |
| `docker-compose.yml` · `Dockerfile` · `docker/` · `.env.example` · `Makefile` | the container: the image, its entrypoint, every knob in `.env`, `make` shortcuts |
| [`single-user/`](single-user/) · [`batch/`](batch/) | the two serving modes: launchers, a README with every knob and the benchmark tables, systemd units |
| `start-turing.sh` · [`opt-170hx/`](opt-170hx/) | launchers for Turing cards (RTX 2080 Ti 22 GB) and for the CMP 170HX |
| `launcher_common.sh` · `resolve_config.sh` · `resolve_api_key.sh` | what the launchers share |
| `verify.sh` | checks an install, a model directory and a running server |
| **What the server is built from** | |
| [`patches/`](patches/) · [`PATCHES.md`](PATCHES.md) | the vLLM patch series and its index |
| [`kvarn/`](kvarn/) · [`lsa/`](lsa/) · [`fa2/`](fa2/) · [`pthfa/`](pthfa/) · [`xgrammar/`](xgrammar/) | components with an `install.sh` of their own: the KVarN KV cache, latent sparse attention, the fp8-KV and int8 attention kernels, a source build of xgrammar |
| [`prepare/`](prepare/) | one-time model preparation: requantized embeddings and heads, the draft vocabulary, the fetch scripts |
| [`drafter/`](drafter/) | how the fast variant and the drafters were made |
| **Measuring and maintaining** | |
| [`bench/`](bench/) | tests, benchmarks, reproducers |
| `scripts/` | `hq-doctor.sh`, patch export, pin bump, the tools for porting the series to a new vLLM, the Turing launcher's monitors |
| [`experimental/`](experimental/) | SM75 work that is not part of the series |

Local state sits here too and is ignored by git: `.env`, `models/`, `venv/`, `api_key.txt`, `qwen.log`, `logs/`.

## Coming from an older checkout

Until December 2026 these files were at the top of the repository. `git pull` moves the tracked files; what you
made yourself stays where it was, and the launchers and the compose file now look for it here. Once, from the top
of the checkout:

```bash
mv .env api_key.txt qwen3.8/ 2>/dev/null     # your settings and your key, whichever exist
ln -s ../models qwen3.8/models               # the models stay where they are
ln -s ../venv qwen3.8/venv                   # a venv install only
```

- The links keep `models/` and `venv/` in place: a venv does not survive a move (its scripts hold absolute
  paths), and the Qwen4 checkpoint, if you have one, is in the same `models/`. Moving `models/` instead is fine
  when it holds Qwen3.8-27B only.
- Docker without links (Windows): put `MODELS_DIR=../models` into `qwen3.8/.env`, or move the folder.
- Then work from `qwen3.8/`: `cd qwen3.8 && docker compose --profile single up -d`, `bash single-user/start_qwen.sh`,
  `bash verify.sh`.
- A systemd unit copied from `single-user/` or `batch/` names the old path: copy the unit again
  (`cp single-user/qwen-serving.service ~/.config/systemd/user/ && systemctl --user daemon-reload`).
- The Qwen4 track did not move: `qwen4/`, `venv-qwen4/` and its checkpoint in `models/` are where they were.
