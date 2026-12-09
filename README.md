<div align="center">

<h1>HyperQwen</h1>

<p><b>Large Qwen models, served fast on the GPUs people actually own.</b></p>

<p>
<a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
<a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
<a href="#help">Help</a> · <a href="#support-hyperqwen">Support</a>
</p>

<p>
<a href="https://github.com/syv-ai/HyperQwen/actions/workflows/docker-image.yml"><img alt="docker image" src="https://github.com/syv-ai/HyperQwen/actions/workflows/docker-image.yml/badge.svg"></a>
<a href="https://github.com/syv-ai/HyperQwen/actions/workflows/patch-integrity.yml"><img alt="patch integrity" src="https://github.com/syv-ai/HyperQwen/actions/workflows/patch-integrity.yml/badge.svg"></a>
<a href="https://github.com/syv-ai/HyperQwen/pkgs/container/hyperqwen"><img alt="ghcr.io" src="https://img.shields.io/badge/ghcr.io-syv--ai%2Fhyperqwen-2496ED?logo=docker&logoColor=white"></a>
<a href="https://github.com/vllm-project/vllm"><img alt="vLLM 0.34.0" src="https://img.shields.io/badge/vLLM-0.34.0-5C3EE8"></a>
<a href="LICENSE"><img alt="Apache 2.0" src="https://img.shields.io/github/license/syv-ai/HyperQwen"></a>
<a href="https://github.com/syv-ai/HyperQwen/stargazers"><img alt="stars" src="https://img.shields.io/github/stars/syv-ai/HyperQwen?style=flat"></a>
<a href="https://ko-fi.com/mhenrichsen"><img alt="support on Ko-fi" src="https://img.shields.io/badge/Ko--fi-support%20GPU%20time-FF5E5B?logo=kofi&logoColor=white"></a>
</p>

<a href="docs/media/demo.mp4"><img src="docs/media/demo.avif" alt="HyperQwen on one RTX 3090: one request against stock vLLM, replayed from recorded token arrivals, then 64 requests at once" width="100%"></a>

<sub>One request against stock vLLM, replayed in real time from recorded token arrivals, then 64 at once.
<a href="docs/media/demo.mp4">1080p60 MP4</a> · <a href="qwen3.8/bench/demo">how it is made</a></sub>

</div>

**Two Qwen models on one 24 GB consumer GPU, behind an OpenAI-compatible API with key auth.** On an RTX 3090,
Qwen3.8-27B decodes 127 tok/s for one user and ~1,035 tok/s over 64 requests, with up to 240k tokens of context;
Qwen4-35B-A3B decodes 230 tok/s for one user on prose (400 to 650 on code and math) and about 2,820 tok/s over 96 requests. Underneath it is vLLM with a patch series and a model-preparation
pipeline on top.

## Models

<a id="which-setup-do-i-want"></a>

<details open>
<summary><b>Qwen3.8-27B</b> · five setups, up to 240k tokens of context</summary>

| Setup | Made for | Change in `.env` | Start with | On one RTX 3090 at 250 W |
| --- | --- | --- | --- | --- |
| **A · batch** | API backends, pipelines, 8+ requests at once | nothing | `--profile batch` | ~1,035 tok/s aggregate at 64 concurrent |
| **B · single** | one or a few people chatting | nothing | `--profile single` | 127 tok/s single stream, 64k context |
| **C · reproduction** | answers that quote the prompt: code edits, RAG, rewrites, translation | add `DFLASH_TOKENS=15` | `--profile single` | 381 tok/s while quoting, at 4 slots and 56k |
| **D · long context** | prompts up to 150k tokens | `SPEC=mtp` and `CTX=long` | `--profile single` | 150k context, ~95-100 tok/s |
| **E · huge context** | 200k tokens and beyond | add `CTX=huge` | `--profile single` | 240k context, 67 tok/s mixed and 164 while quoting |

[Which setup do I want?](docs/setups.md) · [single-user/](qwen3.8/single-user/) · [batch/](qwen3.8/batch/) ·
[the numbers behind the table](docs/setups.md#the-numbers-behind-that)

</details>

<details open>
<summary><b>Qwen4-35B-A3B</b> · three modes, its own track on a newer vLLM</summary>

| Mode | Made for | Start with | On one RTX 3090 at 270 W |
| --- | --- | --- | --- |
| **conc** | API backends, pipelines, many requests at once | `MODE=conc` | about 2,820 tok/s over 96 requests |
| **mtp** | one user, the fastest single answer | `MODE=mtp` | 230 tok/s on prose, 400-408 on math and code, 589 on HumanEval problems |
| **dflash** | one user's code, edits and worked math | `MODE=dflash` and a 0.8 GB drafter | 200 tok/s on prose, 393-451 on math and code, 657 on HumanEval problems |
| **long prompts** | prompts of tens of thousands of tokens, one request up to 320k (1M with paging) | `MML=32768 SEQS=4` in front of `conc` or `mtp` | a 26k-token prompt starts to answer after 5 s, then 186 tok/s (conc) or 260 tok/s (mtp); 126k tokens: 24 s, then 180 or 342 tok/s; 320k tokens (conc, `MML=327680 SEQS=1 KVM=3600000000`): 66 s, then 170 tok/s; 1M tokens (conc, `HQ_MOE_MANAGED=1 MML=1048576 SEQS=1 KVM=11600000000`): 14 min, then 27-35 tok/s |

[Qwen4 quick start](qwen4/README.md#quick-start) · [results, and field reports from other cards](qwen4/README.md#results) ·
[how it is built](qwen4/README.md#stack)

</details>

Each model has its own directory and its own install below; a card runs one model and one mode at a time.

| | |
| --- | --- |
| [`qwen3.8/`](qwen3.8/) | Qwen3.8-27B: the container and the launchers, the patch series for vLLM 0.34.0, model preparation, benchmarks |
| [`qwen4/`](qwen4/) | Qwen4-35B-A3B: its own launcher, image and patch series on a newer vLLM |
| [`docs/`](docs/) | the guides: install, setups, hardware, clients, benchmarks, field reports |

## Install

<a id="quick-start"></a>

### Qwen3.8-27B · Docker

```bash
git clone https://github.com/syv-ai/HyperQwen && cd HyperQwen/qwen3.8
cp .env.example .env                      # PowerShell: Copy-Item .env.example .env

docker compose --profile single up -d     # one or a few people chatting
docker compose --profile batch  up -d     # API backend, many concurrent requests
```

Everything for this model is in [`qwen3.8/`](qwen3.8/), and its commands run from there.
First start pulls the image (9.5 GB) and requantizes the model (~20 GB, once,
into `./models`), then serves on `:18020`. One GPU runs one mode at a time.
While the model downloads, compose shows `prepare-1 Waiting` and the server
container stays at `Starting`; on a slow link that is tens of minutes, not a hang.
Follow it with `docker compose logs -f prepare` (then `make logs` for the server).
The model needs one card with 24 GB or more, or two cards together: on 16 GB or smaller cards, see
[docs/multi-gpu.md](docs/multi-gpu.md) before the first start.

- **Before exposing it** — compose publishes the port on `127.0.0.1` only (`BIND` in `.env`, default `127.0.0.1`), so another machine cannot reach it until you set a key and `BIND=0.0.0.0`; outside a container, no key means the server binds `127.0.0.1` only:
  `echo "VLLM_API_KEY=$(openssl rand -hex 24)" >> .env && echo BIND=0.0.0.0 >> .env`
- **A checkout from before `qwen3.8/` existed** — these files were at the top of the repository then, and
  after `git pull` your `.env`, `models/`, `venv/` and `api_key.txt` are still there:
  [what to move](qwen3.8/README.md#coming-from-an-older-checkout)
- **Linux** — Docker CE with the NVIDIA Container Toolkit, not the snap Docker;
  `sudo docker run --rm --gpus all ubuntu nvidia-smi` should list your cards first
  ([docs/docker.md](docs/docker.md)). No Docker: [docs/install.md](docs/install.md)
- **Docker Desktop on WSL2** — keep `VLLM_WSL2_ENABLE_PIN_MEMORY=1` in `.env`, or
  the V2 runner aborts with `RuntimeError: UVA is not available`
- **No compose, or no Docker at all** —
  [docs/docker.md](docs/docker.md#plain-docker-no-compose) ·
  [docs/install.md](docs/install.md)

[Full quickstart](docs/quickstart.md) · [Bare-metal venv](docs/install.md) ·
[Native Debian 13](docs/debian-13-native.md) · [Docker details and WSL2](docs/docker.md)

### Qwen4-35B-A3B · Docker

An image of its own: Qwen4 needs a newer vLLM than the one above.

```bash
git clone https://github.com/syv-ai/HyperQwen && cd HyperQwen

docker compose -f qwen4/docker-compose.yml up -d             # API backend, many concurrent requests
MODE=mtp docker compose -f qwen4/docker-compose.yml up -d    # one user, the fastest single answer
```

First start gets the image and the checkpoint (43 GB, once, into `./models`), then serves `qwen4` on
`127.0.0.1:8000`. One GPU runs one mode at a time. What it needs, the third mode, long prompts, how to expose it
and the install into a venv: [Qwen4 quick start](qwen4/README.md#quick-start).

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **RTX 3090 · 24 GB**, the reference card behind every number on this page | [Install](#install) · [native Ubuntu notes](docs/ubuntu-3090.md) |
| **Other cards with 24 GB or more**: RTX 4090, RTX 5090, RTX A5000, L40S, RTX PRO Blackwell | [Results from other hardware](docs/reproductions/README.md#results-from-other-hardware) |
| **Two or four smaller cards**: 2x RTX 3060 12 GB, 4x RTX 3060 Ti 8 GB, 16 GB and 20 GB pairs | [More than one GPU](docs/multi-gpu.md) |
| **RTX 2080 Ti 22 GB** (Turing) | [Turing launcher](docs/turing.md) |
| **Data-centre cards**: A800, H200, CMP 170HX | [Results from other hardware](docs/reproductions/README.md#results-from-other-hardware) |
| **Windows** | Docker Desktop on WSL2: [Quickstart](docs/quickstart.md) · [RTX 4090 under WSL2](docs/wsl2-4090.md) |
| **Qwen4-35B-A3B**: RTX 3090, RTX 3090 Ti, RTX 4090, RTX 5090 | [Qwen4 results and field reports](qwen4/README.md#results) · [other cards and shared cards](qwen4/README.md#on-other-cards-and-shared-cards) |

Set the power limit before you compare numbers: the Qwen3.8-27B rows are an RTX 3090 at 250 W, the Qwen4-35B-A3B
rows one at 270 W.

## Tools

Works with **OpenCode** and with any agent, app or SDK that speaks the OpenAI API. Tool calling is on for both
models.

| | Base URL | Model name |
| --- | --- | --- |
| Qwen3.8-27B | `http://127.0.0.1:18020/v1` | `qwen3.8-27b` |
| Qwen4-35B-A3B | `http://127.0.0.1:8000/v1` | `qwen4` |

[Client setup](docs/clients.md) · [A first request](qwen4/README.md#quick-start)

## Help

<a id="documentation"></a>
<a id="roadmap-more-qwen-models-more-cards"></a>

[All guides](docs/README.md) · [Gotchas](docs/gotchas.md) ·
[Report a field test](https://github.com/syv-ai/HyperQwen/issues/new?template=field-report.yml) ·
[Benchmarks](docs/benchmarks.md) · [Quality](docs/quality.md) · [How it works](docs/optimizations.md) ·
[Patches](qwen3.8/PATCHES.md) · [Roadmap](docs/roadmap.md)

## Field tests wanted

Every number above is one RTX 3090. Every row for any other card came from someone else running the harness,
so the ask is a protocol rather than "try it and let us know": about 30 minutes on one GPU, most of it
unattended, then a [field report](https://github.com/syv-ai/HyperQwen/issues/new?template=field-report.yml).
You get the run published in [docs/reproductions/](docs/reproductions/README.md) with your raw output and
credit.

[The protocol and the cards most wanted](docs/field-tests.md)

## Support HyperQwen

One RTX 3090 is the whole hardware budget behind these numbers.
[ko-fi.com/mhenrichsen](https://ko-fi.com/mhenrichsen) buys hours on cards this project does not own, and those
runs get written up like any other reproduction. Rather give hardware? A box we can reach, or credits: open an
issue titled "compute offer".

[Apache-2.0 license](LICENSE)
