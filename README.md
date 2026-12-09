<div align="center">

<h1>HyperQwen</h1>

<p><b>Large Qwen models, served fast on the GPUs people actually own.</b></p>

<p>
<a href="#quick-start"><b>Quick start</b></a> · <a href="#models">Models</a> ·
<a href="#hardware">Hardware</a> · <a href="#help">Help</a> · <a href="#support-hyperqwen">Support</a>
</p>

<p>
<a href="https://github.com/syv-ai/HyperQwen/actions/workflows/docker-image.yml"><img alt="docker image" src="https://github.com/syv-ai/HyperQwen/actions/workflows/docker-image.yml/badge.svg"></a>
<a href="https://github.com/syv-ai/HyperQwen/actions/workflows/patch-integrity.yml"><img alt="patch integrity" src="https://github.com/syv-ai/HyperQwen/actions/workflows/patch-integrity.yml/badge.svg"></a>
<a href="https://github.com/orgs/syv-ai/packages?repo_name=HyperQwen"><img alt="ghcr.io" src="https://img.shields.io/badge/ghcr.io-syv--ai%2Fhyperqwen-2496ED?logo=docker&logoColor=white"></a>
<a href="LICENSE"><img alt="Apache 2.0" src="https://img.shields.io/github/license/syv-ai/HyperQwen"></a>
<a href="https://github.com/syv-ai/HyperQwen/stargazers"><img alt="stars" src="https://img.shields.io/github/stars/syv-ai/HyperQwen?style=flat"></a>
<a href="https://ko-fi.com/mhenrichsen"><img alt="support on Ko-fi" src="https://img.shields.io/badge/Ko--fi-support%20GPU%20time-FF5E5B?logo=kofi&logoColor=white"></a>
</p>

<a href="docs/media/qwen4.mp4"><img src="docs/media/qwen4.avif" alt="HyperQwen on one RTX 3090, Qwen4-35B-A3B: one request with and without draft tokens, replayed from recorded token arrivals, then 96 requests at once" width="100%"></a>

<sub>Qwen4-35B-A3B: one request with and without draft tokens, replayed in real time from recorded token arrivals,
then a recorded run of 96 at once.
<a href="docs/media/qwen4.mp4">1080p60 MP4</a> · <a href="qwen4/bench/demo">how it is made</a> ·
<a href="qwen3.8/README.md">the Qwen3.8-27B film</a></sub>

</div>

**Qwen4-35B-A3B on one 24 GB consumer GPU, behind an OpenAI-compatible API.** On an RTX 3090 one user gets
230 tok/s on prose and 400 to 690 on code and math, and 96 short requests at once get about 2,820 tok/s between
them. Underneath it is vLLM with a patch series and a converted checkpoint. Qwen3.8-27B, the model this project
started with, is [here too](#qwen38-27b).

## Quick start

<a id="install"></a>

```bash
git clone https://github.com/syv-ai/HyperQwen && cd HyperQwen

MODE=mtp docker compose -f qwen4/docker-compose.yml up -d    # one user: the fastest single answer
docker compose -f qwen4/docker-compose.yml up -d             # or: many short requests at once
```

The first start gets the image and the checkpoint (43 GB, once, into `./models`), then serves the model `qwen4`
on `http://127.0.0.1:8000/v1` to anything that speaks the OpenAI API, with tool calling on. It needs one NVIDIA
card with 24 GB and a driver for CUDA 13, 40 GB of free host memory, 45 GB of disk, and Docker with the NVIDIA
Container Toolkit on Linux or WSL2.

[What it needs, a first request, how to expose it, an install without Docker](qwen4/README.md#quick-start) ·
[Client setup](docs/clients.md)

## Models

### Qwen4-35B-A3B

A card runs one mode at a time.

| Mode | Made for | On one RTX 3090 at 270 W |
| --- | --- | --- |
| `MODE=mtp` | one user | 230 tok/s on prose, 400 on math and code, 589 on HumanEval problems |
| `MODE=dflash` | one user's code, edits and worked math; it fetches a 0.8 GB drafter | 208 tok/s on prose, 435-452 on math and code, 692 on HumanEval problems |
| `MODE=conc`, the default | API backends and pipelines: many short requests at once | about 2,820 tok/s over 96 requests, each a one-line prompt and a 512-token answer; requests with more context run [fewer at a time](qwen4/README.md#streams-and-context): 48 with 3k tokens each, 16 with 13k |
| [long prompts](qwen4/README.md#long-contexts) | tens of thousands of tokens in one prompt | a 26k-token prompt starts to answer after 5 s, then 186 tok/s (`conc`) or 260 (`mtp`); one request can have 320k tokens on the card and, with `HOST_KV=11` (11 GiB of host memory), the model's 1M |

[Everything about Qwen4-35B-A3B](qwen4/README.md) ·
[results, and field reports from other cards](qwen4/README.md#results)

### Qwen3.8-27B

<a id="which-setup-do-i-want"></a>

The model this project started with, with up to 240k tokens of context on the same card. On one RTX 3090 at
250 W: 127 tok/s for one user, about 1,035 tok/s over 64 requests, and 381 tok/s while it quotes its prompt.

```bash
cd HyperQwen/qwen3.8 && cp .env.example .env
docker compose --profile single up -d     # one or a few people chatting
docker compose --profile batch  up -d     # API backend, many concurrent requests
```

It serves `qwen3.8-27b` on `http://127.0.0.1:18020/v1`. In a checkout from before `qwen3.8/` existed, your
`.env` and `models/` are still at the top: [what to move](qwen3.8/README.md#coming-from-an-older-checkout).

[Everything about Qwen3.8-27B](qwen3.8/README.md) · [its five setups](qwen3.8/README.md#setups) ·
[quickstart](docs/quickstart.md)

## Hardware

Every number on this page is one RTX 3090 with 24 GB. Set the power limit before you compare: 270 W for the
Qwen4-35B-A3B rows, 250 W for Qwen3.8-27B.

| | Qwen4-35B-A3B | Qwen3.8-27B |
| --- | --- | --- |
| **Other cards with 24 GB or more** | RTX 3090 Ti, 4090, 5090: [field reports](qwen4/README.md#results) | RTX 4090, 5090, A5000, L40S, data-centre cards: [results from other hardware](docs/reproductions/README.md#results-from-other-hardware) |
| **Smaller cards** | none documented yet: it is built for one card with 24 GB | two or four together (2x 12 GB, 4x 8 GB, 16 and 20 GB pairs): [more than one GPU](docs/multi-gpu.md) · RTX 2080 Ti 22 GB: [Turing launcher](docs/turing.md) |
| **Windows** | WSL2, with or without Docker Desktop: [field reports](qwen4/README.md#results) · [notes](qwen4/README.md#on-other-cards-and-shared-cards) | Docker Desktop on WSL2: [quickstart](docs/quickstart.md) · [RTX 4090 under WSL2](docs/wsl2-4090.md) |

## Help

<a id="tools"></a>
<a id="documentation"></a>
<a id="roadmap-more-qwen-models-more-cards"></a>

The repository is three directories: [`qwen4/`](qwen4/) and [`qwen3.8/`](qwen3.8/), one per model, each with
its launchers, image, patches and benchmarks, and [`docs/`](docs/) with the guides, most of them written for
Qwen3.8-27B.

[All guides](docs/README.md) · [Client setup](docs/clients.md) · [Gotchas](docs/gotchas.md) ·
[Benchmarks](docs/benchmarks.md) · [Quality](docs/quality.md) · [How it works](docs/optimizations.md) ·
[Roadmap](docs/roadmap.md)

**Field tests wanted.** Every row for a card other than the RTX 3090 came from someone else running the harness:
about 30 minutes on one GPU, most of it unattended, and the run is published with your raw output and credit.
[The protocol and the cards most wanted](docs/field-tests.md) ·
[report a field test](https://github.com/syv-ai/HyperQwen/issues/new?template=field-report.yml)

## Support HyperQwen

One RTX 3090 is the whole hardware budget behind these numbers.
[ko-fi.com/mhenrichsen](https://ko-fi.com/mhenrichsen) buys hours on cards this project does not own, and those
runs get written up like any other reproduction. Rather give hardware? A box we can reach, or credits: open an
issue titled "compute offer".

[Apache-2.0 license](LICENSE)
