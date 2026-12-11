<div align="center">

<h1>HyperQwen</h1>

<p><b>Large Qwen models, served fast on the GPUs people actually own.</b></p>

<p>
<a href="#quick-start"><b>Quick start</b></a> · <a href="#modes">Modes</a> ·
<a href="#also-here">Qwen3.8-27B, other cards, guides</a> · <a href="#support-hyperqwen">Support</a>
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
226 tok/s on prose, 385 to 880 on code and math and 1,060 to 2,130 on a file sent back with edits, and 96 short
requests at once get about 2,860 tok/s between them. Underneath it is vLLM with a patch series and a converted
checkpoint.

## Quick start

<a id="install"></a>

You need an NVIDIA card with 24 GB, Linux or WSL2, Docker with the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html),
60 GB of free disk and 16 GB of free memory (42 GB for full speed).

```bash
git clone https://github.com/syv-ai/HyperQwen && cd HyperQwen/qwen4
MODE=mtp docker compose up -d      # one user. Without MODE=mtp: many short requests at once
docker compose logs -f             # ready at "Application startup complete."
```

The first start downloads 48 GB and then compiles for 11 minutes on our 3090; a later one takes about 3. After
that any OpenAI client can use it: base URL `http://127.0.0.1:8000/v1`, model `qwen4`.

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4", "messages": [{"role": "user", "content": "Say hello in three languages."}],
  "chat_template_kwargs": {"enable_thinking": false}}'
```

For a coding agent or a chat app (Hermes, Cline, Open WebUI) start it with `MODE=agent` instead: they send their
tools and the whole conversation with every request, and that mode gives them 98,304 tokens of context.

**[The setup guide](qwen4/README.md)** has the rest: the options, running it without Docker, and what to do when
it does not start.

## Modes

<a id="models"></a><a id="qwen4-35b-a3b"></a>

A card runs one mode at a time.

| `MODE=` | made for | on one RTX 3090 at 270 W |
| --- | --- | --- |
| `mtp` | one user | 226 tok/s on prose, 385 to 400 on math and code, 757 on HumanEval problems, 1,180 to 2,020 on a file sent back with edits |
| `dflash` | one user's code, edits and worked math | 205 tok/s on prose, 415 to 435 on math and code, 881 on HumanEval problems, 1,060 to 2,130 on a file sent back with edits |
| `conc`, the default | API backends and pipelines: many short requests at once | about 2,860 tok/s over 96 requests |

One request can also be very long: 320k tokens fit on the card, and the model's full 1M with 11 GiB of host
memory ([long contexts](qwen4/docs/long-contexts.md)).
[All results, and field reports from other cards](qwen4/docs/results.md)

## Also here

<a id="qwen38-27b"></a><a id="which-setup-do-i-want"></a><a id="hardware"></a><a id="help"></a>
<a id="tools"></a><a id="documentation"></a><a id="roadmap-more-qwen-models-more-cards"></a>

- **[Qwen3.8-27B](qwen3.8/README.md)**, the model this project started with: 127 tok/s for one user, about
  1,035 tok/s over 64 requests and up to 240k tokens of context, on the same card at 250 W. Checked out before
  `qwen3.8/` existed? [What to move](qwen3.8/README.md#coming-from-an-older-checkout).
- **Other cards.** Qwen4-35B-A3B needs 24 GB: [field reports](qwen4/docs/results.md) from the RTX 3090 Ti, 4090
  and 5090, and [notes for WSL2 and shared cards](qwen4/docs/other-cards.md). Qwen3.8-27B also runs on
  [two or four smaller cards](docs/multi-gpu.md), on an [RTX 2080 Ti 22 GB](docs/turing.md) and on
  [the cards others measured](docs/reproductions/README.md#results-from-other-hardware).
- **Guides.** [All of them](docs/README.md) · [client setup](docs/clients.md) · [gotchas](docs/gotchas.md) ·
  [how it works](docs/optimizations.md) · [roadmap](docs/roadmap.md). Most were written for Qwen3.8-27B.
- **Field tests wanted.** Every number for a card other than the RTX 3090 came from someone running the harness,
  about 30 minutes on one GPU. [The protocol](docs/field-tests.md) ·
  [report one](https://github.com/syv-ai/HyperQwen/issues/new?template=field-report.yml)

## Support HyperQwen

One RTX 3090 is the whole hardware budget behind these numbers.
[ko-fi.com/mhenrichsen](https://ko-fi.com/mhenrichsen) buys hours on cards this project does not own, and those
runs get written up like any other reproduction. Rather give hardware? A box we can reach, or credits: open an
issue titled "compute offer".

[Apache-2.0 license](LICENSE)
