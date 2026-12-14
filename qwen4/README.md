# Qwen4-35B-A3B on one 24 GB GPU

**On one RTX 3090 at 270 W: 226 tok/s for one user on prose, 385 to 880 on code and math, and about 2,860 tok/s
over 96 requests at once, behind an OpenAI-compatible API.**

[Quick start](#quick-start) · [Modes](#modes) · [Options](#options) · [Without Docker](#without-docker) ·
[Two GPUs](#two-gpus-on-one-host) ·
[If it does not start](#if-it-does-not-start) · [More](#more) · [← main README](../README.md)

## Quick start

You need:

- an NVIDIA card with 24 GB for the single-card launch below (measured on an RTX 3090; testers ran it on the
  RTX 3090 Ti, 4090 and 5090). For a pair of cards, see [Two GPUs on one host](#two-gpus-on-one-host).
- Linux or WSL2, with an NVIDIA driver for CUDA 13 (tested: 615)
- Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
- 60 GB of free disk (the model is 43 GB, the image 11 GB) and 16 GB of free memory; with 42 GB of it the
  answers come about 10% faster

**1. Start it**

```bash
git clone https://github.com/syv-ai/HyperQwen && cd HyperQwen/qwen4
MODE=mtp docker compose up -d
```

The first time, this pulls the image, a 5 GB download.

**2. Wait until it is ready**

```bash
docker compose logs -f
```

The first start downloads the model (43 GB, into `HyperQwen/models`; a line a minute says how far it is) and then
compiles its kernels, which took 11 minutes on our 3090. It is ready when the log says
`Application startup complete.` (Ctrl-C leaves the log; the server keeps running.) A later start takes about
3 minutes.

**3. Use it**

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4", "max_tokens": 200,
  "messages": [{"role": "user", "content": "Explain what a mixture-of-experts layer does, in three sentences."}],
  "chat_template_kwargs": {"enable_thinking": false}}'
```

Any OpenAI client works: base URL `http://127.0.0.1:8000/v1`, model `qwen4`, any text as the API key. Tool
calling is on.

> **Coding agents and chat apps** (Hermes, Cline, Open WebUI) send their tools and the whole conversation with
> every request, far more than the 4,096 tokens a request can have as shipped. Start it for them with
> `MODE=agent docker compose up -d`: 98,304 tokens of context, and a turn reads only what is new.

`docker compose down` stops it. To update: `git pull && docker compose pull`, then the `up` line again.

## Modes

A card runs one mode at a time. To change it, run the `up` line again with another `MODE`.

| `MODE=` | made for | on an RTX 3090 at 270 W | as shipped |
|---|---|---|---|
| `mtp` | one user | 226 tok/s on prose, 385 to 400 on math and code, 757 on HumanEval problems, 1,180 to 2,020 on a file sent back with edits | 2 requests at a time, 4,096 tokens each |
| `dflash` | one user's code, edits and worked math | 205 tok/s on prose, 415 to 435 on math and code, 881 on HumanEval problems, 1,060 to 2,130 on a file sent back with edits | 2 requests at a time, 4,096 tokens each |
| `conc`, the default | many short requests at once | about 2,860 tok/s over 96 requests | 96 requests at a time of up to 2,048 tokens; all 96 fit when they have about 560 tokens each, [fewer when they are longer](docs/results.md#streams-and-context) |
| `agent` | one coding agent or chat app | `mtp` with a long context: in a conversation that grows to 96,000 tokens every turn starts to answer after 0.6 to 0.9 s; 211 tok/s on prose, 375 to 400 on math and code | 1 request at a time, 98,304 tokens |

A request's tokens are its prompt and its answer together; [Options](#options) raises the limits. `dflash`
downloads a 0.8 GB drafter as well. [All results, and field reports from other cards](docs/results.md)

## Options

Each goes in front of the `up` line, as `MODE` does. An `up` without it starts the server without it, so what
should stay goes into a file named `.env` next to `docker-compose.yml`: `cp .env.example .env`, and take the `#`
off the lines you want.

| to | use |
|---|---|
| serve an agent or a chat app | `MODE=agent`; [what it sets, and the same with the DFlash2 drafter](docs/serving.md#agents-and-chat-apps) |
| allow four requests of up to 32,768 tokens at a time | `MML=32768 SEQS=4`, and in `MODE=mtp` also `KVM=1600000000`; in `MODE=dflash` it is `MML=32768 KVM=1500000000` |
| read one very long document: 320k tokens, or the model's 1M | [Long contexts](docs/long-contexts.md) |
| read images | the vision tower once, then `VISION=1`: [Images](docs/serving.md#images) |
| ask again about a long document or system prompt without reading it again | `SERVE_ARGS=--enable-prefix-caching`, in `MODE=mtp` and `MODE=dflash` |
| reach it from another machine | `VLLM_API_KEY=<key> BIND=0.0.0.0` |
| use another port | `PORT=8001` |
| keep the model files somewhere else | `MODELS_DIR=/data/models`, in `.env` |
| use another GPU than the first | `GPU_COUNT=all` and `CUDA_VISIBLE_DEVICES=<index>`, both in `.env` |
| get answers without the reasoning block | `"chat_template_kwargs": {"enable_thinking": false}` in the request |

[Every knob, and why the defaults are what they are](docs/serving.md) ·
[Docker: the image, `docker run`, your own checkpoint](docs/docker.md)

## Without Docker

Instead of Docker you need a CUDA toolkit with `nvcc` on `PATH`, [uv](https://docs.astral.sh/uv/), `git` and GNU
`patch`.

```bash
git clone https://github.com/syv-ai/HyperQwen && cd HyperQwen
bash qwen4/install.sh && source venv-qwen4/bin/activate
hf download syvai/Qwen4-35B-A3B-HyperQwen --local-dir models/Qwen4-35B-A3B-HyperQwen
MODE=mtp bash qwen4/serve.sh
```

The first start compiles for 7 to 8 minutes, a later one takes 2. `MML`, `SEQS`, `KVM` and `PORT` go in front of
`bash qwen4/serve.sh` as `MODE` does, and arguments for `vllm serve` go behind it: `--enable-prefix-caching`, or
`--host 0.0.0.0` (with `VLLM_API_KEY=<key>` in front) to serve other machines. `MODE=dflash` needs its drafter
first: `hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2`. A checkpoint or a
drafter in another place is `MODEL=<directory>` or `DRAFT=<directory>` in front.

## Two GPUs on one host

Qwen4 can split one model across two NVIDIA GPUs with vLLM tensor parallelism (TP2).
On bare-metal Linux, follow [Without Docker](#without-docker) through the checkpoint download. In the activated
environment, run this from the repository root in place of the single-card launch.

```bash
CUDA_VISIBLE_DEVICES=0,1 MODE=mtp bash qwen4/serve.sh --tensor-parallel-size 2
```

`CUDA_VISIBLE_DEVICES` selects which cards vLLM sees. The trailing `--tensor-parallel-size 2` tells it to split
the model across them. With Docker Compose, run the following from the `qwen4` directory on a two-GPU host.

```bash
GPU_COUNT=2 MODE=mtp SERVE_ARGS="--tensor-parallel-size 2" docker compose up -d
```

In the startup log (`docker compose logs -f` for Compose), look for `tensor_parallel_size=2` and both
`Worker_TP0` and `Worker_TP1`. Once the API is ready, send the request in [Quick start](#quick-start).
For settings used on smaller cards, see the field reports for [two RTX 5060 Ti 16 GB with MTP](https://github.com/syv-ai/HyperQwen/issues/556#issuecomment-7641985002)
and [two RTX 3060 12 GB with Vision and DFlash2](https://github.com/syv-ai/HyperQwen/issues/557).

## If it does not start

- **`could not select device driver "" with capabilities: [[gpu]]`**: Docker does not have the NVIDIA Container
  Toolkit. `docker run --rm --gpus all ubuntu nvidia-smi` has to show your card first.
- **`docker compose ps` says `health: starting` for a long time**: that is the first start, downloading and
  compiling. `docker compose logs -f` shows where it is.
- **The download was interrupted**: start it again. It keeps the files that are whole.
- **It stops while starting, short of GPU memory**: something else is using the card, a desktop or another
  process. [What to lower](docs/other-cards.md)
- **The first start dies without an error**: the container or WSL2 is short of memory. The model keeps a 32 GB
  table in host memory, not on the card, and with less than 42 GB free the server reads it from the disk
  instead and says so in its log. `LOW_RAM=1` in front of the line does that on any host.
  [What it costs](docs/serving.md#the-recipe)
- **WSL2**: loading the model from a Windows drive (`/mnt/c`) starved a tester's 32 GB host of memory.
  [What helped](docs/other-cards.md)
- **Answers are one character repeated**, and the log says `this server does not answer with text`: the
  model's kernels compute wrongly on that machine. Seen once, in `MODE=conc`, where `MODE=mtp` answered
  normally ([#526](https://github.com/syv-ai/HyperQwen/issues/526)). `bash qwen4/bench/which_switch.sh` starts
  the mode with one switch off at a time and prints which one brings the text back: add its table there.
- **A request is refused as too long**: [Modes](#modes) has the limits, [Options](#options) raises them.
- **Without Docker, the first start stops in a compile step**: [the cases testers ran into](docs/other-cards.md)

Anything else: [open an issue](https://github.com/syv-ai/HyperQwen/issues/new/choose) with the last lines of the
log.

## More

<a id="results"></a><a id="single-stream-by-workload"></a><a id="streams-and-context"></a><a id="long-contexts"></a>
<a id="serving"></a><a id="using-it"></a><a id="with-docker"></a><a id="in-a-venv"></a>
<a id="on-other-cards-and-shared-cards"></a><a id="checkpoint"></a><a id="stack"></a><a id="benchmarks"></a>
<a id="tried-and-rejected"></a>

| | |
|---|---|
| [Results](docs/results.md) | every measurement on the 3090, field reports from other cards, how many requests fit at which length |
| [Long contexts](docs/long-contexts.md) | 32k to 320k tokens on the card, and the model's 1M with `HOST_KV` |
| [Serving](docs/serving.md) | what to start it with, every knob of `serve.sh`, and why the defaults are what they are |
| [Copies and edits](docs/spec-lookup.md) | an answer that repeats the request's text, such as a file sent back with an edit, is drafted from that text: what it gives and what it takes |
| [Docker](docs/docker.md) | the image, `docker run` without compose, your own checkpoint, how it was tested, updating |
| [Other cards and shared cards](docs/other-cards.md) | what testers ran into on the 4090 and 5090, under WSL2 and in capped containers |
| [Checkpoint](docs/checkpoint.md) | what the download is, and how to convert it yourself |
| [Stack](docs/stack.md) | the vLLM base and the patch series |
| [Benchmarks](docs/benchmarks.md) | the scripts behind the numbers, and how to run them |
| [Tried and rejected](docs/tried-and-rejected.md) | what did not work |
| [Client examples](../docs/clients.md) | OpenCode and other clients; written for Qwen3.8-27B, so put in this page's URL and model name |
