# Qwen4-35B-A3B on one 24 GB SM86 card (RTX 3090)

[Quick start](#quick-start) · [Results](#results) · [Stack](#stack) · [Checkpoint](#checkpoint) ·
[Serving](#serving) · [Other cards](#on-other-cards-and-shared-cards) · [Benchmarks](#benchmarks) ·
[Tried and rejected](#tried-and-rejected) · [← main README](../README.md)

**On an RTX 3090 at 270 W: about 2,820 tok/s over 96 concurrent requests, and for one user 230 tok/s on prose, 400 on math and code and 589 on HumanEval problems (692 with the DFlash2 drafter).**

A separate track from the main series: Qwen4 needs a newer vLLM than the pin in `qwen3.8/docker/requirements.txt`,
so this directory carries its own base, patch series, converter, launcher, image and benchmarks. Nothing here
touches `qwen3.8/patches/`.

## Quick start

What you need:

- One 24 GB NVIDIA card. The numbers on this page are from an RTX 3090; the RTX 3090 Ti, 4090 and 5090 run the
  same recipe (field reports below).
- Linux, or WSL2, with a driver for CUDA 13 (tested: 615).
- 40 GB of free host memory while it serves: the 20 GB n-gram table and the token embedding stay in host memory.
- 45 GB of disk for the checkpoint, [syvai/Qwen4-35B-A3B-HyperQwen](https://huggingface.co/syvai/Qwen4-35B-A3B-HyperQwen): the
  converted weights with the MTP layer and the int4 sidecar, 43 GB, one directory for all three modes. The optional
  DFlash2 drafter is 0.8 GB more, the Docker image 11 GB (a 5 GB download).

### With Docker

The host needs Docker with the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html),
and nothing else:

```bash
git clone https://github.com/syv-ai/HyperQwen && cd HyperQwen
docker compose -f qwen4/docker-compose.yml up -d        # MODE=conc: many requests at once
docker compose -f qwen4/docker-compose.yml logs -f
```

`MODE=mtp` in front of the `up` line serves one user with the fastest single answer, `MODE=dflash` the fastest in
code, edits and worked math (it fetches the drafter too). A card runs one mode at a time: `up` with another `MODE`
replaces the container. The first `up` gets the image, fetches the checkpoint into `./models` and compiles the
kernels into a volume; a later start does none of the three.

The fetch is 43 GB and writes one line a minute to the log with what it has (`... 12.3 of 43.3 GB`). Until the
server answers, `docker compose ps` says `health: starting`. A fetch that is stopped keeps the files that are whole
and starts the others again, so let the first one run. `MODELS_DIR=/data/models` in `qwen4/.env` keeps the
checkpoint in another directory of the host.

The image is `ghcr.io/syv-ai/hyperqwen-qwen4`, built from `qwen4/Dockerfile` by CI on every push to `main`. Where
it cannot be pulled, compose builds it (`up -d --build` builds it in any case). Without compose:

```bash
docker build -f qwen4/Dockerfile -t hyperqwen-qwen4 .
docker run --init --gpus all --ipc host -p 127.0.0.1:8000:8000 -v "$PWD/models:/models" \
  -v hyperqwen-qwen4-cache:/cache -e MODE=mtp hyperqwen-qwen4
```

The knobs of the table below are environment variables of the container. With compose they go in front of the
`up` line, as `MODE` does, or into `qwen4/.env`; a variable that the compose file does not list under
`environment` reaches the container only from `qwen4/.env`. What is given in front lasts until the next `up`:
an `up` without it starts the server without it, so a mode, a key or `BIND` that should stay goes into
`qwen4/.env`. With `docker run` each is `-e NAME=value`. Arguments for `vllm serve` follow `serve` after the image
name (`... hyperqwen-qwen4 serve --max-num-batched-tokens 4096`), and with compose they are `SERVE_ARGS`
(`SERVE_ARGS="--gpu-memory-utilization 0.85"`).

With `MODEL=/models/<directory>` the container serves the checkpoint in that directory of the mount as it is and
asks the Hub nothing: one you converted yourself, or one you copied to a machine without network. Without `MODEL`
the first start needs the Hub even when the files are there, because it checks them against the Hub's list for
the pinned revision; a start after that needs no network.

Compose gives the container the first card, as its device 0. For another one put `GPU_COUNT=all` and
`CUDA_VISIBLE_DEVICES=<index>` into `qwen4/.env`. A `CUDA_VISIBLE_DEVICES` of the shell is not passed on: it
numbers the host's cards.

**How this was tested** (2026-12-08). The Dockerfile's steps ran one by one on the 3090 box, and what they made was
started there from its entrypoint in all three modes. It fetched the checkpoint and the drafter at their pinned
revisions, compiled its kernels with the image's own toolkit (11 minutes to the first `/health` in `MODE=mtp`, 8 in
`MODE=dflash`, 4 in `MODE=conc`; a later start takes 3 and fetches and compiles nothing), and in each mode gave the
tokens and logprobs of the venv install's saved runs (`repeat_check.py` with `COMPARE=`) and QA 65/65. Rates were
the venv's within 3%: 96 streams 2790 tok/s against 2838-2844 the same day, one stream 192, `MODE=mtp` prose /
math / code 229 / 388 / 402 against 230 / 397 / 406. That box is itself a container and cannot run a Docker
daemon, so the image ran there unpacked, under [udocker](https://github.com/indigo-dc/udocker). CI builds the
image and resolves the compose file (`docker compose config`) on every pull request; `docker run --gpus all` and
`docker compose up` are what we have not run ourselves. Testers did: one ran the same package list under Docker
Desktop with the WSL2 backend ([On other cards and shared cards](#on-other-cards-and-shared-cards)), one built the
image and started it with compose on two A4000s, with `MODEL` and `DRAFT` given and so without the fetch (PR #499).

The fetch changed after that: it takes the list of files from the Hub, writes the revision into its mark and ends
on a stop. It ran on the same box against the real Hub, outside a container. Stopped after 45 s, the entrypoint
ended one second after the signal, with 14 of the 38 files whole. A start without the Hub refused the directory.
The next start removed the eight partial files, fetched the rest in 6.5 minutes and left the 13 weight files byte
for byte those of the checkpoint the numbers here were measured with, and a start after that asked the Hub nothing.
`qwen4/bench/test_docker_entrypoint.sh` takes the same paths against a stub Hub in every image build. Not run yet:
that fetch inside a container under a Docker daemon.

### In a venv

Besides the list above: a CUDA toolkit whose `nvcc` is on `PATH` (the first boot compiles one module with it),
[uv](https://docs.astral.sh/uv/), `git` and GNU `patch`.

```bash
git clone https://github.com/syv-ai/HyperQwen && cd HyperQwen

# 1. the vLLM nightly wheel and this track's patches, in a venv of their own
VENV=$PWD/venv-qwen4 bash qwen4/install.sh
source venv-qwen4/bin/activate

# 2. the checkpoint
hf download syvai/Qwen4-35B-A3B-HyperQwen --local-dir models/Qwen4-35B-A3B-HyperQwen

# 3. serve one of the modes (a card runs one at a time)
MODE=conc MODEL=$PWD/models/Qwen4-35B-A3B-HyperQwen bash qwen4/serve.sh    # many requests at once
MODE=mtp  MODEL=$PWD/models/Qwen4-35B-A3B-HyperQwen bash qwen4/serve.sh    # one user, the fastest single answer

# optional: the DFlash2 drafter, faster than the model's own MTP head on code, edits and worked math
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2
MODE=dflash MODEL=$PWD/models/Qwen4-35B-A3B-HyperQwen DRAFT=$PWD/models/Qwen4-35B-A3B-Dflash2 bash qwen4/serve.sh
```

Both installs keep the checkpoint in `./models` under the same name, so one download serves either. What Docker
fetched usually belongs to root: the venv serves it as it is (skip step 2), and `sudo chown -R $USER models` comes
first if `hf download` is to write there. To make the checkpoint yourself from the NVFP4 release, see
[Checkpoint](#checkpoint).

### Using it

The server listens on `127.0.0.1:8000` once it logs `Application startup complete.`, and `[qwen4 warm-up] done`
follows when the first-use kernels are compiled (on our 3090 box two minutes to the first line and 5 s more to the second; the first boot of a fresh install compiles the kernels and takes 7 to 8 minutes and half a minute). It is `vllm serve`'s OpenAI API with the model name
`qwen4`, with tool calling on:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4", "max_tokens": 200,
  "messages": [{"role": "user", "content": "Explain what a mixture-of-experts layer does, in three sentences."}],
  "chat_template_kwargs": {"enable_thinking": false}}'
```

| you want | start it with |
|---|---|
| the most tokens per second over many requests | `MODE=conc`: up to 96 requests at a time (80 with a checkpoint that has no int4 sidecar), each with up to 2048 tokens of context. The requests share the KV cache: 96 at a time have about 560 tokens each, prompt and answer together, 48 have 3k and 16 have 13k ([Streams and context](#streams-and-context)). When the running requests need more, vLLM preempts some and resumes them later |
| the fastest single answer | `MODE=mtp`: speculative decoding with the model's own MTP head, 1 to 8 draft tokens per step by how the request's drafts fare; 2 requests at a time, 4096 tokens each |
| the fastest single answer in code, edits and worked math | `MODE=dflash` with `DRAFT=<drafter directory>`: speculative decoding with the DFlash2 drafter, 1 to 7 draft tokens per step. Faster than `MODE=mtp` where most drafts are kept (HumanEval problems at 692 tok/s against 589), slower on prose (208 against 230) |
| long prompts | `MML=32768 SEQS=4` in front of the `conc` or the `mtp` line, and `KVM=1600000000` too in `MODE=mtp`; `MML=32768 KVM=1500000000` in `MODE=dflash` (on the 3090 a 26k-token prompt starts to answer after 5 s and then runs at 186 tok/s in `MODE=conc`, 260 in `MODE=mtp` and 250 in `MODE=dflash`; four 13k-token prompts at once fit in `conc` and `mtp`, two in `dflash`). One request with up to 320k tokens of context: `MODE=conc MML=327680 SEQS=1 KVM=3600000000` (first token after 66 s, then 170 tok/s), and up to the model's 1M tokens with `HQ_MOE_MANAGED=1` (slowly: see [Long contexts](#long-contexts)) Past 320k tokens: `HOST_KV=11` in front of the `conc` line keeps the context's K/V in 11 GiB of host memory, for one request of up to 1M tokens (a 1M-token prompt starts to answer after 295 s) |
| a long prefix that repeats (a document or a system prompt asked again; of a chat's earlier turns the prompt, not the answer) | `--enable-prefix-caching` after the `MODE=mtp` or the `MODE=dflash` line: what the cache holds is not read again (on the 3090 a 26k-token prompt then starts to answer after 0.12 s, not 5 s). It takes room in the KV cache (18% in `MODE=mtp` with `MML=32768 SEQS=4 KVM=1700000000`), and `MODE=conc` refuses it: see [Serving](#serving) |
| to reach it from another machine | `VLLM_API_KEY=<key>` in front and `--host 0.0.0.0` at the end, with compose `VLLM_API_KEY=<key> BIND=0.0.0.0` in front; as shipped it listens on 127.0.0.1 without a key |
| another port | `PORT=8001` in front |
| the answer without the reasoning block | `"chat_template_kwargs": {"enable_thinking": false}` in the request, as above |

Everything after the script name goes to `vllm serve`, and the knobs are listed at the top of `serve.sh` and
under [Serving](#serving).

**The int4 sidecar.** The checkpoint carries `w4_gptq.safetensors`, which puts the two GDN projections of every layer in int4 instead of int8. That frees 0.6 GB for the KV cache, which is what takes `MODE=conc` from 80 to 96 requests, and it makes every step a little faster ([Results](#results) has the numbers with and without it). `serve.sh` uses the sidecar when it is in the checkpoint directory. A checkpoint you convert yourself has none until you make one from a calibration run over text of your own: the three commands are under [Checkpoint](#checkpoint).

**Updating.** The patches are applied to the venv's vLLM, and `apply.sh` refuses a venv that carries another
series. After a `git pull` that changes `qwen4/patches/`, make the venv again (remove `venv-qwen4`, rerun
`install.sh`), or with Docker `docker compose -f qwen4/docker-compose.yml pull` (`build` where the image is built
locally) and `up -d` again, with what was in front of it the first time. The checkpoint stays as it is unless the
converter changed: an image that pins another revision of it fetches what changed at its next start.

**If the first boot fails**, see [On other cards and shared cards](#on-other-cards-and-shared-cards): an old
system `nvcc`, a card that other processes use and a memory-capped container are the cases reviewers ran into.

## Results

Measured on a rented RTX 3090 (vast.ai, driver 615, 270 W cap, shared Broadwell host), 2026-12-05 to 12-08:

| workload | result |
|---|---|
| 96 concurrent prose streams, closed loop, 512 tokens, T=0.7 (`MODE=conc`) | **2811-2831 tok/s** sustained (64: 2654-2655, 48: 2306-2315, 32: 1911-1914, 24: 1622-1629, 16: 1292-1308). With `HQ_MOE_SHARE=0`: 2740-2759 (64: 2564-2567, 48: 2241, 32: 1880-1884, 24: 1556-1570) |
| single stream, no speculation (`MODE=conc`) | 184-195 tok/s |
| single stream, MTP head (`MODE=mtp`), streamed, greedy | prose 230-231 tok/s, math 400, code 408 (1.67 / 4.79 / 4.25 tokens per step), TTFT ~80 ms; HumanEval problems 589, GSM8K 472 |
| single stream, DFlash2 drafter (`MODE=dflash`), streamed, greedy | prose 206-209 tok/s, math 449-452, code 435-437 (1.75 / 5.52 / 4.78 tokens per step); HumanEval problems 692, GSM8K 544 |
| quality, int8 dense + int4 GDN projections + int8 HC + NVFP4 experts + int8 GDN state | arithmetic QA 65/65 one question at a time; with 32 or 65 at a time one borderline question (350, answered 310) flips in about one run in five, with `moe-share` and without; NLL 1.563 on the mixed eval set (1.553 with int8 GDN projections); with 20-96 unrelated texts in every step the NLL of 343k tokens stays within 0.002 of the unshared router's (`moe-share`) |

**If you serve `MODE=mtp` to more than one request at a time, update to `gdn-replay-conv-window`** (2026-12-07).
Before it, a request that decoded while another request's prompt was still being read could return a few right
words and then confident nonsense; the mode had that from the start. Requests one at a time, which is what
every MTP number on this page measures, and `MODE=conc` were not affected. With the fix
`bench/overlap_check.py` flags none of 48 answers (2 and 4 prompts of 1k to 13k tokens at once, 29 of them from
a request that decoded next to another one's prompt); before it, that request was flagged in 3 runs of 3.

**If you serve `MODE=dflash` with prompts of more than 2,048 tokens, update to `gdn-null-state-scatter`**
(2026-12-08, PR #504). Before it, the drafter read what padded rows had written into the shared null block in
place of the context that had left its window. The target then rejected nearly every draft (it kept 0.01-0.03 of
them on a 2,333-token prompt, 0.33-0.49 with the fix): greedy answers were right, but hardly faster than without
a drafter, and with sampling an answer could turn into a run of `!` (58 to 61 of 64 tokens at temperature 0.6
and three seeds, none with the fix). Prompts inside the window, which is what the DFlash2 row above measures,
`MODE=mtp` and `MODE=conc` were not affected. `bench/check_dflash_null_block.py` tells the two apart on a
running server.

Without the int4 GDN projections (no GPTQ sidecar: what a checkpoint you converted yourself serves until you make one), on the full
series: 64 streams 2661 tok/s, 48: 2260, 24: 1576, single stream 173, MTP prose 212 / math 290 / code 300 (two
drafts in every step, the MTP weights of before 2026-12-07), QA 65/65
in both modes. 80 streams gave 2525 tok/s with 24 preemptions: its 2.0 GB of KV cache hold 93k tokens, so 80
long answers at once do not all fit. With the bf16 GDN state (`HQ_GDN_STATE_INT8=0`): 64 streams 2212 tok/s. The mixed
eval set is 56 texts, 61k tokens: Gutenberg books, Python sources, technical docs, and Wikipedia in English, German,
Danish and French. The score repeats from run to run (1.5632 twice in a row, and again on a boot with `moe-share`, where its requests run alone); before `moe-align-order` and
`w8-splitk-order` it moved by about 0.003.

Field reports from the PR #499 review, each with this track's recipe at `serve.sh` defaults (QA 65/65 on all):

| card | 48 / 96 streams | single stream | MTP K=2 prose / math / code | notes |
|---|---|---|---|---|
| RTX 4090 (SM89, 450 W), `ea0b869` and `022088e` | 48: 2651-2659 tok/s, at `022088e` 2894-2983 | 173 | 204-213 / 291-298 / 297-303, at `022088e` 207 / 294 / 293 | of the custom kernels only `moe-fp4-decode` is active. At `022088e` `repeat_check.py` passes in both modes, and `overlap_check.py 13000 4 3` in `MODE=mtp` flags 0 of 12 answers, 9 of which decoded while another prompt was being read |
| RTX 5090 (SM120, 600 W), `8154f26` and `022088e` | 48: 4269-4328 tok/s, at `022088e` 4437-4497; 96: 6093; 128: 7312 (`SEQS=128 KVM=4000000000`) | 263 | 292-297 / 410-412 / 415-417, at `022088e` 299 / 408 / 425 | needed `--moe-backend marlin` (now the default here); found the int8-state prefill bug fixed by `gdn-state-int8-prefill` (NLL 3.20, at `022088e` 1.851). `moe-share` against `HQ_MOE_SHARE=0` on alternating boots: +2.2% at 48 streams, +2.0% at 64, +3.1% at 80, +2.9% at 96, +1.6% at 128, every run with sharing above every run without. `repeat_check.py` passes in both modes, QA 65/65 also with 32 and 64 questions at a time |
| RTX 3090 Ti (SM86, 350 W, Ryzen 5950X), `b58a21e` and `1f4affd` | 96: 3521 tok/s, no preemption | 213 (207 at 55k context) | 266 / 387 / 376 | the reporter's host runs gpu-unlock, a third-party kernel module that lifts the GeForce tensor-core rate cap (not part of this track, not tested here); prefill 8.5k tok/s at 1k, 7.9k at 55k; llama.cpp (UD-IQ4_XS) on the same card: 127 single, 142 / 209 / 204 with MTP. At `1f4affd`, with the vision tower served (a local change to `serve.sh`) and `MODE=mtp SEQS=8 MML=122880 KVM=1700000000 HQ_LM_SCREEN=0`: 22 A4 pages as images (47k tokens), a 100k-token prompt, eight 14k-token prompts at once, tool calls and `json_schema` output work, `overlap_check.py` flags 0 of 12 answers at 4 streams and 0 of 24 at 8, peak 23,784 of 24,564 MiB. Found the prefix-cache corruption (`gdn-replay-prefix-cache`) and the MTP experts' scale (see [Checkpoint](#checkpoint)) |
| RTX 3090 (SM86, 350 W, WSL2 on Windows 11, the card also drives the desktop), `ebe6be3` and `022088e` | at `022088e` 48: 2464 tok/s, 80: 2752 | - | 193-206 / 277-281 / 291-297 (AL 1.73 / 2.53-2.56 / 2.51-2.52), at `022088e` 210-223 / 307-309 / 318-319 | 5-10% under this page's MTP numbers despite the higher power limit; the reporter suspects WSL2 and the display, not isolated. Startup 610 s with the shards on NTFS through `/mnt`. Found FlashInfer's first-boot build using an older system `nvcc` (see the notes below); at `022088e` the first boot gets through on its own with Ubuntu's `nvcc` 12.4 first on `PATH` (ready after 581 s), `repeat_check.py` passes in both modes and `overlap_check.py` flags 0 of 6 answers. The same commit also runs under Docker Desktop (WSL2 backend) from an image the reporter built, ready after 713 s on a cold cache, with the same MTP rates |
| 2x RTX A4000 (TP2), `b58a21e`, `7e23fbb` and `022088e` | 24: 1315-1322 tok/s | - | 177 / 248 / 252 (AL 1.71 / 2.54 / 2.49) | Eager at the first two commits: NLL on the default docs at 8192 context 1.639-1.643; int8 vs bf16 GDN state 1.6387 vs 1.6399 (ranges overlap). int4 vs int8 GDN projections (int8 state, 8 slots, no MTP): 18.1 vs 19.0 tok/s at 1 client and 127 vs 131 at 8, NLL 1.650 vs 1.639, 410 MiB less per GPU. On that setup the int4 projections buy memory, not speed. At `022088e` (`MML=4096`, MTP K=2): found that the LM-head screen returned one rank's shard of the vocabulary (QA 17/65 one question at a time in `MODE=conc`, 14/65 in `MODE=mtp`) and fixed it in PR #500 (`lm-head-screen-tp`: 65/65 in both, `repeat_check.py` 14 of 14 in both). The stream and MTP columns are from that run, the MTP one with the reconverted MTP experts |

The 3090 Ti numbers are above this page's 3090 numbers for three reasons that are not the software: 350 W against
this box's 270 W cap, faster memory, and the host-side tensor-core unlock, which this track has not been measured
with on a plain 3090.

### Single stream by workload

One request at a time, greedy, on the four prompts of the [qwen4_fast](https://github.com/chenwainuo/qwen4_fast)
board (256 new tokens) and on its HumanEval-164 and GSM8K-200 runs (512 new tokens, thinking off), with
`bench/board.py` and `bench/suites.py` on the 3090 at 270 W, 2026-12-08 (the two DFlash2 columns 2026-12-09, with
`dflash2-draft-fast`). A cell is decode tok/s with the tokens
per step in parentheses; a suite cell is the number solved, then the mean of the problems' rates and the fastest
problem, with the tokens per step of the whole suite. The last column is what qwen4_fast publishes for an RTX
3090 with its own engine and 3-bit experts (`BENCHMARK_REPORT.md`, 2026-12-08), not a run of ours:

| workload | `MODE=mtp` | `MODE=dflash` | MTP, 2 drafts in every step (`ADAPT=0`) | DFlash2, 7 drafts in every step (`ADAPT=0`) | qwen4_fast, published |
|---|---|---|---|---|---|
| prose essay | 288.6 (2.31) | 263.6 (2.37) | 303.3 (2.21) | 244.0 (2.44) | 205.0 (2.52) |
| quicksort with comments | 424.2 (3.94) | 451.4 (4.49) | 357.8 (2.61) | 474.7 (4.74) | 304.9 (3.85) |
| 20 JSON records | 465.0 (4.74) | 451.1 (4.49) | 381.9 (2.78) | 450.7 (4.49) | 410.5 (5.12) |
| a rename in a 30-line file, 212 tokens | 625.9 (7.07) | 737.3 (7.57) | 391.1 (2.94) | 734.6 (7.57) | 606.1 (7.89); 654.2 with its prompt lookup |
| the same four with thinking on | 303.4 / 371.4 / 380.2 / 511.0 | 299.2 / 397.1 / 366.9 / 535.2 | 316.4 / 329.2 / 339.7 / 383.0 | 300.6 / 418.4 / 364.0 / 531.5 | 290.7 / 337.5 / 325.3 / 459.8 |
| HumanEval-164 | 151/164, 588.6, 702.5 (6.34) | 153/164, 691.5, 845.2 (6.77) | 149/164, 386.2, 425.7 (2.87) | 153/164, 694.9, 856.6 (6.77) | 149/164, 563.7, 640.0 (7.17) |
| GSM8K-200 | 194/200, 471.6, 611.7 (4.49) | 196/200, 544.2, 811.9 (5.08) | 193/200, 369.0, 405.3 (2.70) | 195/200, 557.4, 806.7 (5.22) | 196/200, 463.7, 591.5 (5.82) |

Without a drafter every row is 194 tok/s: a step takes 5.15 ms and yields one token, and a prompt
is read at 5,854 / 5,677 tok/s (2,048 / 8,192 tokens; qwen4_fast publishes 5,337 / 5,197). With the MTP head a step
takes about 6.0 ms and 0.72 ms more per draft token (a row to verify and a pass of the head), with DFlash2 about
7.0 ms and 0.43 ms more per draft token (a row to verify; the drafter makes all seven in one pass). What decides
a cell is how many of the drafts the target keeps, and that depends on the text: of eight tokens the MTP head
drafts in a step it keeps 1.3 on prose and 4.7 on code. So `MODE=mtp` and `MODE=dflash` pick the number of drafts
per step from how the request's own drafts fared (`spec-adapt-k`): few on prose, all of them on code and copies.
Replayed through the rule, the acceptance recorded for 40 texts gives 5% more tokens per second than the best
single count for all of them (four drafts), and between 2.1% less and 2.7% more than the best count of each kind
of text. One prompt does not compare cleanly across the columns: a step with other rows differs in its last bits,
and the answers part ways after some tokens (three of `repeat_check.py`'s seven prompts within 48 tokens), so a
cell and its neighbour need not be the same text.

Neither drafter changes what the model answers beyond the last bits of a step: the target verifies every token.
HumanEval and GSM8K score alike in the four columns, arithmetic QA is 65/65 in each, `repeat_check.py` passes and
`overlap_check.py` flags no answer in both modes. qwen4_fast also keeps a lookup of the prompt for long copies
(1,042 tok/s on a 220-line edit); nothing here does that yet.

For reference, Strata (llama.cpp fork, UD-IQ4_XS + MTP) reports about 230 tok/s prose and 250 code single-stream
on a 3090.

### Streams and context

How many requests `MODE=conc` runs at a time and how long each may be come out of the same KV cache. A running
request takes 17 pages whatever its length (its GDN states and the rest of its fixed state, 20.7 MB) and one page
more per 112 tokens of context, prompt and answer together. A page is 1.22 MB, and the launcher's 2.6 GB are
2,133 of them. So the more requests run, the shorter each can be:

| requests at a time | 96 | 64 | 48 | 32 | 24 | 16 | 8 |
|---|---|---|---|---|---|---|---|
| tokens of context for each | 560 | 1.8k | 3.0k | 5.5k | 8.0k | 13k | 28k |

96 at a time is for short requests: the 2811-2831 tok/s above are one-line prompts with 512-token answers, 22
pages each. When the running requests need more pages than there are, vLLM preempts some: it frees their pages and
reads their context again later. The answers do not change, the reading is done twice. The log's
`GPU KV cache size: 121,344 tokens` is not a sum that the requests share: it is `MML`, 2048 tokens, times the 59
requests of that length that fit.

For longer requests set `MML`, the longest request the server accepts, and a `SEQS` that fits, so that a request
too many waits in the queue instead of being preempted: 2133 / (17 + `MML` / 112), which is `MML=4096 SEQS=39`,
`MML=8192 SEQS=23` or `MML=16384 SEQS=13` in front of the `conc` line. Measured with `bench/ctx_bench.py` on the
3090 with `MODE=conc MML=16384`: prompts cut from books and Wikipedia, answers of 256 to 768 tokens, closed loop,
120 s after 30 s of warm-up (2026-12-09):

| requests at a time | prompt | output tok/s | prompt tok/s | requests a minute | first token, median / p90 | KV cache at most | preemptions |
|---|---|---|---|---|---|---|---|
| 96 | 444 tokens | 1570 | 1428 | 193 | 2.39 / 3.27 s | 100% | 87 |
| 96 | 844 | 1371 | 2349 | 167 | 7.15 / 8.47 s | 100% | 57 |
| 64 | 1,044 | 1245 | 2540 | 146 | 0.66 / 0.91 s | 89% | 0 |
| 48 | 1,544 | 943 | 2920 | 114 | 0.59 / 0.95 s | 76% | 0 |
| 32 | 2,794 | 643 | 3608 | 78 | 0.68 / 1.18 s | 68% | 0 |
| 24 | 4,043 | 484 | 3807 | 56 | 0.88 / 1.61 s | 64% | 0 |
| 16 | 6,043 | 326 | 4079 | 40 | 1.23 / 2.34 s | 56% | 0 |
| 8 | 12,043 | 187 | 4315 | 22 | 2.34 / 3.80 s | 48% | 0 |

With long prompts most of a step is reading them, 1,024 prompt tokens per step next to the streams that decode
(`--max-num-batched-tokens`), so the output rate falls as the prompts grow and the requests a minute are the
figure to plan with. The first two rows are what happens past the table above: the server keeps answering, with
preemptions and a first token after seconds. The same boot ran the one-line shape at 2861 tok/s: a larger `MML`
costs short requests nothing.

### Long contexts

The model takes up to 1,048,576 tokens of context. `MML` is what the server accepts, and the KV cache (`KVM`, in
bytes) has to hold it: a token of context costs 10.9 KB in `MODE=conc`, 12.2 KB in `MODE=mtp` and 11.1 KB
in `MODE=dflash`. One request at a time (`SEQS=1`) on the 3090, greedy summaries of up to 256 tokens:

| mode | in front of the serve line | prompt tokens | first token after | decode |
|---|---|---|---|---|
| conc | `MML=131072 SEQS=1` (the default cache holds 235k tokens) | 26k / 60k / 100k / 126k | 4.8 / 11.0 / 18.6 / 24.0 s | 188 / 185 / 182 / 180 tok/s |
| conc | `MML=327680 SEQS=1 KVM=3600000000` (holds 329k tokens, 0.46 GB of the card stay free) | 200k / 320k | 38.9 / 66.4 s | 175 / 170 tok/s |
| mtp | `MML=163840 SEQS=1 KVM=2200000000` (holds 175k tokens, 0.7 GB stay free) | 126k / 158k | 24.4-25.9 / 31.5-37.4 s | 342-343 / 269-271 tok/s |

The prompt is read at about 5,000 tokens per second at every length. The 126k (mtp), 158k, 200k and 320k
prompts were each sent twice and gave the same answer both times (`qsa-topk-order`), and of three codes planted
at 10%, 50% and 90% of the text all three came back at 126k and 158k tokens in `MODE=mtp` and at 200k and 320k in
`MODE=conc`. 320k tokens is what fits on a 24 GB card next to the weights: with an `MML` the cache cannot hold,
vLLM refuses the boot and prints the largest `MML` it could serve.

In `MODE=conc` a server started with `SEQS=1` answers a one-line prompt later: its first token comes after
212-274 ms instead of 75. vLLM derives the batch sizes that get a CUDA graph from `--max-num-seqs`, for one
request at a time those are 1 and 2 tokens, and a longer prompt is read without a graph. Decode is not affected
(194 tok/s). With a drafter and with `HOST_KV` (next) the launcher names the sizes itself.

**Past 320k tokens, up to the model's 1M: `HOST_KV`.** What runs out on the card is the attention K/V: 512 bytes
per token in each of the 20 attention layers, 10 GiB for 1M tokens next to 20.2 GiB of weights. With
`HOST_KV=<GiB>` in front of the serve line the K/V are kept in that much pinned host memory, and the card keeps
what finds them and what a step reads: the index that the sparse attention searches (32 bytes per token and
layer, 0.64 GB at 1M tokens), the GDN state, the pages being written and, for each layer, a buffer of the rows
read last. A decode step takes its rows from that buffer and fetches the ones that are not in it; a prefill chunk
gathers the rows its queries selected. The weights stay on the card and nothing pages.

    HOST_KV=11 MODE=conc MODEL=<checkpoint> bash qwen4/serve.sh

11 GiB hold 1,153k tokens, so one request can have the model's 1,048,576; a smaller pool gives a shorter limit
(100,000 tokens per GiB, `MML` overrides). With `HOST_KV` the launcher serves one request at a time (`SEQS=1`),
keeps 1.5 GB of KV cache on the card, reads prompts in chunks of 4096 tokens and names the batch sizes that get a
CUDA graph (vLLM's own list for one request at a time would leave a short prompt without one). On the 3090, one
request at a time, greedy summaries of 600 tokens:

| in front of the serve line | prompt tokens | first token after | decode | most of the card's 24,576 MiB in use |
|---|---|---|---|---|
| `HOST_KV=11`, `MODE=conc` | 300k / 500k / 1,000k | 58 / 113 / 295 s | 154 / 148 / 129 tok/s | 23,552 MiB |
| `HOST_KV=6`, `MODE=mtp` (up to 524,288 tokens) | 300k / 500k | 63 / 124 s | 215 / 211 tok/s | 23,574 MiB |

A 1M-token prompt starts to answer after 295 s where `HQ_MOE_MANAGED=1` (below) takes 825, and is then decoded at
129 tok/s instead of 27-35.

Twelve codes planted at even distances in the prompt, with the question for all of them at its end, come back
under their archives' names at 300k, 400k and 1M tokens in `MODE=conc` and at 300k and 400k in `MODE=mtp`.
At 500k tokens ten of the twelve come back, and the two that are missing are the same with the tier in
`MODE=conc` and with all of the K/V on the card (`HQ_MOE_MANAGED=1 MML=524288`: the same answer and the same
log-probabilities, to the last bit). `MODE=mtp` returns eleven there, and ten with prefix caching. That miss is
the model's on that text, not the tier's. The arithmetic QA is 65/65 in both modes with the tier.

The answers are the card's own. With the same chunk size, the log-probabilities of every token of an answer and
of the five likeliest alternatives of each are the same to the last bit with the K/V on the card and with most
of them in host memory: at 300k tokens against a boot without the tier (chunks of 1024: a 276-token summary and
the list of twelve codes), at 500k tokens against `HQ_MOE_MANAGED=1` with all of the K/V on the card (chunks of
4096: the list of codes), and in `MODE=mtp` at 90k tokens against a boot with everything on the card and at 300k
and 500k between card caches of 1.2, 1.4 and 1.5 GB.
The 4096-token chunk that the launcher sets with `HOST_KV` changes the last bits, as it does without the tier
(below): `repeat_check.py` against a default boot differs in one of 21 checks, the log-probabilities behind its
prompt of two 1024-token chunks. An answer does not depend on the requests the server had before it.

What it costs. Host memory: the server's processes hold 48.0 GiB with the 11 GiB pool and 37.3 without it, and
vLLM refuses the boot when the pool does not fit what the host has free. Short requests: behind a one-line prompt
`MODE=conc` decodes 185 tok/s with the tier and 194 without, and the first token comes after 92 ms instead of 75.
In four of the ten boots whose first seconds we measured, a step took three times as long for the first 15 to
30 s after the server answered (a one-line prompt at 57 tok/s) and then not again. It did not come back in five
boots in a row, with the same pool and also right after a server that had read a long prompt was stopped, and we
have not found the cause. And by default it is one request at a time. `SEQS=4` in front serves several long
prompts next to each other while the pool holds them: four prompts of 150k to 180k tokens with six planted codes
each, sent together, all came back complete. They are read one after the other (first tokens after 27, 56, 88
and 121 s); a request that is already answering gets one token per chunk of another's prompt, 1 tok/s, and
124-134 tok/s once the prompts are read.

`MODE=mtp` takes `HOST_KV` up to 524,288 tokens (90,000 per GiB: `HOST_KV=6`). The MTP layer, the bf16 GDN state
and the drafts take 1.2 GB more of the card than `MODE=conc`: with that mode's settings a 300k-token prompt left
400 MiB of the card free and a 1M-token prompt killed the engine. So the launcher stops at half the length,
keeps 1.2 GB of KV cache on the card and leaves out the LM head's screen (0.5 GB; `HQ_LM_SCREEN=1` puts it
back). PR #512 ran MTP at that length and without the screen too, with 1.45 GB of card cache. A step drafts up
to 3 tokens, not 8: the tier's pages have no room for the replay ring (`HQ_GDN_REPLAY=0`: a GDN state block per
draft token), and on SM86 the kernel that resolves which rows are on the card has shared memory for 3 drafts
(`K=4` is refused). A one-line prompt has its first token after 0.11 s. With `--enable-prefix-caching` after the
line, a 500k-token text that was read once (127 s) answers the next question about it after 0.8 s; as without
the tier, the answers of a boot with the flag differ in the last bits from those of a boot without it.
`MODE=dflash` drafts 7 tokens and does not take `HOST_KV`.

The tier is vLLM's HiSparse (`HiSparseConnector`), which the pinned vLLM carries. PR #512 made it start and hold
1M tokens on a 24 GB SM86 card (`hisparse-sm86`): the KV planner keeps HiSparse's own groups, and the stock
prefill staging, which copies every page of a request to the card for every layer of every chunk, gathers in
slices and reuses one buffer instead of running out of memory. `hisparse-prefill-rows` stages the rows a chunk's
queries selected instead. Past 500k tokens that is about 300,000 rows a call whatever the length, 32% of the
request's rows at 860k, and the 1M-token prompt is read in 295 s instead of 348, to the same answer bit for bit
(`HQ_STAGE_SELECTED=0` is the stock staging; the PR measured 364 s on a 3090 Ti at 370 W). The paper this started
from, MFlashKV (arXiv 2612.09588), goes a tier further: the K/V on NVMe, read through a GPU-driven RDMA engine
with a trained lookahead indexer. That needs Hopper-class cards, a RoCE NIC and a kernel module, and what it
compares itself with as the DRAM baseline is this tier.

**The other way past 320k tokens: `HQ_MOE_MANAGED=1`**, slower than `HOST_KV` at both lengths measured and kept
for comparison. 16.9 GiB of the 20.2 GiB of weights are the routed
experts, and a decode step reads 8 of the 256 experts of a layer. With `HQ_MOE_MANAGED=1` in front of the serve
line the experts live in CUDA managed memory: the host keeps a copy of all of them (16-17 GB more RAM), the card
holds the ones that fit beside the KV cache, and an expert that is read while it is not on the card is paged in.
`KVM` can then be larger than what the weights leave free. `MODE=conc`, `--max-num-batched-tokens 4096` at the end
of the serve line, on the 3090:

| in front of the serve line | experts on the card | prompt tokens | first token after | decode |
|---|---|---|---|---|
| `HQ_MOE_MANAGED=1 MML=524288 SEQS=1 KVM=5800000000` (holds 531k tokens) | about 88% | 500k | 246 s | 57-75 tok/s |
| `HQ_MOE_MANAGED=1 MML=1048576 SEQS=1 KVM=11600000000` (holds 1,064k tokens) | about 56% | 1,000k | 824-827 s | 27-35 tok/s |

Each prompt was sent twice, once with the three planted codes (all three came back, at 500k and at 1M tokens) and
once for a summary. The paging is the price: a prefill chunk reads every expert of every layer, so the prompt is
read at 2,030 tokens per second with the 531k cache and at 1,210 with the 1,064k cache, against about 6,000 when
everything is on the card, and a 26k-token prompt sent to the server that could take 1M decodes at 36 tok/s.
The output is that of ordinary memory, bit for bit (the 200k-token answer above, and `repeat_check.py` against a
boot without the knob in both modes). Use it only with a cache that does not fit otherwise: the default caches
fill the card to its last 100 MiB, so with the knob a few experts page there too (single stream 79-85 tok/s
instead of 192), and the server takes up to two minutes longer to boot. Linux only: under WSL2 the driver does
not page managed memory in on demand (`cudaDevAttrConcurrentManagedAccess` is 0), and the server stops at load
with a message that says so (PR #499 report, where it first stopped with `cudaMemPrefetchAsync failed with CUDA
error 101`).

A second RTX 3090 confirmed it at `022088e` (PR #499: 350 W, driver 610, Docker, 153 GiB of host memory): 432k
prompt tokens with the 531k cache start to answer after 358 s and decode at 55 tok/s, 858k with the 1,064k cache
after 720 s and at 24 tok/s (rates over 21 tokens), and the three planted codes came back at both lengths. The
host's copy of the experts was not counted against the container's memory limit there: the host's free memory
fell by 55 GiB while the container showed 42 GiB of its 46 GiB limit, and a 60 GiB host that also ran other
services went into swap during the boot. Size the host by its free memory.

A larger prefill chunk reads a prompt a little faster. With `--max-num-batched-tokens 4096` at the end of the
serve line (`serve.sh` passes 1024) a 126k-token prompt starts to answer after 20.9 s instead of 23.9, a 3.5k-token
prompt in `MODE=mtp` after 0.56-0.60 s instead of 0.67-0.82, and 0.56 GB less of the card stay free (0.66 GB in
`MODE=mtp`); the NLL of the mixed eval set is 1.5643 against 1.5632. Measured again on the 3090 (2026-12-09,
`MODE=mtp`): prompts of 1.5k / 2.5k / 3.5k tokens start to answer after 0.26 / 0.41 / 0.56 s instead of 0.32 /
0.48 / 0.66, and with `MML=32768` an 8k-token prompt is read at 6,290 tok/s against 5,420-5,470 and a 26k-token one
at 6,040-6,070 against 5,180-5,220, for 0.81 GB more of the card (22.8 of 24 GB in use; 23.0 in `MODE=dflash`
before `dflash2-draft-fast` took 0.2 GB off its drafter, and the times are the same there). 2048 gives about
half of that for 0.33 GB. 8192 does not fit next to the single-stream defaults: its first prompt runs out of
memory and the engine stops.

Several long prompts at once, from the RTX 4090 report at `5af0836` with `MML=32768 SEQS=4` (the 2.0 GB of KV that
`MODE=conc` takes without the GPTQ sidecar hold 173k tokens, `KVM=1600000000` holds 115k in `MODE=mtp`). Greedy chats of 256
tokens, one burst per row, so a stream's decode rate includes the steps it spent behind the other streams'
prefill chunks:

| mode | streams x prompt tokens | TTFT median (max) | decode per stream, median (min) | aggregate |
|---|---|---|---|---|
| conc | 4 x 876-1326 | 0.54 s (0.69) | 119 (104) tok/s | 381 tok/s |
| conc | 4 x 13096-17210, two runs | 3.08 / 3.19 s (5.16 / 4.94) | 67 / 73 (45 / 49) | 143 / 148 |
| conc | 1 x 26256 | 2.08 s | 173 | |
| mtp | 4 x 876-1326 | 1.59 s (1.66) | 161 (144) | 321 |
| mtp | 4 x 13096-17210 | 3.39 s (5.70) | 80 (47) | 148 |
| mtp | 1 x 26256 | 2.15 s | 263 | |

The `mtp` rows with four streams were measured before `gdn-replay-conv-window`: they are speeds (the fix does
not change the work of a step), and their answers were not checked.
On the 3090 with this page's defaults (2026-12-08): `MODE=mtp` with `MML=32768 SEQS=4 KVM=1600000000` answers a
26k-token prompt after 5.0 s at 259-262 tok/s, takes four 13k-token prompts at once, and `overlap_check.py 6000 2
2` flags none of 4 answers. `MODE=dflash` with `MML=32768 KVM=1500000000` (holds 105k tokens): 4.8 s, then
247-251 tok/s at 2.36 tokens per step and 9.4-9.6 ms a step (2026-12-09, with `dflash2-draft-fast`; the summary
is another text than the day before, when it ran at 191-193 tok/s with 1.79 tokens per step, and at 179-181 before
`gdn-null-state-scatter`, when the drafts past the drafter's window were rejected), two 13k-token prompts at once,
none of 4 flagged.

## Stack

1. vLLM nightly wheel `0.35.0rc1.dev241+g3a3294feb` (vLLM main `3a3294feb`, torch 2.14.0+cu130), transformers 5.25.1.
2. `base/pr71659-vllm.diff`: the `vllm/` part of vLLM PR #71659 (Qwen4 support), `git diff 3a3294feb..90d317c06`.
   It is vendored, so a force-push to the PR cannot change what this applies.
3. `patches/series`: this track's topics, in apply order. Each file starts with its provenance headers (`Kind:`,
   `What:`, `Upstream:`, `Cut-against:`, `Retires-when:`) like the main series.

`install.sh` creates a venv with (1) and runs `apply.sh`, which applies (2) and (3) with `--fuzz 0`, staged, like
`qwen3.8/patches/apply.sh`:

    VENV=/opt/venv-qwen4 bash qwen4/install.sh

The topics are commits (`[qwen4] <topic>`) on a vLLM checkout of `90d317c06`. Regenerate a file with
`bash qwen3.8/scripts/export-patch.sh <checkout> <commit> qwen4/patches/<topic>.patch`. The prose above the hunks is kept on
re-export and may be edited; the hunks may not.

| patch | what | knob (default) |
|---|---|---|
| wheel-no-enable-pdl | the wheel's compiled GDN MTP op predates the PR's `enable_pdl` argument | - |
| embed-quant-host | NVFP4 token embedding, optionally in pinned host memory | `HQ_EMBED_HOST` (0) |
| mtp-share-target-heads | MTP shares the target's embedding and LM head | - |
| w8a16-triton | Triton int8 weight-only GEMV/GEMM for the dense layers | `HQ_W8_TRITON` (1) |
| mtp-draft-vocab | vocab-pruned int8 MTP draft head (`data/mtp_vocab64k.pt`) | `HQ_MTP_VOCAB` (unset) |
| small-linear | one-launch split-K GEMV for small bf16 linears (router, ba, gates) | `HQ_SMALL_LINEAR` (1) |
| gemma-norms | one-kernel Gemma RMSNorm, copy-free gated GDN norm | `HQ_NORMS` (1) |
| hc-sm86 | fused hyper-connection down/up kernels, int8 HC weights | `HQ_HC_FUSED` (1), `HQ_HC_INT8` (0) |
| moe-align-small | one-CTA MoE align for <= 32 routed rows | `HQ_MOE_ALIGN` (1) |
| moe-fp4-decode | two-kernel NVFP4 MoE for one decode token on Marlin-packed experts | `HQ_MOE_FP4` (1), `HQ_MOE_FP4_MAXR` (8) |
| gdn-spec-replay | GDN spec decode with one state block plus a raw-input ring per request | `HQ_GDN_REPLAY` (0) |
| gdn-state-index-batch | one foreach copy for the GDN builders' state indices | `HQ_UBT_BATCH` (1) |
| kv-grouping | paired GDN KV groups, packed attention block size | `HQ_GDN_GROUP`, `HQ_ATTN_BLOCK` (off) |
| sampler-topk | chunked top-k/top-p sampler when every top_k <= 64 | `HQ_SAMPLER` (1) |
| lm-head-screen | 4-bit screen + exact rescore LM head when every request samples top_k <= 64 or greedily, <= 16 tokens | `HQ_LM_SCREEN` (0; serve.sh: 1) |
| lm-head-screen-tp | use the normal vocabulary gather for a sharded target LM head | automatic |
| phase-timing | per-phase step timing, CUDA-event timing (graph replay, or `HQ_PHASE_GPU_FNS`), KV-group log | `HQ_PHASE`, `HQ_PHASE_GPU`, `HQ_KV_GROUP_LOG` |
| prompt-logprobs-chunk | prompt-logprobs logits in chunks of N rows, not 1024 (0.5 GB at a 248k vocab) | `HQ_PROMPT_LOGPROBS_CHUNK` (1024; serve.sh: 128) |
| hq-compile-hash | the `HQ_*` knobs join the torch.compile cache key | - |
| w4-gdn | int4 GPTQ GDN in/out projections on Marlin W4A16; Hessian collector for the calibration | `HQ_W4`, `HQ_W4_SIDECAR` (serve.sh: on if `$MODEL/w4_gptq.safetensors` exists), `HQ_HCOLLECT`, `HQ_HCOLLECT_RE` (the layers it collects, a regex on the layer name: `linear_attn`) |
| w4-calibration-tp | start collecting at the first corpus prefill, freeze before saving and verify each TP rank. Gather row-parallel inputs and slice full GPTQ weights at load | existing W4 knobs |
| hc-large-m | HC down/up launch configs above 64 tokens (the down took 70-105 us per call at M = 65..128, now 21) | - |
| gdn-state-int8 | int8 GDN recurrent state with per-(row, 64) fp32 scales: half the per-sequence cache and state traffic | `HQ_GDN_STATE_INT8` (0; serve.sh conc: 1) |
| mtp-draft-screen | the pruned draft head's argmax through the LM-head screen (4-bit bound + exact int8 rescore of the survivors) | `HQ_MTP_SCREEN` (1) |
| qsa-prepare-sm86 | vLLM's one-launch QSA prepare (norms, RoPE, compression, cache write) on sm_86, with a software e4m3 encode | `HQ_QSA_FUSED_PREPARE` (1) |
| hc-mid-m | pipelined HC down (last-CTA reduce) and up kernels for 17-128 tokens: ~10 us less per HC site at 96 | `HQ_HC_MID` (1) |
| gemm-mid-m | per-shape int8 GEMM and skinny-linear (router, ba, gate) configs for 17-160 rows, in-kernel split-K reduce; replaces cuBLAS for the skinny ones. The int8 GEMM's split-K and table are now `w8-splitk-order`'s | `HQ_W8_MID` (1), `HQ_SMALL_LINEAR_MID` (1) |
| sampler-raw | the fast top-k sampler reads the raw bf16 logits and applies the temperature to the selected top-k only (no fp32 copy, no temperature pass); exact | `HQ_SAMPLER_RAW` (1) |
| screen-launch | LM-screen launch configs re-swept L2-cold: one-token screen 302 vs 381 us (248k head), 86 vs 100 us (64k draft head); 3-row screen 355 vs 428 us | none |
| gdn-state-int8-prefill | fix: with the int8 GDN state on cards where vLLM picks FlashInfer's GDN prefill (SM90, SM10x, SM12x), `auto` now resolves to the Triton prefill; the FlashInfer prefill read the int8 state as bf16, so a prompt's second and later prefill chunks started from garbage (RTX 5090: NLL 3.20 at two chunks, 1.85 with Triton). An explicit `flashinfer` dequantizes first; that path is not measured on hardware | `--additional-config '{"gdn_prefill_backend": ...}'` |
| kv-alloc-fastpath | the scheduler's `allocate_slots` returns at once for a running request whose step fits the blocks it holds. It walked all 18 KV groups three times per request and step to learn that: `Scheduler.schedule` 9.3 -> 0.8 ms per step at 96 streams, and the step time no longer follows the host's slow phases | `HQ_KV_ALLOC_FAST` (1; `check` also runs the stock path and asserts both agree) |
| w8-splitk-order | fix: int8 GEMM split-K without atomics above 16 rows: fp32 partials, then a second kernel adds them in split order. The atomics added them in arrival order, which now and then flipped one bf16 rounding on the narrow weights (shared-expert gate_up, QSA o_proj) at 17-64 rows and made greedy decoding differ from run to run. The 17-256 row configs are re-swept with the card at its power cap: at 96 rows the calls are 9-17% faster (the expert down projection unchanged) | `HQ_W8_MID` (1) |
| moe-align-order | fix for stock vLLM: MoE token sort with a fixed row order above 32 routed rows. vLLM's counting sort leaves each expert's rows in the order its CUDA blocks win an atomic (above 256 routed rows, 33 tokens at top-8: a different order on every call), and Marlin's MoE result follows that order in its last bits. Same layout, two launches: 3.9-4.8 us against vLLM's 4.9-5.5 at 5-128 tokens, 0.1-0.4 us more at 192-256 | `HQ_MOE_ALIGN` (1; `small`: vLLM's sort above 32 routed rows; 0: vLLM's sort) |
| mamba-md-reuse | the 16 Mamba-type KV groups (15 GDN pairs, the PLE state) keep the attention metadata of the step before on a FULL-graph decode step with the same batch; their builders restaged the same state indices every step. 1.4 ms less engine-thread work per step (2.0 ms with MTP): at one stream the thread is busy for 3.5 ms of a 5.2 ms step, not 4.8. tok/s moves only when the host is the limit: with the engine pinned to one core next to two busy loops, one stream runs at 91-94 tok/s against 73 | `HQ_MD_REUSE` (1; `check` rebuilds and asserts the reused metadata is equal; 0) |
| moe-share | in a step with at least 17 requests a (token, expert) pair whose expert serves no other token of the batch moves to an expert the batch already reads, if the router gives that expert at least 0.9x the pair's probability. 28-30 of the 64-104 experts a layer reads at 24-96 streams serve one pair, and each costs a full 1.5 MB read: 12% fewer expert weights per layer, 1.6-4.0% more tok/s at 20-96 streams, NLL unchanged on 343k tokens in every kind of text. A request that runs alone or with up to 15 others is routed bit for bit as before | `HQ_MOE_SHARE` (0; serve.sh: `17:0.9`), `HQ_MOE_SHARE_STATS` |
| gdn-replay-conv-window | fix for gdn-spec-replay: in a step that also carries a prefill, and in every step in eager mode, the conv state of a speculative row stored two of the three tokens of its window, so after a step that accepted both drafts the next token read a stale conv input. In `MODE=mtp` the answer of a request that decoded while another request's prompt was being read began with the right words and turned into confident nonsense. Requests one at a time, `MODE=conc` and `K=1` were not affected | - |
| qsa-topk-order | fix for stock vLLM: the sparse attention's block selection repeats. Above 2,048 tokens of context the indexer keeps 512 key blocks through vLLM's compiled `persistent_topk`, which is exact but hands out its output slots through an atomic: a row's blocks came out in another order on every call, and another set where scores tie at the 512th place. The rows that select are written again in block order, ties to the lowest blocks (a program per row in a prefill, per row and 1024 blocks in a decode step). Prompts of 2.1k to 26k tokens repeat to the last digit in both modes; nothing changes below the budget | `HQ_QSA_TOPK_ORDER` (1) |
| moe-managed | the routed experts' weights (16.9 GiB of 20.2) in CUDA managed memory, read-mostly: the host keeps a copy, the card holds what fits, and an expert that is read while it is not on the card is paged in. The KV cache can then be larger than what the weights leave free: 500k tokens of context (first token after 246 s, 57-75 tok/s) and the model's 1M (824-827 s, 27-35 tok/s) on a 24 GB card, where ordinary memory ends at 320k. Same tensors and bytes, so the output is bit-identical. See [Long contexts](#long-contexts) | `HQ_MOE_MANAGED` (0) |
| gdn-null-state-scatter | Backport of the GDN prefill state-write mask from vLLM #63139. Padded rows leave the shared null block intact during CUDA graph capture. With a BF16 GDN state and DFlash2, repeated exclamation marks could otherwise appear after the prompt crosses the drafting window. | - |
| dflash2-drafter | a DFlash drafter on Qwen4: the model hands out the five hidden states the drafter reads (the one-stream attention input of layers 20, 24, 28, 32 and 36, which each layer computes anyway), and `dflash` joins the drafter methods Qwen4 accepts. vLLM's DFlash2 speculator, its candidate selector and its sliding-window cache are used as they are | `MODE=dflash` |
| spec-adapt-k | the number of tokens a step drafts follows how the request's own drafts fared. Per request and draft position it keeps a running estimate of how often that draft is accepted, and drafts the count with the most expected tokens per unit of step time; after three steps that kept every draft it looks one draft further, then two. A request's state starts the same every time, so greedy answers repeat to the last bit as with a fixed count. Every count of the range gets its CUDA graphs: the verify step of 1 + k rows and the MTP head's k passes. It is refused at boot next to `num_speculative_tokens_per_batch_size` and with data parallelism. On the 3090 in `MODE=mtp`: HumanEval problems at 589 tok/s against 386 with two drafts in every step, prose at 230-231 against 233 | `HQ_SPEC_ADAPT` (0; `serve.sh`: `ADAPT`, 0.15 in `MODE=mtp`, 0.065 in `MODE=dflash`) |
| gdn-replay-prefix-cache | fix for gdn-spec-replay: prefix caching in `MODE=mtp` and `MODE=dflash`. The prefix cache's block migration assumed one state block per draft token and did not carry the replay ring, so a migrated request's answer came back corrupted (3 of 12 and 1 of 12 answers flagged in two PR #499 reports). A migration now copies the page with its rings and keeps `num_accepted`, and the Mamba groups cache only prompt blocks when a drafter is active. With `--enable-prefix-caching`: `overlap_check.py` 0 of 12, 0 of 24 and 0 of 16 flagged with cache hits, a 41k-token prompt answers after 0.05 s instead of 5.5 s | none |
| dflash2-draft-fast | the two parts of a DFlash2 draft that only move bytes. The drafter's 16 candidates per draft position come from the LM head's screen (`lm-head-screen`: each row's exact top-k) instead of seven rows through the whole int8 head and a top-k over 7 x 248k logits, and its 20 projections (0.47 GB in bf16) are rounded to int8 when it is loaded, one scale per output row and 128 inputs, and run through `hq_w8a16`. No kernel of the target changes, and the target verifies every draft as before. On the 3090 in `MODE=dflash`, against both off: HumanEval problems at 692 tok/s against 659 and GSM8K at 544 against 525, with the same tokens per step (6.77, and 5.08 against 5.10) and scores (153 and 152 of 164, 196 of 200 in both); 200 prompts of prose, code and Danish (`bench/al3.py`) at 218 tok/s against 210 with 2.10 against 2.11 tokens per step; a step with seven drafts takes 10.0 ms instead of 10.5, and the drafter 0.2 GB less of the card. With both off the answers are those of before to the last bit | `HQ_DFLASH_SCREEN` (1), `HQ_DFLASH_W8` (0; `serve.sh`: 1 in `MODE=dflash`) |
| hisparse-sm86 | PR #512: vLLM's HiSparse tier (the attention K/V of a context in pinned host memory, `HiSparseConnector`) on a 24 GB SM86 card. The KV planner keeps HiSparse's own groups where `kv-grouping` would pair the GDN layers, the gather of the rows that are on the card runs in slices of 16,384 rows, and the prefill staging reuses one buffer that grows in steps of 128 MiB: a 1M-token prompt no longer runs out of memory | `HOST_KV` of `serve.sh` (0) |
| hisparse-prefill-rows | with the tier, a prefill chunk stages the rows its queries selected, not every page of the request: about 300,000 rows a call past 500k tokens of context instead of all of them, the same answer to the last bit, and a 1M-token prompt read in 295 s instead of 348 | `HQ_STAGE_SELECTED` (1), `HQ_HOST_KV_STATS` (0) |

For W4 calibration, use a fresh eager server, a fresh output directory and one calibration client.
The client arms collection after startup. Each rank checks the corpus token count for each registered layer
and writes an acknowledgment before the collector publishes its completion marker. Restart the calibration
server with a new directory after an interrupted run. With TP2, the GDN output projection uses the full
input Gram matrix, including cross-rank products. A supplied TP sidecar must cover every selected
projection and pass the weight agreement check on each rank.

The kernels were tuned on SM86, and most gate on it (`get_device_capability() == (8, 6)`), so other GPUs keep
vLLM's paths. The exception is `moe-fp4-decode` (`HQ_MOE_FP4`): it checks dtype, layout and row count, not the
GPU, and also runs on SM89 (RTX 4090: QA 65/65 with it on). `HQ_MOE_FP4=0` turns it off. The knobs
are read through `os.environ`, not registered in `envs.py`; hq-compile-hash adds every `HQ_*` variable to the
torch.compile cache key, so changing one recompiles instead of loading a graph traced under another setting.

## Checkpoint

[syvai/Qwen4-35B-A3B-HyperQwen](https://huggingface.co/syvai/Qwen4-35B-A3B-HyperQwen) is what the quick start downloads:
the `-v2m` conversion below of the NVFP4 release at revision `b5e5f103`, with the int4 sidecar of this section in
it. It serves all three modes. Only `MODE=mtp` reads the MTP layer, and every other tensor has the bytes it has in `-v2`: on the 3090, `MODE=conc` and `MODE=dflash` answer from it with the tokens and logprobs they give from `-v2` (`repeat_check.py` with `COMPARE=`), with the same KV cache and at the same speed (96 streams 2838 tok/s against 2844 in the same session).

The rest of this section is how to make it yourself, which takes 110 GB of disk on the way: 44 GB for the
download, 21 GB for each of the two converted checkpoints and 20 GB for the n-gram table they share. The commands
make both conversions, as we did. `-v2m` alone serves every mode; `-v2` is the same without the MTP layer, 0.5 GB
smaller, and serves `conc` and `dflash`.

From [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) (NVFP4 routed experts, bf16
everything else, about 40 GB with the 19 GB PLE n-gram table), on the CPU, a few minutes per checkpoint:

    python qwen4/scripts/convert_q4.py SRC /models/q4-sm86-v2  --mtp drop  --lm-head int8 --embed nvfp4 --dense int8
    python qwen4/scripts/convert_q4.py SRC /models/q4-sm86-v2m --mtp quant --lm-head int8 --embed nvfp4 --dense int8

Dense linears and the LM head become int8 weight-only (ModelOpt `INT8_PB_WO`, group 128), the embedding NVFP4, and
the routed experts stay NVFP4. `-v2m` keeps the MTP layer, quantized the same way. The PLE n-gram table is written
once to `_shared/` next to the outputs and hard-linked into each. NVFP4 for the dense layers was rejected
(NLL 2.10 to 2.39), and so was int4 (1.67 to 1.94-2.03 on prose).

**Convert `-v2m` again if it was made before 2026-12-08** (the `--mtp quant` line; `-v2` has no MTP layer and
stays). The converter gave the gate half and the up half of each MTP expert its own NVFP4 `scale_2`. vLLM fuses
the two halves into one tensor and keeps one `scale_2`, gate's, so the up half of every MTP expert was read at
0.36 to 3.06 times its scale, and the server logged `w1_weight_scale_2 must match w3_weight_scale_2` at boot. The
halves now share one scale, from their common maximum. Only the drafts were affected, since the target verifies
every token, and they were hardly worse for it: on two RTX A4000, medians of six measurements, prose / math / code
decoded at 177 / 248 / 247 tok/s before and 177 / 248 / 252 after, 254 of the 256 pairs had two scales before and
none after, and the warning was gone (PR #499; the 3090 Ti report found it).

**MTP weights of 2026-12-07.** Qwen replaced the MTP layer's weights on 2026-12-07, and the NVFP4 release follows
from revision `b5e5f103`: shards `model-00010-of-00011.safetensors` and `model-00011-of-00011.safetensors`
changed, and in them only `mtp.*` tensors. A `-v2m` checkpoint converted from an earlier download works, with the
old head. With two drafts in every step the new weights decode math at 332 tok/s against 305-306, code at 344-346
against 323-324 and the essay of [Single stream by workload](#single-stream-by-workload) at 302 against 270 (same
session, same target weights), and their later drafts hold up, which is what lets a step draft up to eight. To
update, download the release again (`hf download` fetches the two shards) and rerun the `--mtp quant` line; `-v2`
has no MTP layer and stays as it is.

**The drafter of `MODE=dflash`** is [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
(Apache-2.0, 0.8 GB in bf16), served as downloaded: five layers that read five of the target's hidden states and
its last 2,048 tokens, and write eight positions at once.

The GDN in/out projections then go to int4 at load time (w4-gdn), from a GPTQ sidecar made once per checkpoint:

    HQ_HCOLLECT=/tmp/hess KVM=1000000000 MODE=conc MODEL=/models/q4-sm86-v2 bash qwen4/serve.sh --enforce-eager &
    python qwen4/scripts/w4_calibrate.py /tmp/hess CORPUS_DIR       # **/*.txt, see below
    python qwen4/scripts/gptq_w4.py /tmp/hess SRC /models/q4-sm86-v2/w4_gptq.safetensors
    ln /models/q4-sm86-v2/w4_gptq.safetensors /models/q4-sm86-v2m/   # same layer names in the MTP checkpoint

Start each calibration with a fresh collector and output directory. The client tokenizes each nonempty UTF-8
file, packs the corpus into prefills that fit the server, and reports the number of corpus tokens submitted.
The separate 64-token request that triggers the write is excluded from that count. To calibrate again when a
sidecar is already in the checkpoint directory, add `HQ_W4=` to the server's environment: the collector hooks the
int8 projections, and with the sidecar found they would already be int4.

Our corpus is 182 text files, 311,366 tokens, of the same mix as the eval set but different texts: chunks of 14
Project Gutenberg books, random Wikipedia articles in eight languages, Python sources and Markdown docs. The mix
is not critical: a sidecar calibrated on agentic and Italian text measured no better than a generic one on a
3090 Ti (PR #499). The sidecar behind the numbers on this page is the one in the published checkpoint. The two
text sets are not published, so the NLL numbers reproduce in kind, not to the digit: compare variants on your own
files, with the same `WIN`.

The sidecar is 1 GB (int8 holding -7..7, plus scales). GPTQ uses act-order and static per-32 scales chosen by an
MSE-optimal clip, from the bf16 weights; it cuts the activation-weighted output error of round-to-nearest 2-4x on
in_proj and 4-10x on out_proj, whose inputs have strong outlier channels.

## Serving

    MODE=conc MODEL=<checkpoint> bash qwen4/serve.sh     # throughput: 96 short requests at a time, KV 2.6 GB
    MODE=mtp  MODEL=<checkpoint> bash qwen4/serve.sh     # single stream: MTP head, 1 to 8 drafts a step
    MODE=dflash MODEL=<checkpoint> DRAFT=<Qwen4-35B-A3B-Dflash2> bash qwen4/serve.sh   # single stream: DFlash2, 1 to 7

`<checkpoint>` is the published directory or a `-v2m` conversion; a `-v2` conversion serves `conc` and `dflash`.

What the recipe sets, and why:

- conc: `HQ_GDN_STATE_INT8=1`. A sequence's 30 GDN states are 31 MB in bf16, most of its cache, and decode reads
  and writes all of them every token. int8 with a scale per 64 values halves both; quality is unchanged on the mixed
  set even with every token stepped through the decode kernel. MTP mode keeps bf16 (speculative decoding).
- `VLLM_KV_CACHE_LAYOUT=BLHNC HQ_GDN_GROUP=2`, and `HQ_ATTN_BLOCK=112` with the int8 state (192 with bf16). Default
  grouping padded every attention, indexer and PLE group to an 11 MB block per request: 27 sequences fit instead of
  64. All groups share one page size, so the attention block is sized to the GDN pair's page: with the int8 state
  and 192-token blocks the GDN pages were padded back to the bf16 size, and 2.4 GB still held only ~60 sequences.
  With the replay ring the pair's page is 2,195,456 bytes and 116,736 more per draft token, so in `MODE=mtp` and
  `MODE=dflash` `serve.sh` takes the block from `K`: the most tokens that fit in that page at 544 bytes per token
  and attention layer, in steps of 16 (192 tokens at K=2, 256 at K=8 in `MODE=mtp`, 272 at K=7 in `MODE=dflash`).
  At K=8 with 192-token blocks a quarter of every attention page was padding: the default cache of `MODE=mtp` held
  23,420 tokens and holds 27,679 with 256-token blocks (`MODE=dflash`: 15,326 and 19,005). The answers are the
  same to the last bit with either block size (`repeat_check.py` with `COMPARE=`).
- `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64`. The QSA indexer's 512 MB prefill workspace is not profiled and OOMs next
  to a full KV cache.
- `HQ_HC_INT8=1 HQ_EMBED_HOST=1`. int8 HC weights, and the NVFP4 embedding in pinned host memory.
- `HQ_LM_SCREEN=1`. Vocabulary-sharded target heads use the normal tensor-parallel logits processor.
  An unsharded head reads a 4-bit plane of itself first and rescores only the rows that can reach
  the top K, so sampling is unchanged. It is a 0.5 GB copy of the head and cuts the sampling step on the GPU from
  0.67 to 0.43 ms at one token and 0.71 to 0.52 ms at MTP verify. It needs top_k <= 64 (the checkpoint's default
  is 20) or greedy decoding, and no logprobs, penalties or grammar; other requests get the full head.
- `HQ_PROMPT_LOGPROBS_CHUNK=128`. Prompt logprobs computed 1024 rows of logits at once, 0.5 GB; next to the
  screen that OOMed at 2.2 GB of KV cache and killed the engine.
- `HQ_W4='linear_attn\.(in_proj|out_proj)'` with `HQ_W4_SIDECAR`, when the sidecar exists. 0.5 ms off the
  single-token step, and 0.6 GB that goes to the KV cache.
- `TOOLS=1`. Tool calling: `--enable-auto-tool-choice --tool-call-parser qwen4` (`TOOL_PARSER` overrides, `TOOLS=0`
  turns it off). Requests without tools are not affected.
- `HOST_KV=<GiB>` (off). The attention K/V of a context in that much pinned host memory, for contexts past the
  320k tokens that fit on the card: `VLLM_KV_CACHE_LAYOUT=BLNHC`, vLLM's `HiSparseConnector`, 4096-token prefill
  chunks, one request at a time with graphs for batches of up to 256 tokens, and in `MODE=mtp` up to 3 drafts
  without the replay ring ([Long contexts](#long-contexts)).
- `MOE_BACKEND=marlin`. `--moe-backend marlin` is what `auto` resolves to on SM86 and SM89 and what every number
  here was measured on. On SM120 `auto` picks FlashInfer's CUTLASS MoE and starts a JIT build of about 100 files
  on the first boot (RTX 5090 report).
- `WARMUP=1`. The kernels outside the CUDA graphs compile on first use. `scripts/warmup.py` waits for `/health` in
  the background and sends a few short requests: one sampled, one greedy, one prompt longer than a prefill chunk,
  then bursts at 2, 4, 16, 32, 64 and `SEQS` streams. With an empty Triton cache (a first boot) the first sampled
  request waited 18 s, the first greedy one 3.4 s, the first at 2 streams 9 s and the first at 16 streams 2.6 s;
  after the warm-up none of them waits (first token in 80 ms at one stream, also for a tool call, top_k 50 and
  full-vocabulary sampling). On later boots the kernels load from the cache and the warm-up takes 6 s.
  Timed on the 3090 with empty FlashInfer and Triton caches: `MODE=conc` 428 s to `/health` and 34 s of warm-up,
  `MODE=mtp` 453 s and 23 s; the second boots 133 s and 5 s, 141 s and 1 s.
  Requests that arrive meanwhile are served, only slower. `WARMUP=0` skips it; it is skipped with `HQ_HCOLLECT`.
- conc: `--max-num-seqs 96 --kv-cache-memory 2600000000` with the int8 state and int4 GDN projections (2,133
  pages: [Streams and context](#streams-and-context)), 80 and 2.0 GB with the int8 state alone. 128 sequences do not fit (graph capture OOMs at 2.8 GB of KV).
  With the bf16 state: 64 and 2.8 GB with int4 projections (93k tokens), else 2.2 GB (73k); there 72 streams
  preempt even at 2.9 GB, and without int4 2.4 GB does not start and 1.9 GB preempts at 48 streams (1600 tok/s).
- Throughput by streams, int8 state, on the full series: 16 1292-1308, 20 1409-1430, 24 1622-1629, 32 1911-1914,
  48 2306-2315, 64 2654-2655, 96 2811-2831 tok/s. Before moe-share: 24 1550-1575, 48 2230-2250, 64 2560-2580, 80 2550,
  96 2710-2770. 48 was 2145 before kv-alloc-fastpath and the hot-swept int8 table, 96 was 2506-2600 before
  hc-mid-m, gemm-mid-m and sampler-raw. Before hc-large-m it stopped at ~2270 from 64 streams up: the HC down
  projection took 8 ms of a 38 ms step at 80 sequences.
- MTP and DFlash: the number of drafts of a step follows the request (`spec-adapt-k`). `K` is the most a step
  drafts (8 in `MODE=mtp`, 7 in `MODE=dflash`) and `ADAPT` what one more draft token costs relative to a step
  without drafts (0.15 and 0.065, from the step times above). A request starts at five drafts in `MODE=mtp` and
  seven in `MODE=dflash`, and is at its text's count within a few steps. `ADAPT=0` drafts `K` tokens in every
  step, and `K` is then 2 in `MODE=mtp`. No single count suits every text. With the MTP head, greedy, prose /
  math / code: K=2 231-233 / 332 / 344-346 tok/s, K=3 221-223 / 371-372 / 387-389, K=4 198-199 / 395-399 /
  407-411, K=5 203-204 / 396-398 / 399-400, K=6 181-182 / 393-394 / 391-393; by acceptance 230-231 /
  400 / 408.
  The graphs of the eight counts take 10 s and 0.61 GiB at boot (one count: 6 s and 0.46 GiB).
  With the MTP weights of before 2026-12-07 a third draft did not pay (2026-12-06, alternating boots: K=2 prose
  208-225 / math 293-306 / code 317-320, K=3 209-210 / 291-305 / 307-318).
- DFlash: `MODE=dflash` serves the same checkpoint (its MTP layer, if it has one, is not used) with the bf16 GDN state,
  `HQ_GDN_REPLAY=1` and the drafter named by `DRAFT`. The drafter runs on vLLM's FLASH_ATTN backend with a bf16
  cache of its own, which the speculative config has to say (`attention_backend`, `kv_cache_dtype`): the target's
  cache is fp8 on the sparse-attention backend.
  The drafter's projections are int8 (`HQ_DFLASH_W8=1`, which `serve.sh` sets; `HQ_DFLASH_W8=0` keeps them bf16) and
  its candidates come from the LM head's screen (`HQ_DFLASH_SCREEN=0` takes them from the whole head):
  `dflash2-draft-fast`, about 4% more tokens per second with the same drafts kept.
  The drafter's window of 2,048 tokens sits in the same KV cache: the default 700 MB hold 19,005 tokens of context
  (27,679 in `MODE=mtp`).
  vLLM's adaptive verification (`enable_adaptive_verification`), which would verify fewer rows where the drafter
  is unsure, is refused at boot: the PLE short-conv backend cannot trim a step's rows on the device.
- MTP: `HQ_GDN_REPLAY=1` makes drafts affordable. `HQ_MTP_VOCAB` cuts the draft head from 0.59 ms to a fraction of
  that. Graph capture sizes up to 256 keep short prefills in graphs, which takes TTFT from ~185 ms to ~80 ms.
- `--no-enable-prefix-caching` by default in all modes. The int8 GDN state (`MODE=conc`) keeps a request's state in a
  form the prefix cache's block migration does not carry and refuses `--enable-prefix-caching` at boot. In
  `MODE=mtp` append `--enable-prefix-caching` to reuse a repeated prompt prefix (`gdn-replay-prefix-cache`): a cached
  41k-token prefix answers after 0.05 s instead of 5.5 s. Only prompt blocks are cached, so a follow-up turn reuses
  the earlier prompt, not the earlier answer, and the extra state blocks per request cost about 10% of the KV cache
  (112,646 instead of 125,850 tokens at `SEQS=8 KVM=1700000000 K=2 ADAPT=0`). `repeat_check.py` then sees the first run of a
  prompt longer than one GDN block (192 tokens at K=2, 256 at K=8) differ in its logprobs from the cached runs (the text does not).
  On the 3090 at the launcher's 1 to 8 drafts (`MML=32768 SEQS=4 KVM=1700000000`) the cost is 18% (100,525 instead
  of 122,710 tokens), a 26k-token prompt answers after 0.12-0.13 s cached and 5.0-5.9 s cold, and
  `overlap_check.py` flags none of 26 answers while 142k of 202k prompt tokens come from the cache. A long
  prompt's cached answer can be worded differently from its cold one, which is the answer of a boot without the
  flag: the 26k-token prompt returns its three planted codes either way, as a numbered list when cached.
  `MODE=dflash` takes the flag too (`MML=16384 KVM=1200000000`: QA 65/65, none of 10 answers flagged, a 12k-token
  prompt after 0.27 s instead of 3.2 s, and on a cached prompt past its window the drafter has 0.40-0.49 of its
  drafts kept). With Docker the flag follows `serve`, or goes in `SERVE_ARGS` with compose.

### On other cards and shared cards

From the PR #499 field reports:

- If other processes hold memory on the card, vLLM's startup check can fail at the default
  `--gpu-memory-utilization` (an RTX 5090 with 1.9 GB in use: 28.84 of the required 28.85 GiB free). Pass a lower
  value; with `--kv-cache-memory` set it only matters for that check.
- At 96 streams about 470 MiB of a 24 GB card stay free. A desktop session or a second process on the card needs a
  lower `SEQS` and `KVM`.
- The first boot builds FlashInfer's sampling module (about 60 s, 3.2 GB of host memory at peak). In a container
  capped at 36 GB a first boot died there once without a traceback; with the module built and a 42 GB cap it was
  clean (RTX 4090 report).
- FlashInfer compiles that module with the `nvcc` of `CUDA_HOME` or `CUDA_PATH`, else the first one on `PATH`, and
  passes `--compress-mode=size`. An `nvcc` that predates the option (Ubuntu's `nvidia-cuda-toolkit`, CUDA 12.4, in
  the WSL2 report; 12.8 has it) stops the first boot with `nvcc fatal : Unknown option '--compress-mode=size'`.
  When neither variable is set and the `nvcc` on `PATH` lacks the option, `serve.sh` compiles with the CUDA 13
  `nvcc` the torch wheel ships (`site-packages/nvidia/cu13`); the system toolkit still supplies `libcudart` for the
  link. The wheel's directory is not a whole toolkit: pointing `CUDA_HOME` at it on a machine without one fails at
  the link (`cannot find -lcudart`). After a failed build, remove `~/.cache/flashinfer/*/*/cached_ops/sampling`.
- A container image needs the CUDA 13 `libcurand-dev` beside `nvcc` and `cudart-dev`. Without it the first boot
  stops in the same build with `sampling.cuh:21:10: fatal error: curand.h: No such file or directory`: the torch
  wheel's `nvidia/cu13` has neither that header nor `libcudart` for the link. The Docker Desktop report built on
  `nvidia/cuda:13.0.3-base-ubuntu24.04` with `cuda-nvcc-13-0 cuda-cudart-dev-13-0 libcurand-dev-13-0
  build-essential patch`, ran `qwen4/install.sh` at build time and kept `HOME` on a volume for the compiled kernels.
  `qwen4/Dockerfile` is that recipe.
- WSL2: loading the checkpoint from a Windows drive (`/mnt/<drive>`) fills the WSL page cache and starved a 32 GB
  host; `autoMemoryReclaim=dropCache` in `.wslconfig` helped (same report).
- SM90, SM10x and SM12x: with the int8 GDN state the GDN prefill runs on the Triton kernel, not FlashInfer's
  (gdn-state-int8-prefill). `HQ_GDN_STATE_INT8=0` gives FlashInfer's prefill back, at the bf16 state's capacity.

## Benchmarks

`bench/`, against a running server on port 8000:

- `bench_q4.py --n 1 --out 1024`: single-stream steady decode tok/s (T=0.7 unless `TEMP=0`).
- `sustain2.py 48 75`: closed-loop concurrency, 48 streams, 75 s; also prints the TTFT median and p90. All streams
  ask for 512 tokens, so they finish and re-arrive together; `SPREAD=1` draws each length from 256-768.
- `ctx_bench.py 32 2750 DIR...`: the same loop with prompts of a given length, here 32 streams with 2,750 tokens
  cut from the text files under `DIR`, and answers of 256 to 768 tokens: output and prompt tok/s, requests a
  minute, the time to the first token, the fullest the KV cache was and the server's preemptions.
- `al_eval.py 0`: tokens per verify step and tok/s per category (prose, math, code), from `/metrics`, for either
  drafter.
- `al3.py`: tokens per verify step over 200 greedy prompts (120 of English prose, 40 of code in eight languages,
  40 of Danish prose; 60k tokens, about five minutes), with the standard error over prompts. `al_eval.py`'s eight
  prompts move by several percent when a step's last bits change; this sample tells two drafter settings apart
  to about 1%.
- `board.py [think]`: one request at a time on four prompts (an essay, quicksort, JSON records, a small edit),
  greedy, 256 tokens: tokens per step and drafts per step, decode tok/s, ms per step, first token.
  `suites.py humaneval FILE` and `suites.py gsm8k FILE`: HumanEval-164 and GSM8K-200 with their scores. HumanEval
  executes the model's answers, each in a Python process of its own in an empty temporary directory, for at most
  5 s (`HE_TIMEOUT`) and with a memory limit. That keeps an answer from disturbing the run, not from doing harm:
  run it where model-written code may run. `RESCORE=OUT.json` scores saved answers again without a server.
  Prompts and scoring are those of [qwen4_fast](https://github.com/chenwainuo/qwen4_fast) (Apache-2.0), so the
  numbers compare with its board.
  Both send a short canary request around every run. A canary whose first token takes more than `TTFT_OK` ms
  (110; about 75 on our box when it is healthy, `0` for no check) marks a slow phase of the host: `board.py`
  does not count that run, and `suites.py` repeats that chunk of problems, for at most `WAIT_S` s (600) of a run.
- `test_spec_adapt.py`: the draft-count rule of `spec-adapt-k` on the CPU, without a model: it follows a text's
  acceptance, a request's counts do not depend on what ran before it, and two requests of a step share a count.
- `test_dflash2_draft_fast.py`: `dflash2-draft-fast` on the card, without a server: the drafter's candidates from
  the LM head's screen are the head's top-k in the head's order, and a projection rounded to int8 answers within
  the rounding error of the bf16 one (0.7%).
- `req_tl.py`: per-request TTFT and decode timeline (streamed).
- `demo_capture.py` and `demo/`: the recordings and the renderer of the film at the top of the
  [main README](../README.md): one request per mode with every chunk's arrival, and a 96-stream run with every
  request's times ([how it is made](bench/demo/README.md)).
- `qa_eval.py`, `eval_nll.py`: the quality checks used for every variant (`SHOW=1` prints `qa_eval.py`'s misses,
  `CONC=24` asks 24 questions at a time). `eval_nll.py` scores each file in windows of the server's context
  (`WIN` overrides), so the default docs also score at `MODE=conc`'s 2048; compare runs at the same `WIN`.
- `overlap_check.py [PROMPT_TOKENS [STREAMS [RUNS [FILE...]]]]`: requests whose prompts overlap, which no test
  with one request at a time covers. Each request first runs alone, then all are sent together, and every
  answer is scored by the server with nothing else running (the NLL of its tokens after its prompt, as a mean
  and as the worst 16 consecutive tokens). An overlapping answer may differ from the alone answer, since
  batching changes the last bits, but it has to score like it. Exits 1 otherwise.
- `eval_nll_mix.py N FILE...`: the NLL with N texts in every step. On a server started with
  `--long-prefill-token-threshold 1` each of N windows advances one token per step, which is the batch a decode
  step of N streams has; `eval_nll.py` only ever puts rows of one text in a step. Each group of N starts behind
  a one-step request, because the scheduler lifts the cap for a request that is alone. `DUMP=file` writes the NLL
  of every window: a batch-dependent change is judged by the per-window differences of two runs over a thousand
  windows or more (see `moe-share` under Benchmarks), not by two means over a few hundred.
- `repeat_check.py`: greedy repeatability. Six prompts of 24 to 1229 tokens, and on a server with a context of 4096
  or more one of 2863 tokens (past the sparse attention's budget), each sent alone 12 times at temperature
  0 with top-5 logprobs and 12 times text-only; exit 1 if any run differs from the first, or if the text-only
  answer is not the one of the logprobs run. Where those two part at tokens that the full head scores within a
  bf16 step of each other (`TIE`, 0.13) it prints `TIE` and does not count it. `OTHER=3` puts an unrelated request
  before every third run. `SAVE=file` and `COMPARE=file` compare two boots: a host-side change (the scheduler
  shortcut, the metadata reuse) has to reproduce the saved run to the last digit, as long as both boots read the
  same Triton cache. Both limits are under "Greedy decoding repeats" below.
- `scripts/convert_q4.py` quantizes the NVFP4 embedding in row chunks (peak ~1 GB, byte-identical to one pass).

The vast.ai host has slow phases, where every engine CPU phase runs about 3x slower and single stream drops from
~200 to ~80 tok/s with no code change. It looks like host memory reclaim. Warm the server first (3 consecutive good
runs) and report best-of-N. Compare GPU changes by graph replay time, not tok/s: `HQ_PHASE=400 HQ_PHASE_GPU=1` logs
`HQGPU ... ms/replay`, which ignores the host.

At 96 streams the slow phases no longer set the number. Per step the engine's Python (update, schedule, the host
part of execute, the sampling launches) has to fit inside the 30.5 ms graph replay; `Scheduler.schedule` alone was
9.3 ms of it and 14-22 ms in a slow phase, which stretched the step to 40-69 ms. With `kv-alloc-fastpath` it is
0.8 ms (1.3-2.9 ms slow) and the step stays at 32-35 ms. Alternating boots in one session, 90 s runs that crossed
slow phases: 2706 and 2733 tok/s with the shortcut, 2533 and 2286 without; median TTFT 1.1 s against 1.2-2.0 s.
Single stream had no such slack: the engine thread was busy for 4.8 ms of a 5.2 ms step (MTP: 7.0 of 7.7).
`mamba-md-reuse` takes that to 3.5 ms (MTP: 4.8). While the host keeps up the GPU sets the step, so at full host
speed nothing moves: one stream 192-193 tok/s, 96 streams 2742-2750 against 2731-2742, MTP inside the boot-to-boot
spread. With a starved engine (the engine process pinned to one core next to two busy loops) one stream runs at
91-94 tok/s with the reuse and 73 without; 96 streams do not change (2496 against 2499-2515, the host work still
fits inside the GPU step), and MTP scatters too much to call (54-114 against 38-86 over six runs each).

Greedy decoding repeats: a request sent while nothing else runs returns the same tokens and the same logprobs
every time, in both modes (`repeat_check.py`: every check passes, also with other requests between the runs, and
with a context of 4096 or more also for a prompt past the sparse attention's 2,048-token budget; prompts of 2.1k,
13k and 26k tokens scored three times agree at every position).
Before `w8-splitk-order` and `moe-align-order` it did not. In 40 identical runs the first token's top-5 logprobs
took 20 to 40 distinct values, one `qa_eval.py` question was answered 350 in 34 runs and 310 in 6 (the 64/65 that
showed up now and then), and 200-token continuations differed in every run. Both causes were atomics that leave an
order to arrival time: this track's int8 split-K at 17-64 rows, and vLLM's own MoE token sort above 256 routed
rows (so the output also varied with every kernel of this track switched off). One changed rounding is enough,
because the router's top-8 and the sparse attention's key selection turn it into a different expert or key a few
layers later. Found by tracing per-module checksums of identical requests.

A third atomic only shows above 2,048 tokens of context, where the sparse attention keeps 512 of its key blocks.
vLLM's `persistent_topk` is exact, but it writes the blocks of a row in the order its threads arrive, and among
blocks that tie at the 512th score it takes the ones that arrive first (17 of 110k selecting rows in two prompts).
Identical requests then differed from position 2,049 on: a 13k-token prompt scored three times gave an NLL of
1.644, 1.650 and 1.645 with nearly every later position different, and greedy answers to it parted after 6 to 41
tokens, all of them answers the model scores alike. `repeat_check.py` had missed it, its prompts stopped at 1,229
tokens. `qsa-topk-order` writes the selection again in block order, ties to the lowest blocks: prompts of 2.1k to 26k
tokens then repeat to the last digit in both modes. It costs ten launches of 3-4 us in a decode step: at 26k tokens of
context 5.38 against 5.34 ms per step in `MODE=conc` (186 against 187 tok/s), nothing measurable in `MODE=mtp`
(7.66 against 7.65 ms per verify step) or in the time to the first token, and nothing below the budget.

What repeats is a request on one boot. Two things are outside that.

A boot from another Triton cache can differ in the last bits. An empty cache times FLA's autotuned GDN prefill kernels
again. `merge_16x16_to_64x64_inverse_kernel` takes 15 to 17 us with 2 warps and with 4, measured in steps of one, so
either can win (4 warps in five of six empty caches on this 3090), and its sums are added in another order under the
other count. Each count is as exact as the other (4e-8 to 8e-8 from the fp64 inverse) and repeats itself, but 10 to
100 of a million bf16 entries come out differently, by four steps at most. The router's top-8 turns that into other
logprobs (up to 2.8 nats on a low-ranked token) and, in one of `repeat_check.py`'s six prompts, another answer from
token 29 on. So `COMPARE=` against a run saved on another install tells nothing unless both boots took the same
choices: keep the cache (`~/.triton`, the `qwen4-cache` volume), or copy the saved boot's `*/*.autotune.json` files,
in their directories, into the empty cache before the first start. `repeat_check.py` says so when every run repeats
and only the saved run differs. Three more kernels had taken another configuration in that cache (the chunk state, the
KKT product, the cumulative sum): swapping each alone changed nothing.

A request with logprobs and the same request without can pick different tokens where the two best ones are tied
or one bf16 step apart. Logprobs take the full int8 head, which adds each group of 128 products in fp16; a
text-only greedy request takes the LM-head screen, whose rescore adds them in fp32. Of 4,000 next tokens after
pieces of this repository's docs, 11 differed: 6 where the full head scores the two tokens the same and 5 where
they are 0.125 apart, none further. Each of the two requests repeats itself.

Not covered: requests that run at the same time. The kernels pick their tiling by row count and the MoE places a
row by what else is in the batch, so a request's last bits depend on what it is batched with, and in a step with 17
or more requests `moe-share` lets the batch choose between a token's near-equal experts.

Kernel configs have to be timed with the card at its power cap, as it is in serving: replay the config's CUDA
graph for 0.35 s and time the last 0.2 s. A few milliseconds per config on a cold card rank them differently. Hot,
the wide int8 GEMMs want two pipeline stages and 128-wide tiles; with the three stages the cold sweep had picked,
the same calls are 14-20% slower at 96 rows. The HC tables for 17-128 rows, re-swept hot, are within 3% of their
best config at 96 rows. The skinny-linear and LM-screen tables were swept cold and have not been redone.

A hot sweep of one kernel alone is still not the serving step. At 96 streams the card sits at its power cap with
no idle time, so tok/s follows the energy of a step: moving fewer bytes or doing fewer flops pays, re-tiling the
same work mostly does not. The int8 GDN state kernel is the example: alone and hot, one warp per CTA beat four by
15% at 96 rows (150 against 176 us); inside the serving step the same call took 140 us against 135 us with the
old config, and four alternating boots showed no difference at 24, 48 or 96 streams. A config change is judged by
a profile of the loaded step (`HQ_PHASE_GPU`, or a torch profile of 96 streams) or by tok/s, not by the sweep.

`moe-share` is the one topic that changes what the model computes, and only for a request that shares its
steps with 16 or more others. At 24 / 48 / 96 streams a layer reads 64 / 84 / 104 of its 256 experts, and 28 to 30
of them at every batch size serve a single (token, expert) pair: a full 1.5 MB expert read for one row, in a
step that is bound by exactly that traffic. The router's softmax is flat around the top-8 cut (the 9th expert has
96% of the 8th's probability, the 12th 85%). So such a pair moves to an expert that the batch already reads and
the token does not use yet, if the router gives that expert at least 0.9x the pair's probability; the pair takes
the new expert's probability and the token's weights are renormalized. Of a token's one-token pairs, the largest
set of its least probable ones that can all move does. That moves 26 / 34 / 41% of the one-token pairs at 24 / 48 /
96 streams (0.30 / 0.21 / 0.13 pairs per token), and a layer reads 12% fewer experts at every batch size.

`HQ_MOE_SHARE` is a list of `requests:rho`: `17:0.9` (serve.sh) shares in steps with at least 17 requests,
`17:0.9,64:0.85` would use 0.85 from 64. The model runner writes the step's request count to the device before
every step and the two kernels read it there, so the size of the CUDA graph a batch is padded to does not
matter, and a prompt that prefills alone does not share within itself. A request that runs alone, or with up to
15 others, is routed bit for bit as without the patch: `repeat_check.py` on a sharing boot reproduces the tokens
and logprobs saved from an `HQ_MOE_SHARE=0` boot in both modes, and the one-document NLL is the same 1.5632.
`HQ_MOE_SHARE_STATS=400` prints the experts read and the pairs moved every 400 steps.

Alternating boots (17:0.9 / off / 17:0.9 / off), sustained closed-loop runs of 60 s with the host at full
speed, tok/s of each boot:

| streams | `HQ_MOE_SHARE=17:0.9` (serve.sh) | `HQ_MOE_SHARE=0` | |
|---|---|---|---|
| 96 | 2831, 2811 | 2740, 2759 | +2.6% |
| 64 | 2655, 2654 | 2564, 2567 | +3.5% |
| 48 | 2315, 2306 | 2241, 2241 | +3.1% |
| 32 | 1914, 1911 | 1884, 1880 | +1.6% |
| 24 | 1629, 1622 | 1570, 1556 | +4.0% |
| 20 (in the 24-row graph) | 1409, 1430 | 1382, 1392 | +2.3% |
| 16 (below the first entry) | 1292, 1296 | 1294, 1308 |  |
| 1 | 189.6-189.7 | 189.8-190.2 | |

At 16 streams the kernels are not launched and the difference is inside the spread of the boots (earlier
boots without sharing gave 1291-1308), as it is for a single stream. No traceback in any boot.

The quality check is the NLL with N unrelated texts in every step (`eval_nll_mix.py`): 1344 windows of 256
tokens, 343k tokens (661 windows of books, 240 of Python, 306 of technical docs, 137 of Wikipedia), N of them
advancing one token per step. The cells are the NLL with sharing minus the NLL without, prose first and all
texts in parentheses, from the per-window differences. The standard error is 0.0020-0.0025 for prose and
0.0010-0.0013 for all texts:

| rows in the step | 0.9 (serve.sh) | 0.85 |
|---|---|---|
| 20 | +0.0015 (-0.0008) | |
| 24 | +0.0005 (-0.0011) | |
| 32 | | +0.0028 (+0.0002) |
| 48 | -0.0000 (-0.0007) | |
| 64 | | +0.0056 (+0.0027) |
| 96 | -0.0008 (+0.0000) | |

At 0.9 no category at any batch size shows a cost (code, technical docs and Wikipedia: -0.0047 to +0.0017 per
cell). At 0.85 a layer reads 16-18% fewer experts and prose pays 0.003 to 0.006. A first rule matched a token's
r-th most probable one-token pair with its r-th candidate. It moved fewer pairs at the same factor (8 / 10 / 11%
of the experts at 0.9), and its table shows where the cost starts:

| rows in the step | 0.9 | 0.85 | 0.8 |
|---|---|---|---|
| 24 | +0.0000 (-0.0002) | +0.0056 (+0.0025) | +0.0142 (+0.0068) |
| 32 | -0.0020 (-0.0019) | -0.0012 (-0.0018) | +0.0074 (+0.0035) |
| 48 | +0.0007 (-0.0004) | +0.0011 (-0.0002) | +0.0066 (+0.0029) |
| 64 | | +0.0036 (+0.0017) | +0.0054 (+0.0026) |
| 80 | | | +0.0057 (+0.0027) |
| 96 | | | +0.0006 (+0.0007) |

Only prose shows a cost, and it grows with the pairs moved per token (0.51 / 0.34 / 0.20 at 24 / 48 / 96 rows at
0.8, against 0.22 / 0.18 / 0.12 at 0.9). A factor of 0.8 from 24 rows had passed a first check on the mixed eval
set, for two reasons that apply to any batch-dependent change:

- vLLM's scheduler does not apply `--long-prefill-token-threshold` to a request that is alone. Of N windows sent
  together, the first to arrive was scored in one step and the other N-1 advanced together, so every "N rows"
  result was measured at N-1. `eval_nll_mix.py` now starts each group behind a one-step request and counts the
  groups that did not run in step.
- A routing change moves the NLL of one 256-token window by 0.03 to 0.06 either way, with a mean near zero. The
  192 windows of the mixed eval set therefore have a standard error of 0.0025, too coarse for a cost of 0.003
  to 0.007. It takes a thousand windows and the per-window differences, by kind of text, to see it.

`qa_eval.py`, 65 questions, 20 runs with 65 at a time, 10 with 32 and 10 with 24, on one boot each: with `17:0.9`
5 / 2 / 0 runs score 64/65, with `HQ_MOE_SHARE=0` 3 / 2 / 0, every miss the same question (a trip of 350
minutes answered 310, the one that used to flip from run to run before `w8-splitk-order`). One question at a
time is 65/65 on both boots. So concurrency moves that question with or without sharing, and nothing else
moves.

## Tried and rejected

- Expert pruning to 208 or 224 of 256: arithmetic QA 65/65 fell to 37/65, even with diverse calibration.
- A DFlash2 drafter in place of the MTP head for everything: it is `MODE=dflash` now, and on prose it is the
  slower of the two ([Single stream by workload](#single-stream-by-workload)).
- The number of drafts from the drafter's confidence in the same step. A step's rows are fixed when it is
  scheduled, before its drafts exist, so the count can only follow the steps that came back; trimming after the
  draft needs the device to cut rows, which the PLE short-conv backend cannot.
  On the recorded acceptance a count that knew each step's outcome would give 20-25% more than the rule: that is
  what a trim on the device could reach.
- For the single-token MoE: Triton dedup and tl.dot variants, two CUDA rewrites (FMA, mma.sync), and L2 prefetch
  chaining were all slower than `moe-fp4-decode`. At M=3 (MTP verify), Marlin's expert dedup beats it.
- A one-launch hyper-connection kernel (combine, norm, down and up, with a grid-wide ticket): bit-exact but
  15.7 us against 14.3 us for the three kernels.
- int8-activation GEMMs (2% error), NVFP4 or int4 dense weights (see Checkpoint).
- Round-to-nearest int4 for the GDN projections (+0.010 in_proj, +0.017 out_proj NLL on the mixed set at group 32;
  out_proj +0.033 at group 128). int4 for the QSA attention and shared-expert projections: +0.016 and +0.020 even at
  group 32, for little time (they are small).
- Triton int4 kernels in place of Marlin: an FMA GEMV with the mantissa trick is 19.9 us for in_proj at one token
  (Marlin 22.5) but needs a second weight copy for more tokens, and the tensor-core versions lose to int8 at 2+ tokens.
- Serving the full LM head from the screen's nibble planes, to drop Marlin's copy (0.5 GB): 1.27 ms at 48 tokens
  against Marlin's 0.75 ms.
- Probabilistic MTP drafting (`draft_sample_method`): acceptance the same as greedy drafting at T=0.7. Again on
  2026-12-09 with the draft head's screen returning its best 2, 4, 8 or 20 tokens to sample from (T 0.7, top_p
  0.8, top_k 20, four seeds a prompt): prose 1.62-1.64 tokens per step against 1.66 with the head's best token,
  math 4.74 against 5.02, code 3.90 against 3.99. The target's nucleus is narrower than the draft's distribution.
- The DFlash2 drafter's candidates from the 64k rows of the MTP draft vocabulary instead of the whole head: 0.3 ms
  less per step, but the target keeps fewer drafts (HumanEval 6.59 tokens per step against 6.77, GSM8K 4.97
  against 5.08), so the rates are the same (691 against 694 and 554 against 549 tok/s, one session), and on text
  outside that vocabulary it loses (Chinese 1.44 tokens per step against 1.84, 180 tok/s against 211).
- One launch for HC down + up, with the up CTAs prefetching their weights and spinning on a ready counter:
  12.3 us per site against 11.9 for the two kernels.
- fp8 (e4m3) GDN state: Triton has no e4m3 conversion on SM86; int8 with per-64 scales is as good as bf16 anyway.
- int4 hyper-connection weights (group 32, round-to-nearest): +0.076 NLL on the mixed set for both projections,
  +0.05 for the up projection alone, +0.02 for the down alone, to save ~3 us of the ~13.6 us per HC site.
- Router GEMV and top-8 selection in one kernel: 0.9 us saved per layer at one token, slower at the 3 tokens of an
  MTP verify; not worth a second router path.
- A 32k-token draft vocabulary in place of 64k: within run-to-run noise on English prose, and the vocabulary was
  picked from English-heavy text, so acceptance on other languages would drop.
- A row-parallel HC down projection in place of the split-K one: slower at one token.
- Freeing the LM screen (0.5 GB) for more concurrency: 112 streams at 2.95 GB of KV give 2640-2660 tok/s, the same
  as 96 with the screen; 3.1 GB does not start. Throughput has flattened by 96 streams.
- Softmax top-k and the MoE align in one single-CTA kernel: 6.45 us against 5.05 for vLLM's top-k + the align.
- Combine + norm folded into the HC down kernel (the norm is a per-stream scale, applied at the split-K
  reduction): 10.75 us at best against 2.1 + 6.6 for the two kernels at one token.
- A Triton int4 GEMV next to Marlin for the GDN projections: 21.8 vs 23.3 us (in_proj) at one token, slower from
  two tokens, and it needs a second copy of the weights.
- An int8 tensor-core (IMMA) LM-head screen for large batches, from the 4-bit h-plane with int8 activations (per-128
  scales, the rounding error added to the 6-sigma bound): 1657 us at 96 rows against 1671 for Marlin's whole int8
  head, before compaction and rescoring; 887 vs ~1030 at 64. Not worth the top-k gate.
- Host-side trimming: MTP single stream is GPU-bound (an extra 0.5 ms of host work per step changes nothing, 1 ms
  costs 4%), and at 96 streams the host has several ms of slack per step. At 96 rows the MoE (w13 175 us, w2 99 us
  per layer) runs at the HBM floor of the experts it touches, `dec8` at the int8-state floor, and the LM head
  (int8 Marlin, 1.69 ms, outside the graph) at ~58 TFLOPS. The router and gate GEMVs that look slow in traces run
  on the shared-expert stream; alone they take 2.7-3.8 us, already faster than cuBLAS.
- A higher-precision MTP layer. The source keeps it in bf16; serving it so (+1.1 GB) or with int8 experts (+0.35 GB)
  gave prose AL 1.73-1.77 and code 2.50-2.57, against 1.68-1.75 and 2.41-2.52 for NVFP4 experts with int8 dense in
  the same sessions: within the run-to-run spread of `al_eval.py`. The int8 draft is also slower (no NVFP4 decode
  kernel), the bf16 one no faster.
- For the int8 split-K above 16 rows, the in-launch reduce by the last CTA of a tile (a semaphore counts the
  splits): repeatable like the two-launch version, but slower on a hot card at 48-64 rows (gate_up 12.0-12.6
  against 10.7-11.3 us, o_proj 32.6-33.8 against 27.7-29.2).
- Re-sweeping the int8 small-M GEMM table (`_SMALL`) over warps 1-8, BLOCK_N, split and stages, L2-cold, at 1 and 3
  rows: every shape is within 0-3% of its best config at 3 rows (the MTP verify), at most 5% at 1 row on the 2048x4096
  down projection (14.2 vs 13.4 us). Under 0.1 ms per step in total; left as is.
- A Triton W4A16 GEMV for the GDN projections at 1-4 rows, own layout (needs a second copy, ~0.4 GB, affordable in
  `MODE=mtp`). Scalar FMA with exponent-trick nibbles: 19.1 / 8.7 us (in / out) at one row against Marlin's 22.8 /
  10.9, but 26.7 / 12.5 at the three rows of an MTP verify (Marlin 23.1 / 10.8). Tensor-core (bf16 dequant, 8 K=16
  dots per group): 28.2 / 14.7 at three rows. The verify graph has no idle time (5.77 ms span, 5.70 busy, 989
  kernels): what is left is per-kernel overhead and kernels short of bandwidth.
- `moe-share` with a factor below 0.9: 0.85 reads 16-18% fewer experts per layer (0.9: 12%) and costs prose
  0.003-0.006 NLL at 32 and 64 rows in a step; 0.8 with the first pairing rule cost prose 0.005-0.014 at 24-80 rows
  (see Benchmarks). `HQ_MOE_SHARE=17:0.9,64:0.85` is there for whoever wants that trade.
- `moe-share` gated on the rows of a step (the first version, from 24 rows): a prompt of 24 to 256 tokens shared
  within its own prefill, so a request that ran alone no longer got the unshared routing (one-text NLL on chunks
  of 32-250 tokens moved by -0.017 to +0.004, and MTP texts changed). The gate now counts requests.
- `moe-share` with a token's r-th most probable one-token pair matched to its r-th candidate: a probable pair
  that cannot move still used up the best candidate. Moving the largest movable set of the least probable pairs
  takes 12% of the experts at a factor of 0.9 where that rule took 8-11%, at the same NLL.
- Row-dependent tiles for the int8 GDN state decode kernel (one warp per CTA, 16-row CTAs up to 24 streams): 15%
  faster alone on a hot card, nothing in the serving step (see Benchmarks).
- A lazily applied rank-1 ring for the int8 GDN state, requantizing the state every few steps instead of every
  step: more accurate, but the prototype kernel was slower alone, the bound on the gain is about 4% at 96 streams,
  it costs 72-108 MB, and the layout change reaches the prefill, replay and KV-grouping code.
- The KV cache in managed memory, so that the context pages and the weights stay (the first try at more than
  320k tokens): correct, and 1% slower while everything fits, but past the card's capacity a 400k-token prompt was
  read at 1,190 tokens per second and decoded at 1 tok/s. The sparse attention picks its 512 blocks all over the
  context, so about 16% of a step's picks fault, and an evicted KV page is copied out and back. The experts page
  far more gently (`moe-managed`): a text uses few of them, and the host copy never has to be written back.
  What works for the K/V is `HOST_KV`: pinned host memory that the card's kernels read row by row, with the
  index on the card.
- `moe-fp4-decode` at the 24 routes of an MTP K=2 verify (`HQ_MOE_FP4_MAXR=24`): verify graph 6.37 / 6.62 ms against
  6.04 / 6.40 with Marlin, alternating boots. Duplicate experts across the three tokens share weights through L2
  (their CTAs launch side by side), so an explicit dedup would save little; at one token it reads ~50% of HBM peak
  against Marlin's ~78% at three tokens.
