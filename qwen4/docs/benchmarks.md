# Benchmarks

[← Qwen4-35B-A3B: setup](../README.md) · [Results](results.md) · [Long contexts](long-contexts.md) ·
[Serving](serving.md) · [Copies and edits](spec-lookup.md) · [Docker](docker.md) · [Other cards](other-cards.md) ·
[Checkpoint](checkpoint.md) · [Stack](stack.md) · **Benchmarks** · [Tried and rejected](tried-and-rejected.md)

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
- `test_dflash2_codebook_uva.py` checks the default device, parameter names and opt-in validation on CPU.
  Add `--cuda` on an idle GPU to compare loaded weights and candidate scores with and without mapped codebooks.
- `test_dflash2_draft_fast.py`: `dflash2-draft-fast` on the card, without a server: the drafter's candidates from
  the LM head's screen are the head's top-k in the head's order, and a projection rounded to int8 answers within
  the rounding error of the bf16 one (0.7%).
- `req_tl.py`: per-request TTFT and decode timeline (streamed).
- `demo_capture.py` and `demo/`: the recordings and the renderer of the film at the top of the
  [main README](../../README.md): one request per mode with every chunk's arrival, and a 96-stream run with every
  request's times ([how it is made](../bench/demo/README.md)).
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
