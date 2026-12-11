# Results

[← Qwen4-35B-A3B: setup](../README.md) · **Results** · [Long contexts](long-contexts.md) · [Serving](serving.md) ·
[Copies and edits](spec-lookup.md) · [Docker](docker.md) · [Other cards](other-cards.md) ·
[Checkpoint](checkpoint.md) · [Stack](stack.md) · [Benchmarks](benchmarks.md) ·
[Tried and rejected](tried-and-rejected.md)

Measured on a rented RTX 3090 (vast.ai, driver 615, 270 W cap, shared Broadwell host), 2026-12-05 to 12-11:

| workload | result |
|---|---|
| 96 concurrent prose streams, closed loop, 512 tokens, T=0.7 (`MODE=conc`) | **2857-2879 tok/s** sustained (64: 2652-2660, 48: 2320-2322, 32: 1962-1964, 24: 1639, 16: 1321-1324), the first token after 0.70 s. Before `MODE=conc` had prefill graphs up to the 1,024-token step: 2811-2831 (64: 2654-2655, 48: 2306-2315, 32: 1911-1914, 24: 1622-1629, 16: 1292-1308), and then with `HQ_MOE_SHARE=0`: 2740-2759 (64: 2564-2567, 48: 2241, 32: 1880-1884, 24: 1556-1570) |
| single stream, no speculation (`MODE=conc`) | 184-195 tok/s |
| single stream, MTP head (`MODE=mtp`), streamed, greedy | prose 226 tok/s, math 383-388, code 397-400 (1.67 / 4.79 / 4.25 tokens per step), TTFT ~80 ms; HumanEval problems 757, GSM8K 471; a file sent back with edits 1,180-2,024 ([Copies and edits](spec-lookup.md)) |
| single stream, DFlash2 drafter (`MODE=dflash`), streamed, greedy | prose 205 tok/s, math 431-438, code 415-418 (1.75 / 5.52 / 4.80 tokens per step); HumanEval problems 881, GSM8K 545; a file sent back with edits 1,063-2,125 |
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
| RTX 3090 Ti (SM86, 350 W, Ryzen 5950X), `b58a21e` and `1f4affd` | 96: 3521 tok/s, no preemption | 213 (207 at 55k context) | 266 / 387 / 376 | the reporter's host runs gpu-unlock, a third-party kernel module that lifts the GeForce tensor-core rate cap (not part of this track, not tested here); prefill 8.5k tok/s at 1k, 7.9k at 55k; llama.cpp (UD-IQ4_XS) on the same card: 127 single, 142 / 209 / 204 with MTP. At `1f4affd`, with the vision tower served (a local change to `serve.sh`; now `VISION=1`) and `MODE=mtp SEQS=8 MML=122880 KVM=1700000000 HQ_LM_SCREEN=0`: 22 A4 pages as images (47k tokens), a 100k-token prompt, eight 14k-token prompts at once, tool calls and `json_schema` output work, `overlap_check.py` flags 0 of 12 answers at 4 streams and 0 of 24 at 8, peak 23,784 of 24,564 MiB. Found the prefix-cache corruption (`gdn-replay-prefix-cache`) and the MTP experts' scale (see [Checkpoint](checkpoint.md)) |
| RTX 3090 (SM86, 350 W, WSL2 on Windows 11, the card also drives the desktop), `ebe6be3` and `022088e` | at `022088e` 48: 2464 tok/s, 80: 2752 | - | 193-206 / 277-281 / 291-297 (AL 1.73 / 2.53-2.56 / 2.51-2.52), at `022088e` 210-223 / 307-309 / 318-319 | 5-10% under this page's MTP numbers despite the higher power limit; the reporter suspects WSL2 and the display, not isolated. Startup 610 s with the shards on NTFS through `/mnt`. Found FlashInfer's first-boot build using an older system `nvcc` (see [On other cards and shared cards](other-cards.md)); at `022088e` the first boot gets through on its own with Ubuntu's `nvcc` 12.4 first on `PATH` (ready after 581 s), `repeat_check.py` passes in both modes and `overlap_check.py` flags 0 of 6 answers. The same commit also runs under Docker Desktop (WSL2 backend) from an image the reporter built, ready after 713 s on a cold cache, with the same MTP rates |
| 2x RTX A4000 (TP2), `b58a21e`, `7e23fbb` and `022088e` | 24: 1315-1322 tok/s | - | 177 / 248 / 252 (AL 1.71 / 2.54 / 2.49) | Eager at the first two commits: NLL on the default docs at 8192 context 1.639-1.643; int8 vs bf16 GDN state 1.6387 vs 1.6399 (ranges overlap). int4 vs int8 GDN projections (int8 state, 8 slots, no MTP): 18.1 vs 19.0 tok/s at 1 client and 127 vs 131 at 8, NLL 1.650 vs 1.639, 410 MiB less per GPU. On that setup the int4 projections buy memory, not speed. At `022088e` (`MML=4096`, MTP K=2): found that the LM-head screen returned one rank's shard of the vocabulary (QA 17/65 one question at a time in `MODE=conc`, 14/65 in `MODE=mtp`) and fixed it in PR #500 (`lm-head-screen-tp`: 65/65 in both, `repeat_check.py` 14 of 14 in both). The stream and MTP columns are from that run, the MTP one with the reconverted MTP experts |

The 3090 Ti numbers are above this page's 3090 numbers for three reasons that are not the software: 350 W against
this box's 270 W cap, faster memory, and the host-side tensor-core unlock, which this track has not been measured
with on a plain 3090.

## Single stream by workload

One request at a time, greedy, on the four prompts of the [qwen4_fast](https://github.com/chenwainuo/qwen4_fast)
board (256 new tokens) and on its HumanEval-164 and GSM8K-200 runs (512 new tokens, thinking off), with
`bench/board.py` and `bench/suites.py` on the 3090 at 270 W, 2026-12-08 (the first two columns 2026-12-10 at
`MML=8192`, with `spec-lookup`; the fourth 2026-12-09). A cell is decode tok/s with the tokens
per step in parentheses; a suite cell is the number solved, then the mean of the problems' rates and the fastest
problem, with the tokens per step of the whole suite. The last column is what qwen4_fast publishes for an RTX
3090 with its own engine and 3-bit experts (`BENCHMARK_REPORT.md`, 2026-12-08), not a run of ours:

| workload | `MODE=mtp` | `MODE=dflash` | MTP, 2 drafts in every step (`ADAPT=0`) | DFlash2, 7 drafts in every step (`ADAPT=0`) | qwen4_fast, published |
|---|---|---|---|---|---|
| prose essay | 285.6 (2.31) | 261.5 (2.37) | 303.3 (2.21) | 244.0 (2.44) | 205.0 (2.52) |
| quicksort with comments | 420.8 (3.94) | 447.7 (4.49) | 357.8 (2.61) | 474.7 (4.74) | 304.9 (3.85) |
| 20 JSON records | 460.4 (4.74) | 447.1 (4.49) | 381.9 (2.78) | 450.7 (4.49) | 410.5 (5.12) |
| a rename in a 30-line file, 212 tokens | 773.3 (12.47) | 946.9 (14.13) | 391.1 (2.94) | 734.6 (7.57) | 606.1 (7.89); 654.2 with its prompt lookup |
| the same four with thinking on | 301.1 / 368.7 / 378.1 / 603.8 | 296.1 / 393.1 / 363.1 / 594.0 | 316.4 / 329.2 / 339.7 / 383.0 | 300.6 / 418.4 / 364.0 / 531.5 | 290.7 / 337.5 / 325.3 / 459.8 |
| HumanEval-164 | 152/164, 757.5, 1,365.9 (8.66) | 152/164, 880.7, 1,404.5 (9.68) | 149/164, 386.2, 425.7 (2.87) | 153/164, 694.9, 856.6 (6.77) | 149/164, 563.7, 640.0 (7.17) |
| GSM8K-200 | 194/200, 470.8, 611.0 (4.49) | 196/200, 545.4, 809.1 (5.08) | 193/200, 369.0, 405.3 (2.70) | 195/200, 557.4, 806.7 (5.22) | 196/200, 463.7, 591.5 (5.82) |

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
`overlap_check.py` flags no answer in both modes.

The rename and the HumanEval answers repeat text of their prompt, and the first two columns draft it from there
(`spec-lookup`): without it (`LOOKUP=0`) the rename runs at 623.9 and 733.8 tok/s and HumanEval at 592.2 and
690.6. A 220-line file sent back with an identifier renamed runs at 1,643 tok/s in `MODE=mtp` and 1,526 in
`MODE=dflash` (qwen4_fast publishes 1,042 for a 220-line edit with its prompt lookup); see
[Copies and edits](spec-lookup.md).

For reference, Strata (llama.cpp fork, UD-IQ4_XS + MTP) reports about 230 tok/s prose and 250 code single-stream
on a 3090.

## Streams and context

How many requests `MODE=conc` runs at a time and how long each may be come out of the same KV cache. A running
request takes 17 pages whatever its length (its GDN states and the rest of its fixed state, 20.7 MB) and one page
more per 112 tokens of context, prompt and answer together. A page is 1.22 MB, and the launcher's 2.6 GB are
2,133 of them. So the more requests run, the shorter each can be:

| requests at a time | 96 | 64 | 48 | 32 | 24 | 16 | 8 |
|---|---|---|---|---|---|---|---|
| tokens of context for each | 560 | 1.8k | 3.0k | 5.5k | 8.0k | 13k | 28k |

96 at a time is for short requests: the 2857-2879 tok/s above are one-line prompts with 512-token answers, 22
pages each. When the running requests need more pages than there are, vLLM preempts some: it frees their pages and
reads their context again later. The answers do not change, the reading is done twice. The launcher keeps 3% of
the pages free when it admits a request (`--watermark 0.03`), so that the running ones can grow into them and a
new one waits in the queue instead: with 96 requests of 444 and 844 tokens that is 4 to 6 preemptions in two
minutes where there were 68 to 87. The log's
`GPU KV cache size: 121,344 tokens` is not a sum that the requests share: it is `MML`, 2048 tokens, times the 59
requests of that length that fit.

For longer requests set `MML`, the longest request the server accepts, and a `SEQS` that fits, so that a request
too many waits in the queue instead of being preempted: 2133 / (17 + `MML` / 112), which is `MML=4096 SEQS=39`,
`MML=8192 SEQS=23` or `MML=16384 SEQS=13` in front of the `conc` line. Measured with `bench/ctx_bench.py` on the
3090 with `MODE=conc MML=16384`: prompts cut from books and Wikipedia, answers of 256 to 768 tokens, closed loop,
120 s after 30 s of warm-up (2026-12-11):

| requests at a time | prompt | output tok/s | prompt tok/s | requests a minute | first token, median / p90 | KV cache at most | preemptions |
|---|---|---|---|---|---|---|---|
| 96 | 444 tokens | 1764 | 1579 | 214 | 2.94 / 3.71 s | 98% | 6 |
| 96 | 844 | 1377 | 2356 | 168 | 7.80 / 9.20 s | 97% | 4 |
| 64 | 1,044 | 1296 | 2644 | 152 | 0.55 / 0.81 s | 89% | 0 |
| 48 | 1,544 | 981 | 2997 | 116 | 0.49 / 0.79 s | 77% | 0 |
| 32 | 2,794 | 641 | 3608 | 78 | 0.66 / 1.19 s | 68% | 0 |
| 24 | 4,043 | 483 | 3774 | 56 | 0.87 / 1.62 s | 63% | 0 |
| 16 | 6,043 | 325 | 4079 | 40 | 1.22 / 2.35 s | 56% | 0 |
| 8 | 12,043 | 188 | 4315 | 22 | 2.33 / 2.99 s | 48% | 0 |

With long prompts most of a step is reading them, 1,024 prompt tokens per step next to the streams that decode
(`--max-num-batched-tokens`), so the output rate falls as the prompts grow and the requests a minute are the
figure to plan with. The first two rows are what happens past the table above: the server keeps answering, and a
request waits in the queue for its pages, so its first token comes after seconds. Without the 3% kept free
(`-- --watermark 0` behind the line) the two rows were 1713 and 1320 tok/s with 87 and 68 preemptions, and the
first token came after 2.16 and 7.37 s. The same boot ran the one-line shape at 2858 tok/s: a larger `MML`
costs short requests nothing.

The 2857-2879 tok/s are 96 requests that start together, four times over. When every stream sends its next
request as its answer ends, a prompt arrives every few steps, and a step that reads one next to the decode rows
takes about 51 ms where a decode step takes 31. So while requests decode the launcher reads the prompts that
arrive in every fourth step, several in one step (`--prefill-schedule-interval 4`; a prompt that is longer than
a step is read at once, in every step):

| 96 streams, one-line prompts, a request as the last one ends | tok/s | first token, median / p90 |
|---|---|---|
| answers of 256 to 768 tokens | 2800 (2668 without the interval) | 0.34 / 0.45 s (0.34 / 0.42) |
| answers of 32 to 96 tokens | 2170 (1874) | 0.32 / 0.38 s (0.33 / 0.45) |
