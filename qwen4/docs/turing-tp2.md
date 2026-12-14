# Turing: Qwen4-35B-A3B on two RTX 2080 Ti 22 GB

[← Qwen4-35B-A3B: setup](../README.md) · [Results](results.md) · [Long contexts](long-contexts.md) ·
[Serving](serving.md) · [Stack](stack.md) · **Turing, two cards** · [Benchmarks](benchmarks.md) ·
[Tried and rejected](tried-and-rejected.md) · [Turing and Qwen3.8-27B](../../docs/turing.md)

> This track is maintained by its contributors and is not tested by the HyperQwen maintainers, who have no sm_75 card.
> CI only checks that `series-sm75` still applies to the wheel and that the launcher's arguments are right.

The rest of this track is cut for one 24 GB SM86 card. This page is the same model on two Turing cards (sm_75, tensor
parallel 2, fp16): a second patch series, `patches/series-sm75`, a launcher, `serve-sm75.sh`, and what it measured.
All numbers come from one machine (two modified RTX 2080 Ti 22 GB with NVLink, torch 2.14.0+cu130, the wheel the
series is cut against), and nothing here was reproduced on another one. The `turing-unlock` module (see
[docs/turing.md](../../docs/turing.md#turing-unlock-faster-fp16-tensor-cores)) was active for every run: it was loaded at the
December 10 boot (`turing_unlock` 2.0.0, `targets=all`, `TU102 FEAT UNLOCKED` logged for both cards) and the machine was not
rebooted before or during these runs (the first run is from December 12). That was checked from the kernel log after the
runs, not recorded while they ran, and no run was made with it off, so how much of the speed comes from the unlock is unknown;
cards without it are expected to be slower.

**In short:** with the INT4 checkpoint (4-bit Qwen4-35B-A3B; the Swift fine-tune is compared below), DFlash2 with K=4, a 524,288-token window for two sessions at once and fp8 KV,
one stream decodes 140 to 290 tok/s and two streams 250 to 510 tok/s in total, by prompt type
([speed](#speed)); a repeated long context is read from the prefix cache in 1 to 3 s ([prefix cache](#prefix-cache)).
The margins over 250 tok/s for two streams are thin in two cells ([caveats](#caveats)).

## Models tested

Every number on this page was measured with the `reasoning_effort` set to `xhigh` (the chat template's highest level;
`high` is the template default, see [Recipe](#recipe)), on one of these two target checkpoints, always with the DFlash2 drafter
unless a row says MTP:

| Name here | Checkpoint | What it is | Used for |
|---|---|---|---|
| **INT4** | [`ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound`](https://huggingface.co/ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound) at commit `996e6ed`, a W4A16 AutoRound `compressed-tensors` quantization of `Qwen/Qwen4-35B-A3B` (downloaded with `hf download` on December 6; the commit comes from the download metadata and exists in that repo; the local files were not re-hashed against the Hub) | the base Qwen4-35B-A3B model, 4-bit | all speed tables, the two 512K sessions, the soak, the speculative against non-speculative comparison, the prefill against decode measurements, and the INT4 side of the Swift comparison |
| **Swift** | [`ultimaterex/Swift-Qwen4-35B-A3B-W4A16-AutoRound`](https://huggingface.co/ultimaterex/Swift-Qwen4-35B-A3B-W4A16-AutoRound), the same recipe applied to [`ukisai/Swift-Qwen4-35B-A3B`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) | a fine-tune of Qwen4-35B-A3B (different weights, same architecture), 4-bit | the Swift side of the Swift comparison, the 32K needle checks on it, and the prefix-cache measurements (the server was Swift by then) |
| **DFlash2** | [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (its card names `Qwen/Qwen4-35B-A3B` as base) | 5-layer draft model, K=4 | speculative decoding for both checkpoints; it was not trained for Swift and its acceptance on Swift matched INT4 |
| **MTP** | the multi-token-prediction head inside each checkpoint (K=2) | built-in drafter | the MTP rows only |

The NVFP4 release was not run. No other checkpoint, no other GPU model and no other thinking level was measured, so
`high`, `low` and `off` figures would differ (shorter outputs, different draft acceptance).

## What is different from the SM86 stack

Turing has no bf16 tensor cores, 64 KiB of shared memory per block (SM86: 100 KiB or more) and no tensor-core path
for Triton's `tl.dot`, which is compiled to CUDA-core FMA. The SM86 series does not load in fp16 and several of its
kernels do not fit. `series-sm75` is 22 of the patches of `series` that have no sm_86-only code, the
`dflash2-drafter` patch, and ten `sm75-*` patches:

| patch | what it does |
|---|---|
| `sm75-fp16-dtype-gates` | QSA backend, attention layer, indexer, `ops/qsa.py` and the hyper-connection parameters accept fp16 on sm_75 (they required bf16); bf16 elsewhere is unchanged |
| `sm75-qsa-indexer-config` | launch configuration of the indexer kernels that fits 64 KiB of shared memory (the SM86 one needs 160 KiB); no kernel body changes |
| `sm75-qsa-fp8-tp2` | fp8 KV under TP=2: fp8 query accepted, fp16 output, split-K with one stage and BLOCK_N 32 |
| `sm75-gdn-replay-state` | on sm_75, the GDN replay ring (`HQ_GDN_REPLAY=1`) is counted in the config-time state page size |
| `sm75-mtp-draft-head` | on sm_75, the `HQ_MTP_VOCAB` head is an fp16 slice of the lm_head (this series has no int8 head op); other GPUs keep the int8 head |
| `sm75-dflash2-fp16-scale` | the drafter's layer-0 MLP overflows fp16 (0% acceptance); with fp16 drafter weights `o_proj` and `down_proj` are scaled by 1/32, which RMSNorm cancels (`HQ_DFLASH_RES_SCALE` overrides; bf16 is left at 1) |
| `sm75-dflash2-draft-subhead` | `HQ_DFLASH_VOCAB` (opt-in): the drafter's candidates come from a 64k-token subset, rows padded to a multiple of 64 |
| `sm75-qsa-indexer-mma` | decode indexer scorer with `mma.sync` through inline PTX (485 to about 90 us per layer at 190K); `HQ_QSA_MMA=0` turns it off |
| `sm75-attn-window-splitk` | on sm_75, window-aware split-K segments also for short multi-token causal queries (drafter attention 440 to 90 us per layer) |
| `sm75-topk-topp-triton` | the Triton top-k/top-p sampler is enabled on sm_75 (about 1.5 ms per step when sampling) |

The patches were cut by diffing the vLLM tree before and after each one (the stack's other patches are exported
from commits on a vLLM checkout). The measurements below were made on the tree before the review's gating (see
[Caveats](#caveats)); the gated series changes eight files of it, and a boot of `serve-sm75.sh` from a fresh
`install-sm75.sh` venv with it was re-measured on December 14 (Swift checkpoint, same flags, one run per cell):
the same 1,274,524-token KV pool, short math 295 / 500 (greedy) and 290 / 486 (T=0.6), short prose 154 / 270 and
160 / 253, 32K 188 / 241 (299 while both decode) and 173 / 242 (301), draft acceptance 0.75-0.78 math, 0.26-0.30
prose, 0.39-0.44 32K, both 32K needles correct greedy and at T=0.6, no NaN; `MODE=mtp` booted and gave 199 / 359 on
short math with a tool call answered. The earlier Swift numbers of the same cells ([Swift and INT4](#swift-and-int4))
are within about 5% except two-stream sampled prose (273 then, 253 now; the cell's spread is about that large). The sm_86-only patches (`hc-sm86`, `small-linear`, `gemma-norms`,
`sampler-topk`, `lm-head-screen*`, `qsa-*-sm86`, `w8a16-triton`, `head-block`, ...) and the ones with 3090-tuned
constants are not in the series; some of them could be re-tuned for Turing and have not been tried.

## Recipe

    git clone https://github.com/syv-ai/HyperQwen && cd HyperQwen
    VENV=$PWD/venv-qwen4-sm75 bash qwen4/install-sm75.sh        # the wheel, the base diff and series-sm75 (33 patches)
    hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2
    MODEL=<W4A16 checkpoint> VENV=$PWD/venv-qwen4-sm75 bash qwen4/serve-sm75.sh

`MODEL` is a W4A16 AutoRound checkpoint in the `compressed-tensors` `pack-quantized` format of
`Qwen4MoeForConditionalGeneration` (4-bit symmetric weights in groups of 128, groups of 32 in the MTP experts, a bf16
`lm_head`): 21.25 GB on disk. Two were measured: a
W4A16 AutoRound checkpoint of the base model ("INT4", `ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound`) and
[`ultimaterex/Swift-Qwen4-35B-A3B-W4A16-AutoRound`](https://huggingface.co/ultimaterex/Swift-Qwen4-35B-A3B-W4A16-AutoRound)
("Swift"). The `HyperQwen` checkpoint of the SM86 track has an int8 `lm_head` and was not tried here. The launcher
sets what the measurements used:

    vllm serve $MODEL --served-model-name qwen4 --trust-remote-code --language-model-only --dtype half \
      --tensor-parallel-size 2 --kv-cache-dtype fp8 --max-num-seqs 2 --max-num-batched-tokens 2048 \
      --no-enable-extensible-kv-cache --moe-backend marlin \
      --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' \
      --engram-config '{"cpu_offload":true,"disk_offload":false}' \
      --gpu-memory-utilization 0.90 --max-model-len 524288 \
      --speculative-config '{"method":"dflash","num_speculative_tokens":4,"model":<drafter>,
        "attention_backend":"TRITON_ATTN","kv_cache_dtype":"float16","draft_sample_method":"greedy"}'
    # with HQ_GDN_REPLAY=1 HQ_GDN_GROUP=10 HQ_DFLASH_VOCAB=qwen4/data/mtp_vocab64k.pt

- `--dtype half`: the checkpoint's `config.json` says bf16, which Turing cannot run.
- Graphs are decode-only (`FULL_DECODE_ONLY`); a step that mixes a prefill chunk runs eagerly.
- `HQ_GDN_GROUP=10` is what makes two 512K sessions fit ([below](#two-sessions-of-512k-tokens)).
- The engram (n-gram) tables stay in host memory: about 40 GiB of host RSS. Decode did no disk reads in the
  `/proc/<pid>/io` check, so the host needs the memory free.
- It binds 127.0.0.1; `HOST=0.0.0.0` with `VLLM_API_KEY=<key>` serves other machines. Any other `HOST` than
  127.0.0.1, `localhost` or `::1` without `VLLM_API_KEY` is refused before anything starts.

Clients: base URL `http://127.0.0.1:8000/v1`, model `qwen4`. The thinking level is
`chat_template_kwargs.reasoning_effort` (`xhigh`, `high`, `low`, `off`); without it the template says `high`.
`DEFAULT_KW='{"reasoning_effort":"xhigh"}'` sets a server-side default that a request's own value overrides.

## Speed

Tokens per second, one stream / two streams in total, thinking `xhigh`, INT4 checkpoint unless a heading says otherwise, steady state (server healthy, one warm-up
request, page cache warm), fresh prompts without prefix-cache hits. The run-to-run spread between repeated cells is
about 5%. `bench/sm75/matrix.sh` makes the table.

**Final configuration** (INT4 checkpoint, DFlash2 K=4, window 524,288, GDN groups of 10, 64k draft vocabulary, fp8 KV,
chunks of 2048; short cells 1,536 tokens):

| prompt | greedy | T=0.6 |
|---|---|---|
| short math | 290 / 510 | 293 / 487 |
| short prose | 165 / 258 | 151 / 259 |
| 32K prompt | 176-184 / 282-313 | 169-182 / 285-298 |

Per step the GPU time is 14.6-14.8 ms (one stream) and 17.7-18.2 ms (two) at 32K. The step is GPU-bound; the host adds
nothing under async scheduling.

**Where it came from** (short prose and 32K, same method):

| configuration | short prose | 32K greedy |
|---|---|---|
| TP=2, graphs, no speculation | 98 / 178 | |
| MTP K=2 (64k head, GDN replay) | 143 / 251 | 152 / 270 |
| DFlash2 K=4 | 145 / 267 | 150 / 269 |
| DFlash2 K=4 + the `sm75-*` perf patches | 144 / 272 | 186 / 292 |

Other prompts under MTP K=2, before the perf patches: code 173 / 296, math 188 / 327, a multi-turn chat 154 / 276.
Against MTP K=2 (thinking xhigh, greedy), DFlash2 K=4 gave 273 / 463 against 185 / 328 on short math and 145 / 267
against 140 / 251 on short prose: it wins on math and code and is about level on prose. K=7 gave 345 / 550 on math but lost on prose (138 / 229);
K=3 and K=5 against K=4 (same configuration, 1 / 2 streams):

| cell | K=3 | K=4 | K=5 |
|---|---|---|---|
| short math greedy | 247 / 453 | 283 / 490 | 303 / 525 |
| short math T=0.6 | 244 / 429 | 270 / 483 | 309 / 505 |
| short prose greedy | 167 / 272 | 156 / 276 | 148 / 277 |
| short prose T=0.6 | 139 / 256 | 150 / 254 | 164 / 246 |
| 32K greedy | 171 / 317 | 179 / 297 | 171 / 294 |
| 32K T=0.6 | 174 / 286 | 181 / 298 | 176 / 279 |

K=4 is the balanced choice: K=5 is best on math and worst on two-stream sampled prose; K=3 loses 15 to 20% on math.

**What the perf patches bought** (per step, 32K, two streams): Triton sampler 1.5 ms (sampling only), window split-K for
the drafter 1.8 ms, 64k drafter head 0.5 ms (+0.19 ms from the row padding), `mma.sync` indexer 0.3 ms at 32K and
3.4 ms at 190K. Profile of the remaining step (about 18.6 ms): Marlin MoE 3.2 ms (at the memory-bandwidth roofline),
HC GEMMs 3.2 ms, lm_head 0.9 ms, custom allreduce 1.2 ms, sparse attention 1.6 ms. Allreduce+norm
fusion, MoE glue fusion and an HC GEMM replacement were analysed and not built (each below 2% by estimate).

### Swift and INT4

Same flags, tok/s for 1 stream / 2 streams (INT4 is the mean of two runs, Swift one run):

| cell | INT4 | Swift, DFlash2 K=4 | Swift, MTP K=2 |
|---|---|---|---|
| math T=0 | 290 / 503 | 299 / 515 | 195 / 355 |
| math T=0.6 | 280 / 489 | 293 / 499 | 191 / 347 |
| prose T=0 | 162 / 257 | 146 / 260 | 139 / 252 |
| prose T=0.6 | 144 / 261 | 152 / 273 | 139 / 260 |
| 32K T=0 | 173 / 250 | 176 / 244 | 167 / 232 |
| 32K T=0.6 | 178 / 239 | 172 / 231 | 160 / 224 |

Speed is a tie within the noise. Draft acceptance per draft token is the same (math .74-.78 against .77-.79, prose
.23-.31 against .25-.30, 32K .38-.46 against .39-.44), so the DFlash2 drafter built for the base model works on Swift,
and the `lm_head` and embeddings of the two checkpoints are byte-identical (sha256), so the 64k vocabulary file is valid
for both. Swift's own MTP head works and is 5 to 35% slower than DFlash2 K=4.

A looping check (31 prompts x 3 samples = 93 per cell, 6,000 tokens at most, `xhigh`, same seeds, `bench/sm75/loop.py`):

| model, sampling | hit the token cap | thinking never closed | median / mean thinking tokens | correct (30 checkable) |
|---|---|---|---|---|
| INT4, T=1.0 top_k 20 | 38 | 27 | 2169 / 2884 | 24 |
| Swift, T=1.0 top_k 20 | 29 | 20 | 1568 / 2464 | 24 |
| INT4, T=0.6 | 35 | 24 | 1956 / 2725 | 24 |
| Swift, T=0.6 | 27 | 19 | 1692 / 2405 | 24 |

Swift hit the cap 20 to 25% less often and thought 12 to 30% fewer tokens, with the same correctness and no real
difference in n-gram repetition (genuine loops were rare in both: most cap hits are long answers to open-ended
prompts, and 6,000 is a low cap). At n=93 the difference is modest and not statistically strong. It does not show that
Swift fixes looping, and the model card's own claim (10 to 25% fewer thinking tokens on easy prompts) was not checked
against an independent measurement beyond this.

## Two sessions of 512K tokens

With one GDN group, every KV block is sized for the 30 GDN layers (2,368 tokens a block) and the pool is too small.
`HQ_GDN_GROUP=10` splits them into three groups (seven KV groups), and the blocks shrink about 3x. Per card at
`--gpu-memory-utilization 0.90`: 7.37 GiB of KV, 1,272,330 tokens (2.43x of 524,288), 19.6 GiB used idle and 20.4 GiB
after a 190K prefill. Do not go to 0.965: the pool grows to 1.51M tokens but the first 32K prefill runs out of memory
in the indexer's prefill workspace (512 MiB, 314 MiB free).

INT4 checkpoint. Greedy, `xhigh`, `ignore_eos` so that both streams decode all 3,000 tokens, a needle at 40% depth (`bench/sm75/longtest.py`):

| prompt tokens (each) | prefill | needles | decode per stream, both decoding | combined |
|---|---|---|---|---|
| 189,991 + 189,756 | 120 s / 189 s | both correct | 147.4 / 141.0 | 288 |
| 419,499 + 419,830 | 551 s / 425 s | both correct | 144.9 / 157.1 | 302 |
| 499,837 + 499,987, prefix-cache rerun | TTFT 1-1.4 s | both correct | 156.5 / 154.6 | 311 (19 s window) |
| 499,837 + 499,987, fresh | 544 s, then 800 s | both correct | | |

One stream at about 500K decodes 159 tok/s; at 190K, 149 tok/s. Fresh long prefills are serialised at 0.9 to 1.3K
tok/s, so two 500K prompts take about 13 minutes to the second one's first token, and while the second prefills the first
decodes 9 tok/s. No out-of-memory, no NaN. Caveats: the 190K and 420K prompts share their leading files with the 500K
ones (the same seeds), so part of their prefill may have been cache hits; and with `ignore_eos` the model emits garbage
after its answer, so only the needle and the decode rates mean anything.

A 30-minute soak (2 clients, T=0.6, mixed short / 32K / 100K prompts with a needle each, 130 requests): no errors, same
server process throughout, 74 of 74 needles correct, no NaN or empty answers; GPU memory moved from 20,900 to 20,906 MiB
and host RSS stayed at 39.9 GiB (`bench/sm75/soak.py`).

## Prefix cache

Measured on the Swift checkpoint with DFlash2 K=4 (thinking `xhigh`); the mechanism does not depend on the checkpoint, but the INT4 numbers were not taken.

The prefix cache is on by default, and the launcher passes `--enable-prompt-tokens-details` so that
`usage.prompt_tokens_details.cached_tokens` is reported. In this hybrid model a hit is a multiple of the attention block
(2,368 tokens): `floor(prompt / 2368) * 2368` of the earlier turn's prompt. A coding agent that keeps a long main context
while a subagent runs in the other slot (`bench/sm75/pc.py`: main turn 1, a subagent of three turns with its own system
prompt, main turn 2 with the assistant turn and a tool result, main turn 3; real Python source as tool results, six tool
definitions, a needle at 40%):

| main context (prompt tokens) | turn 1, cold TTFT | turn 2 cached / prompt | turn 2 TTFT |
|---|---|---|---|
| 33.0K, alone | 13.1 s | 30,784 / 33,041 | 1.14 s |
| 33.0K, while the subagent decodes | 13.4 s | 30,784 / 33,090 | 1.22 s |
| 115.9K, alone | 55.0 s | 113,664 / 115,974 | 1.48 s |
| 112.4K, while the subagent decodes | 51.9 s | 111,296 / 112,437 | 0.88 s |
| 225.7K, alone | 128.1 s | 224,960 / 225,791 | 0.96 s |
| 245.4K, while the subagent decodes | 143.5 s | 243,904 / 245,524 | 1.68 s |
| 463.6K, both slots in use | 354.1 s | 461,760 / 463,664 | 2.75 s |

The same turn 2 without a cache takes 13.3 s at 33K and 55.2 s at 116K. With the subagent decoding, main and subagent
together reached 301 to 339 tok/s. Findings:
- The tokens turn 1 generated are always re-read in turn 2 (blocks completed during decode are not reused by vLLM's
  hybrid cache); that costs the last partial block plus the new tokens, 1 to 3 s at any context length.
- Re-sending the assistant turn with or without its reasoning gives the same cached count and a TTFT within 0.3 s.
- A 464K main context stayed cached (TTFT 2.5 s) after two more sessions of 498K and 487K tokens had been read (1.45M
  distinct tokens in all, more than the 1.27M-token pool): the least recently used sessions were evicted, not the main one.
- Anything that changes earlier in the history (system prompt, tool order, compaction) loses the cache from that point.
- It was run with the chat API and a synthetic history shaped like a coding agent's, not with a real agent client.

## Prefill speed

Prefill speed: (cold prompt, time to first token divided by prompt tokens, so it includes scheduling and the first decode step; the first stream's own prompt with the other slot idle or decoding; Swift checkpoint, DFlash2 K=4, `xhigh`, `--max-num-batched-tokens 2048`):

| prompt tokens | cold TTFT | about tok/s |
|---|---|---|
| 33K | 13.1 s | 2,500 |
| 116K | 55.0 s | 2,100 |
| 226K | 128 s | 1,760 |
| 464K | 354 s | 1,310 |
| 500K (INT4, fresh) | 544 s | 920 |

Prefill gets slower with context length (about 2.5K tok/s at 32K, 0.9 to 1.3K tok/s at 464K to 500K), and two fresh 500K prompts are served one after the other, so the second one's first token comes about 13 minutes in. A mixed prefill and decode step runs eagerly at about 0.43 ms per prefill token (compute-bound, about 2.4K tok/s). While one stream prefills a 32K prompt, the other stream's decode drops to 5 to 10 tok/s for about 13 s; no chunk size (256 to 4096) keeps it above 130 tok/s, and `--max-num-batched-tokens 1024` halves the worst stall for about 3% longer prefill. With the prefix cache, resuming a 33K to 464K context takes 0.9 to 2.8 s instead (table above). These are not a dedicated prefill benchmark: one run per row, about 5% noise or more, and the 500K row is INT4 while the rest are Swift.

## Prefill against decode

A mixed prefill+decode step is eager and costs about 0.43 ms per prefill token (prefill is compute-bound at about 2.4K
tok/s), so one stream's decode almost stops while the other's 32K prompt is read. Stream B decodes short prose and stream A
submits a fresh 32K prompt (T=0.6; `bench/sm75/interf.py`):

| `--max-num-batched-tokens` | A's TTFT | B decodes during A's prefill | longest stall of B | both decoding, per stream |
|---|---|---|---|---|
| 2048 (default) | 12.9 s | 5-6 tok/s | 0.86 s | 117 |
| 1024 | 13.3 s | 7-9 | 0.45 s | 121-140 |
| 512 | 14.4 s | 10 | 0.27 s | 111 |
| 256 | 32.1 s | 10 | 0.29 s | 121 |
| 4096 | 29-34 s | 1 | 3.5-6.5 s | 121-125 |

No chunk size keeps B's decode high during the prefill. 4096 is strictly worse and 256 or less collapses the first-token
time. 1024 halves the worst stall for +3% in A's TTFT, but single-stream 32K greedy came out 167-174 against 179-184 at
2048 in one set of runs (a later 2048 run gave 176, so this may be noise); the default stays 2048, `MNBT=1024` is there.

## Correctness checks

- Speculative against non-speculative (INT4), greedy, 20 prompts x 600 tokens: the streams diverge on 20 of 20 prompts, after 52
  to 83 identical tokens on average, but so do two runs of the non-speculative server against each other (77 on average).
  At the divergence the top-1/top-2 logprob gap is mostly under 0.4 nats (median about 0.12): near-tie flips with coherent output; the cause of the
  run-to-run nondeterminism (fp16 split-K, Marlin, prefix-cache chunking are candidates) was not isolated. Exact greedy equality cannot be tested on this stack and
  no distributional test (KL over many tokens) was run. (`bench/sm75/lpcmp.py`, `lpanalyze.py`)
- Needle retrieval at 32K (two prompts), 100K, 190K, 225K, 245K, 420K and 464K to 500K was correct in every run, with no NaN.
- Kernel checks that need a free GPU: `idx_check.py` (the `mma.sync` scorer against the old kernel, 1 to 8 decode tokens,
  non-contiguous pages; it flags an error above 1e-3), `attn_test.py` (window split-K against the 2D path), `topp_test.py`
  (Triton sampler against the PyTorch sort path).
- No quality evaluation of the 4-bit checkpoints against the NVFP4 release or against bf16 was made.

## Caveats

- **Noise and thin margins.** Repeated cells differ by about 5%. Two-stream short prose with sampling is 254 to 259 tok/s,
  and the 32K two-stream cells are 231 to 317 depending on the cell: read these as "about 250", not as a guaranteed
  floor. Decode while another request's long prompt is prefilled is 5 to 10 tok/s for as long as that prefill takes.
- **One machine.** The series was applied and measured on one host; the patch application was repeated on a copy of the
  wheel, the GPU runs were not repeated elsewhere.
- **Pinned wheel.** The patches are cut against `0.35.0rc1.dev241+g3a3294feb` with `--fuzz 0`; a different nightly will
  need re-cutting. `apply-sm75.sh` warns when the installed version differs.
- **fp16 constraints.** Activations and the weights the checkpoint leaves unquantized (router and shared experts, hyper-connection, the GDN a/b projections, the QSA indexer projection, embeddings, lm_head; bf16 in the checkpoint, cast with `--dtype half`) run in fp16; the 4-bit weights (routed experts, and all other linear layers not in that list, including the attention projections) are dequantized to fp16 inside the kernels; the target's KV cache is fp8 (fp16 optional; the drafter's KV is fp16); accumulation precision inside the kernels was not audited. `--kv-cache-dtype bfloat16` is refused on sm_75. fp16 overflows were found in the drafter only (fixed by the
  1/32 scaling); the target model showed no NaN in any run, but the near-tie drift above was not attributed to fp16 specifically.
- **Gating.** Every behaviour change of the `sm75-*` patches is gated, so the two series could be mixed without
  changing what another GPU runs: on compute capability 7.5 (`sm75-gdn-replay-state`, `sm75-mtp-draft-head`,
  `sm75-attn-window-splitk`, `sm75-topk-topp-triton`, the split-K stages of `sm75-qsa-fp8-tp2`, the fp8-query output
  dtype in `ops/qsa.py`), on fp16 (`sm75-dflash2-fp16-scale`, the hyper-connection padding), on fp16 on compute
  capability 7.5 (the QSA dtype gates; fp16 is still refused elsewhere) or on fp16 with (4, 128) indexer heads on 7.5
  (`sm75-qsa-indexer-config`, `sm75-qsa-indexer-mma`). `HQ_DFLASH_VOCAB` (`sm75-dflash2-draft-subhead`) is opt-in on
  any GPU and `serve.sh` does not set it. For bf16 the rewritten checks (dtype tests, `fp8` detected by dtype, the
  hyper-connection parameters in the model's dtype) are equivalent to the ones they replace. This was read from the
  code, not run: the maintainers' sm_86 card and anything newer were not used to test it.
- **The sm_86 optimisations are missing** (HC kernels, small-linear, LM-head screen, w8a16, HiSparse host KV, int8 GDN
  prefill, qsa-prepare). Host-memory KV was not made to work: with `--kv-offloading-size` the KV guard still required GPU-resident KV for the whole
  `max-model-len` (seen on one card in a first bring-up, not retried under TP=2).
- **Checkpoints.** Only the two W4A16 checkpoints above were run. The Swift speed and looping numbers are from one run
  each at the stated sampling.
- **Prompts** for the benchmarks are built from the Python source files of the venv (`mkprompts.py`), so they differ
  slightly with another vLLM tree; the tools write only into `HQ_OUT` and `HQ_PROMPTS` (both default to the current
  directory), never into the checkout.

## Benchmarks

`bench/sm75/`, run against a started server (`HQ_URL`, default `http://127.0.0.1:8000`; `HQ_OUT` for result files and
`HQ_PROMPTS` for the 32K prompts, both default to the current directory, `HQ_PROMPTS` to `HQ_OUT` when that is set):

| tool | what it does |
|---|---|
| `mkprompts.py` | writes `prompt32k_A.txt` and `prompt32k_B.txt` (two 32K-token prompts with planted facts) into `HQ_PROMPTS` from the venv's Python files; needs the server for `/tokenize`; `matrix.sh`, `quick.sh`, `needle.py` and `interf.py` read them there |
| `matrix.sh TAG` | the speed matrix: short math and prose, 32K, greedy and T=0.6, 1 and 2 streams (`p5bench.py` is its client) |
| `quick.sh TAG` | the 32K cells with a fixed seed and the GPU step time (`steps.py`) |
| `needle.py` | the two 32K needle prompts, checks that the planted facts are in the answer |
| `longtest.py TOKENS STREAMS` | long prompts with a needle at 40%, per-stream decode rate in the overlap window |
| `interf.py TAG` | prefill-against-decode interference |
| `loop.py TAG TEMP [N] [MAXTOK]` | looping and thinking-length check on the 31 prompts of `prompts.py` |
| `lpcmp.py TAG`, `lpanalyze.py` | greedy logprob runs and their divergence analysis |
| `soak.py MINUTES` | mixed-length soak with memory sampling (`soak-result.json`, `soak-mem.csv` in `HQ_OUT`) |
| `pc.py TOKENS seq\|conc [SEED]`, `pclib.py` | prefix-cache test: main agent plus subagent (`results-*.json` in `HQ_OUT`) |
| `idx_check.py`, `attn_test.py`, `topp_test.py` | kernel checks against the reference paths (stop the server first; they use the GPU) |
