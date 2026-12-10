# Tried and rejected

[← Qwen4-35B-A3B: setup](../README.md) · [Results](results.md) · [Long contexts](long-contexts.md) ·
[Serving](serving.md) · [Copies and edits](spec-lookup.md) · [Docker](docker.md) · [Other cards](other-cards.md) ·
[Checkpoint](checkpoint.md) · [Stack](stack.md) · [Benchmarks](benchmarks.md) · **Tried and rejected**

- Expert pruning to 208 or 224 of 256: arithmetic QA 65/65 fell to 37/65, even with diverse calibration.
- A DFlash2 drafter in place of the MTP head for everything: it is `MODE=dflash` now, and on prose it is the
  slower of the two ([Single stream by workload](results.md#single-stream-by-workload)).
- The number of drafts from the drafter's confidence in the same step. A step's rows are fixed when it is
  scheduled, before its drafts exist, so the count can only follow the steps that came back; trimming after the
  draft needs the device to cut rows, which the PLE short-conv backend cannot.
  On the recorded acceptance a count that knew each step's outcome would give 20-25% more than the rule: that is
  what a trim on the device could reach.
- For answers that repeat their prompt (`spec-lookup`), each in a replay of 293 recorded answers through the
  scheduler's own module: a third row count between 24 and 63 (no gain); 63 rows alone (worse on short quotes
  and HumanEval); the end of a run predicted from the spread of the runs or from the longest of the last four or
  eight (the 40-record JSON edit fell from 1,197 to 969-1,059 tok/s); 24 rows for a source that was not followed
  yet (HumanEval 6 to 7% slower, the board's edit 10%); no drafter pass in a step that takes its drafts from the
  text (the scheduler sees a step's outcome two steps late, so every edit would cost two wide steps of one
  token). More than 63 draft rows does not start: the sparse attention's index kernel takes 64 query rows of one
  request on this card.
- For the lookup's places and its row count after an edit, in the same replay: the text ahead of the drafter
  only at the place the last step left it (the 220-line rename 10% slower in `MODE=dflash`, the 60-line one 8%
  in `MODE=mtp`, for 4 to 9% on the JSON edit); right behind an edit no place but the one the text was
  following, where the rule keeps both and lets the drafter's drafts choose (type hints 7% slower in
  `MODE=dflash`); a wide step's expected tokens scaled by how the request's earlier wide steps fared against
  theirs, as a running ratio (type hints 1,212 to 1,017-1,162 tok/s in `MODE=dflash`, 1,130 to 912-1,077 in
  `MODE=mtp`) or as sums (the JSON edit 1,566 to 1,481-1,557, the board's edit 760 to 699-739 in `MODE=mtp`);
  what a run has left from the request's last two to eight runs instead of their mean (the 60-line rename
  1,496 to 1,397 in `MODE=mtp`, for 2 to 5% on three tasks in `MODE=dflash`); other constants for an answer
  that repeats its own earlier lines (within 1% on every task). Three more rules changed no recorded answer's
  steps and were left out: a repeat near the followed place before a longer one far from it, no wide step
  while the text has two places and the drafter has no rows behind its own, and a hold one token longer.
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
