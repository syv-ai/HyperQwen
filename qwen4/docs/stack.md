# Stack

[← Qwen4-35B-A3B: setup](../README.md) · [Results](results.md) · [Long contexts](long-contexts.md) ·
[Serving](serving.md) · [Copies and edits](spec-lookup.md) · [Docker](docker.md) · [Other cards](other-cards.md) ·
[Checkpoint](checkpoint.md) · **Stack** · [Benchmarks](benchmarks.md) · [Tried and rejected](tried-and-rejected.md)

A separate track from the main series: Qwen4 needs a newer vLLM than the pin in `qwen3.8/docker/requirements.txt`,
so this directory carries its own base, patch series, converter, launcher, image and benchmarks. Nothing here
touches `qwen3.8/patches/`.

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
| moe-managed | the routed experts' weights (16.9 GiB of 20.2) in CUDA managed memory, read-mostly: the host keeps a copy, the card holds what fits, and an expert that is read while it is not on the card is paged in. The KV cache can then be larger than what the weights leave free: 500k tokens of context (first token after 246 s, 57-75 tok/s) and the model's 1M (824-827 s, 27-35 tok/s) on a 24 GB card, where ordinary memory ends at 320k. Same tensors and bytes, so the output is bit-identical. See [Long contexts](long-contexts.md) | `HQ_MOE_MANAGED` (0) |
| gdn-null-state-scatter | Backport of the GDN prefill state-write mask from vLLM #63139. Padded rows leave the shared null block intact during CUDA graph capture. With a BF16 GDN state and DFlash2, repeated exclamation marks could otherwise appear after the prompt crosses the drafting window. | - |
| dflash2-drafter | a DFlash drafter on Qwen4: the model hands out the five hidden states the drafter reads (the one-stream attention input of layers 20, 24, 28, 32 and 36, which each layer computes anyway), and `dflash` joins the drafter methods Qwen4 accepts. vLLM's DFlash2 speculator, its candidate selector and its sliding-window cache are used as they are | `MODE=dflash` |
| spec-adapt-k | the number of tokens a step drafts follows how the request's own drafts fared. Per request and draft position it keeps a running estimate of how often that draft is accepted, and drafts the count with the most expected tokens per unit of step time; after three steps that kept every draft it looks one draft further, then two. A request's state starts the same every time, so greedy answers repeat to the last bit as with a fixed count. Every count of the range gets its CUDA graphs: the verify step of 1 + k rows and the MTP head's k passes. It is refused at boot next to `num_speculative_tokens_per_batch_size` and with data parallelism. On the 3090 in `MODE=mtp`: HumanEval problems at 589 tok/s against 386 with two drafts in every step, prose at 230-231 against 233 | `HQ_SPEC_ADAPT` (0; `serve.sh`: `ADAPT`, 0.15 in `MODE=mtp`, 0.065 in `MODE=dflash`) |
| gdn-replay-prefix-cache | fix for gdn-spec-replay: prefix caching in `MODE=mtp` and `MODE=dflash`. The prefix cache's block migration assumed one state block per draft token and did not carry the replay ring, so a migrated request's answer came back corrupted (3 of 12 and 1 of 12 answers flagged in two PR #499 reports). A migration now copies the page with its rings and keeps `num_accepted`, and the Mamba groups cache only prompt blocks when a drafter is active. With `--enable-prefix-caching`: `overlap_check.py` 0 of 12, 0 of 24 and 0 of 16 flagged with cache hits, a 41k-token prompt answers after 0.05 s instead of 5.5 s | none |
| dflash2-draft-fast | the two parts of a DFlash2 draft that only move bytes. The drafter's 16 candidates per draft position come from the LM head's screen (`lm-head-screen`: each row's exact top-k) instead of seven rows through the whole int8 head and a top-k over 7 x 248k logits, and its 20 projections (0.47 GB in bf16) are rounded to int8 when it is loaded, one scale per output row and 128 inputs, and run through `hq_w8a16`. No kernel of the target changes, and the target verifies every draft as before. On the 3090 in `MODE=dflash`, against both off: HumanEval problems at 692 tok/s against 659 and GSM8K at 544 against 525, with the same tokens per step (6.77, and 5.08 against 5.10) and scores (153 and 152 of 164, 196 of 200 in both); 200 prompts of prose, code and Danish (`bench/al3.py`) at 218 tok/s against 210 with 2.10 against 2.11 tokens per step; a step with seven drafts takes 10.0 ms instead of 10.5, and the drafter 0.2 GB less of the card. With both off the answers are those of before to the last bit | `HQ_DFLASH_SCREEN` (1), `HQ_DFLASH_W8` (0; `serve.sh`: 1 in `MODE=dflash`) |
| spec-lookup | a request that repeats an earlier part of its own text (a file sent back with an edit, a quoted passage) drafts that text. Two kernels over the token table find where the text goes on (16 tokens anywhere, or four near the place it had reached after an edit), and where the text and the drafter differ the step's drafts are the drafter's with the text behind them, or the text's once the text was right. Such drafts cost a verify row each, so the scheduler gives a step 24 or 63 draft rows while its requests repeat their text, by how long the runs between two edits have been. A 220-line file sent back: 2,125 tok/s in `MODE=dflash` and 2,024 in `MODE=mtp`, 398 and 639 without ([Copies and edits](spec-lookup.md)) | `HQ_SPEC_LOOKUP` (`serve.sh`: `LOOKUP`, `KCOPY`) |
| spec-lookup-places | the lookup stays with the place a request is copying from. A place followed for 16 tokens is kept over a longer repeat elsewhere and of two equal repeats the nearer one is taken (records that begin alike, lines that recur); right behind an edit, where the last tokens also stand wherever the same edit was made before, the drafter's drafts choose between the two places; and where the drafter writes the edit inside its own slots the text takes over from the slot at which three of its drafts in a row are the text's again. After a break the scheduler weights the rows behind the drafter's own by the request's acceptance, so an answer with an edit at every line's start keeps the drafter's count. 40 JSON records with one field changed: 1,629 tok/s in `MODE=dflash` and 1,487 in `MODE=mtp`, against 1,275 and 1,150 before | `HQ_SPEC_LOOKUP` |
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
