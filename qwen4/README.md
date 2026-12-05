# Qwen4-35B-A3B on one 24 GB SM86 card (RTX 3090)

A separate track from the main series: Qwen4 needs a newer vLLM than the pin in `docker/requirements.txt`, so this
directory carries its own base, patch series, converter, launcher and benchmarks. Nothing here touches `patches/`.

## Results

Measured on a rented RTX 3090 (vast.ai, driver 615, 270 W cap, shared Broadwell host), 2026-12-05:

| workload | result |
|---|---|
| 48 concurrent prose streams, closed loop, 512 tokens, T=0.7 (`MODE=conc`) | **1976 tok/s** sustained (56: 1918, 64: 1934) |
| single stream, no speculation (`MODE=conc`) | 166 tok/s (GPU step 5.51 ms + 0.43 ms sampling) |
| single stream, MTP K=2 (`MODE=mtp`), streamed, greedy | prose 205 tok/s, math 289, code 275 (AL 1.71 / 2.56 / 2.51), TTFT ~80 ms |
| quality, int8 dense + int8 HC + NVFP4 experts | arithmetic QA 65/65, NLL on fixed prose unchanged (2.097-2.101) |

For reference, Strata (llama.cpp fork, UD-IQ4_XS + MTP) reports about 230 tok/s prose and 250 code single-stream
on a 3090.

## Stack

1. vLLM nightly wheel `0.35.0rc1.dev241+g3a3294feb` (vLLM main `3a3294feb`, torch 2.14.0+cu130), transformers 5.25.1.
2. `base/pr71659-vllm.diff`: the `vllm/` part of vLLM PR #71659 (Qwen4 support), `git diff 3a3294feb..90d317c06`.
   It is vendored, so a force-push to the PR cannot change what this applies.
3. `patches/series`: this track's topics, in apply order. Each file starts with its provenance headers (`Kind:`,
   `What:`, `Upstream:`, `Cut-against:`, `Retires-when:`) like the main series.

`install.sh` creates a venv with (1) and runs `apply.sh`, which applies (2) and (3) with `--fuzz 0`, staged, like
`patches/apply.sh`:

    VENV=/opt/venv-qwen4 bash qwen4/install.sh

The topics are commits (`[qwen4] <topic>`) on a vLLM checkout of `90d317c06`. Regenerate a file with
`bash scripts/export-patch.sh <checkout> <commit> qwen4/patches/<topic>.patch`. The prose above the hunks is kept on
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
| prompt-logprobs-chunk | prompt-logprobs logits in chunks of N rows, not 1024 (0.5 GB at a 248k vocab) | `HQ_PROMPT_LOGPROBS_CHUNK` (1024; serve.sh: 128) |
| phase-timing | per-phase step timing, CUDA-event timing (graph replay, or `HQ_PHASE_GPU_FNS`), KV-group log | `HQ_PHASE`, `HQ_PHASE_GPU`, `HQ_KV_GROUP_LOG` |

The kernels target SM86 and gate on it (`get_device_capability() == (8, 6)`); other GPUs keep vLLM's paths. The knobs
are read through `os.environ`, not registered in `envs.py`. Changing one that alters traced code (`HQ_HC_INT8`,
`HQ_GDN_REPLAY`, `HQ_SMALL_LINEAR`) needs a fresh torch.compile cache, or `VLLM_DISABLE_COMPILE_CACHE=1`.

## Checkpoint

From [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) (NVFP4 routed experts, bf16
everything else, about 40 GB with the 19 GB PLE n-gram table):

    python qwen4/scripts/convert_q4.py SRC /models/q4-sm86-v2  --mtp drop  --lm-head int8 --embed nvfp4 --dense int8
    python qwen4/scripts/convert_q4.py SRC /models/q4-sm86-v2m --mtp quant --lm-head int8 --embed nvfp4 --dense int8

Dense linears and the LM head become int8 weight-only (ModelOpt `INT8_PB_WO`, group 128), the embedding NVFP4, and
the routed experts stay NVFP4. `-v2m` keeps the MTP layer, quantized the same way. The PLE n-gram table is written
once to `_shared/` next to the outputs and hard-linked into each. NVFP4 for the dense layers was rejected
(NLL 2.10 to 2.39), and so was int4 (1.67 to 1.94-2.03 on prose).

## Serving

    MODE=conc MODEL=/models/q4-sm86-v2  bash qwen4/serve.sh     # throughput: 64 seqs x 2k, KV 2.2 GB (73k tokens)
    MODE=mtp  MODEL=/models/q4-sm86-v2m bash qwen4/serve.sh     # single stream: MTP K=2, pruned draft head

What the recipe sets, and why:

- `VLLM_KV_CACHE_LAYOUT=BLHNC HQ_GDN_GROUP=2 HQ_ATTN_BLOCK=192`. Default grouping padded every attention, indexer
  and PLE group to an 11 MB block per request: 27 sequences fit instead of 64.
- `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64`. The QSA indexer's 512 MB prefill workspace is not profiled and OOMs next
  to a full KV cache.
- `HQ_HC_INT8=1 HQ_EMBED_HOST=1`. int8 HC weights, and the NVFP4 embedding in pinned host memory.
- `HQ_LM_SCREEN=1`. The LM head reads a 4-bit plane of itself first and rescores only the rows that can reach
  the top K, so sampling is unchanged. It is a 0.5 GB copy of the head and cuts the sampling step on the GPU from
  0.67 to 0.43 ms at one token and 0.71 to 0.52 ms at MTP verify. It needs top_k <= 64 (the checkpoint's default
  is 20) or greedy decoding, and no logprobs, penalties or grammar; other requests get the full head.
- `HQ_PROMPT_LOGPROBS_CHUNK=128`. Prompt logprobs computed 1024 rows of logits at once, 0.5 GB; next to the
  screen that OOMed at 2.2 GB of KV cache and killed the engine.
- `--kv-cache-memory 2200000000` (73k tokens). 2.4 GB does not start; 1.9 GB preempts at 48 streams (1600 tok/s).
- MTP: `HQ_GDN_REPLAY=1` makes K=2 affordable. `HQ_MTP_VOCAB` cuts the draft head from 0.59 ms to a fraction of
  that. Graph capture sizes up to 256 keep short prefills in graphs, which takes TTFT from ~185 ms to ~80 ms.

## Benchmarks

`bench/`, against a running server on port 8000:

- `bench_q4.py --n 1 --out 1024`: single-stream steady decode tok/s (T=0.7 unless `TEMP=0`).
- `sustain2.py 48 75`: closed-loop concurrency, 48 streams, 75 s.
- `al_eval.py 0`: MTP acceptance length and tok/s per category (prose, math, code), from `/metrics`.
- `req_tl.py`: per-request TTFT and decode timeline (streamed).
- `qa_eval.py`, `eval_nll.py`: the quality checks used for every variant.

The vast.ai host has slow phases, where every engine CPU phase runs about 3x slower and single stream drops from
~200 to ~80 tok/s with no code change. It looks like host memory reclaim. Warm the server first (3 consecutive good
runs) and report best-of-N. Compare GPU changes by graph replay time, not tok/s: `HQ_PHASE=400 HQ_PHASE_GPU=1` logs
`HQGPU ... ms/replay`, which ignores the host.

## Tried and rejected

- Expert pruning to 208 or 224 of 256: arithmetic QA 65/65 fell to 37/65, even with diverse calibration.
- DFlash2 drafter (K=7): code and math 290-350 tok/s, prose 130-165. It needs 1+K GDN states per request and loses
  to no-spec at concurrency. MTP K=2 with replay is the better single-stream trade.
- For the single-token MoE: Triton dedup and tl.dot variants, two CUDA rewrites (FMA, mma.sync), and L2 prefetch
  chaining were all slower than `moe-fp4-decode`. At M=3 (MTP verify), Marlin's expert dedup beats it.
- A one-launch hyper-connection kernel (combine, norm, down and up, with a grid-wide ticket): bit-exact but
  15.7 us against 14.3 us for the three kernels.
- int8-activation GEMMs (2% error), NVFP4 or int4 dense weights (see Checkpoint).
