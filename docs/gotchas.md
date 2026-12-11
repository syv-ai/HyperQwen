# Gotchas

Things that each cost us hours, in rough order of pain. Worth skimming before you debug something that looks like a vLLM bug.

[← back to the main README](../README.md)

1. **A benchmark cannot tell you the output is garbage.** The int8-activation
   path served nonsense for an hour of beautiful throughput numbers before a
   perplexity check caught it. Whatever you change, run
   `bench/quality_battery.py` (perplexity + GSM8K against the live server)
   before you believe a tok/s number.
2. **The KV pool is sized by one profiling pass, and that pass measures the
   machine as much as the model.** Two ways it goes wrong, both silent, both
   leaving a server that runs fine and is merely quietly worse for its whole
   life.
   **A dirty GPU.** vLLM profiles free memory once at startup, so if the
   previous process is still releasing VRAM at that moment the pool comes out
   ~40% smaller and stays that way. The systemd units in both mode dirs carry
   an `ExecStartPre` gate that waits for the GPU to actually be free.
   **A cold torch.compile cache.** The profiling forward also runs inductor's
   autotuning, which inflates the peak it measures: batch mode profiles a
   1.96 GiB activation peak instead of 1.09 GiB and comes up with 196k KV
   tokens instead of 224k (`Maximum concurrency ... 1.31x` in the log instead
   of 1.49x). Restart once after the cache is warm (venv: `~/.cache/vllm`,
   Docker: the `qwen-cache` volume). Gotcha 48 has this isolated to the
   byte on the single-user path — 0.92 GiB of peak, 45,000 tokens of context —
   and the reproducibility rule that follows from it.
   The durable fix for both is to stop profiling: pin the pool in bytes with
   `--kv-cache-memory` (`KV_MEM`), which is what the single-user profiles do.
   (The WSL2 notes above pin it the other way round — record the cold-start
   `--kv-cache-memory` recommendation and pass it via `EXTRA_ARGS` — if you
   prefer the extra transient headroom to the extra KV pages.)
3. **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on bare metal, and
   `False` on WSL2.** The DeltaNet prefill kernels allocate transient
   workspace; without expandable segments the allocator fragments and the
   engine OOMs at runtime once `gpu-memory-utilization` goes past ~0.975. It is
   not unconditional, which this entry used to imply: expandable segments need
   CUDA VMM, which WSL2's paravirt driver rejects during capture, so both start
   scripts set `expandable_segments:False` when they detect WSL2.
   **And `False` on bare-metal Linux as well, once TP>1 uses custom
   all-reduce.** Same root, a different consumer: with
   `--tensor-parallel-size 2` and CUDA graphs enabled, graph capture aborts
   with `Cuda error /workspace/csrc/custom_all_reduce.cuh:164 'invalid
   argument'` and the worker dies before the server comes up. Line 164 is the
   `cudaIpcGetMemHandle` in `get_graph_buffer_ipc_meta()`, and an expandable
   (VMM) segment has no IPC handle to export. Reported on 2x RTX 3090 NVLink,
   driver 595.91.07, CUDA 13.2, vLLM 0.28.0
   ([#163](https://github.com/syv-ai/HyperQwen/issues/163)), with the matrix
   that isolates it: `NCCL_P2P_LEVEL=SYS` does not help, `--enforce-eager`
   does (no graphs, no capture), and `expandable_segments:False` does while
   keeping the graphs. The two workarounds that get a server up —
   `--disable-custom-all-reduce` (NCCL carries the collectives) and
   `expandable_segments:False` (custom all-reduce works) — are not equivalent:
   in a controlled A/B on that box, C1 greedy decode is 171.8 tok/s on NCCL
   against 182.8 on custom all-reduce, +6.4%, at an identical 3.32 tokens per
   step, with every concurrency up to C8 improving. So on a multi-card box,
   turn the allocator off before you turn custom all-reduce off. Not yet
   soaked for fragmentation on long contexts, which is the thing
   `expandable_segments:True` was turned on for in the first place.
4. **With MTP enabled, even that isn't enough — single-user mode runs
   `gpu-memory-utilization 0.93`.** The speculative decode path's DeltaNet
   workspace grows beyond what vLLM's startup memory profiling measures, and
   the engine dies mid-request on long generations at 0.95+. It survives short
   benchmarks, which is exactly how it fools you. We soak-tested 0.93 with a
   100k-token prompt plus 6k-token generations at 4 concurrent.
5. **A stale compiled artifact replays a graph built for other shapes, and the
   error never mentions the cache.** Three doors into the same room:
   - **Env vars vLLM does not know about.** Switching `INT8_LAYERS` between runs
     replays a graph expecting the other layer set and dies with `KeyError:
     'input_global_scale'`. Our patch registers the selection env vars with vLLM
     so they become part of the cache key; if you invent your own,
     `VLLM_DISABLE_COMPILE_CACHE=1`.
   - **Shapes baked into the graph.** The compiled graph bakes in e.g. the
     Marlin workspace size, so a new knob that changes it must be registered in
     `envs.py` (`patches/speed-knobs-envs.patch`) or you get `assert_size_stride
     ... expected size 328==82` from a cached artifact.
   - **A second cache vLLM does not control** (vLLM 0.33 and earlier; 0.34 removed the int8 path). The layer-select envs *are* in
     vLLM's compile hash, but `torch_aot_compile` keeps its own; changing
     `VLLM_MARLIN_INT8_INCLUDE_RE` can crash at the first forward with a
     stable-ABI `aten::empty` RuntimeError from a cached inductor artifact. Wipe
     `~/.cache/vllm/torch_compile_cache` when switching layer sets.

   Unrelated to caching but found the same way: `INT8_LAYERS="mlp|linear_attn"`
   (int8 GDN + fp16 attention) crashes even from a clean cache — an inductor
   codegen bug with that mixed set on this torch pin; `mlp` and the full default
   both compile fine.
6. **Random-token benchmarks are meaningless for speculative decoding.** The same
   server does 35, 83 or 151 tok/s on `--dataset-name random` depending on what
   the noise turns into, because acceptance depends entirely on whether the
   drafter can guess it. Use real prompts (`--dataset-name custom`). (This is our
   own measurement, not a description of anyone else's harness — ninfer-3090's
   published cohorts use short real prompts, not random tokens.)
7. **Bigger prefill chunks make things worse.** `--max-num-batched-tokens
   8192` inflates the profiled activation peak, which shrinks the cache pool,
   which caps concurrency. 2048 wins on this card.
8. **`--language-model-only` drops the vision tower cleanly** (no weights
   loaded), and it is the default in all three launchers. `VISION=1` keeps the
   tower for a client that sends images. The tower is **0.858 GiB**, not the
   2.7 GB this entry used to give: `model.visual.*` sums to 0.858 GiB of BF16 in both
   `Qwen3.8-27B-W4A16-AutoRound` and the `-fast` variant, and a runtime A/B
   agrees — model loading reads 15.13 GiB against 14.26 with
   `--language-model-only`, same server, same config, with non-weight overhead
   0.42 against 0.41 GiB either way. Quantization is not the explanation: the
   tower is BF16 in both dirs. Where 2.7 GB came from I could not work out.
   The KV pool came out within 0.4% across that pair (183,673 against 184,438
   tokens at 150k/fp8) — but the profiled activation peak differed by 0.87 GiB
   between those two starts, which is the same run-to-run swing the V2 runner
   shows, so read the pool difference as noise rather than as a measurement of
   what the tower costs.

   On `SPEC=dflash2` that 0.858 GiB is not optional headroom, it is the difference
   between booting and not. Measured here on a 3090 at 250 W, `SPEC=dflash2 VISION=1
   VISION_OFFLOAD=0`, `CTX=fast`: the engine dies in graph capture with
   `torch.OutOfMemoryError: Tried to allocate 960.00 MiB ... 787.50 MiB is free`
   (`spec_decode_attn.py:184`, the split-KV verify `part_o` buffer). The pool there is
   pinned by bytes (`KV_MEM`), so the tower cannot come out of the KV cache — it comes
   out of the ~1.1 GiB transient margin, and it is 0.85 of it. `VISION_OFFLOAD=1` (the
   default) makes the same config come up at the full 69,758-token pool and read images.
   The `SPEC=mtp` path has no such problem: it boots either way, and there the pool is
   profiling-sized, so what the tower costs is buried in the ±0.87 GiB profiling swing
   above (79,271 against 80,055 tokens across the pair — 1%, i.e. noise).

   What `VISION_OFFLOAD=1` does: the tower's weights live in pinned host RAM and each
   module is copied to the GPU for the duration of its own forward
   (`patches/vision-tower-cpu-offload.patch`). Isolated-tower measurement, RTX 3090 at
   PCIe 4.0 x16, one 8192-patch image, median of 10 forwards: resident weights 891.3 ->
   9.0 MiB, peak allocation 1160.5 -> 308.2 MiB, encode 296 -> 333 ms, output bit-exact
   against the resident tower. Note which offload path that is: vLLM's UVA *zero-copy*
   mode saves the same memory and costs 3327 ms, because the GEMMs then re-read operand
   tiles over PCIe inside the inner loop. The patch forces the bulk-copy path and does
   not touch what `--cpu-offload-gb` does elsewhere -- which could not reach the tower
   anyway, since the offloader is only installed in `make_layers()`.

   One precision from re-verifying the premise on a headless 3090, same 250 W:
   with nothing else on the card, `VISION_OFFLOAD=0` *does* boot -- and lands at
   440 MiB free after boot, inside gotcha 35's kill zone (396 MiB free died on a
   concurrent burst where 436 survived). The hard no-boot above needs something
   else holding a share of the card -- the measuring box also ran a desktop
   compositor and a browser, which is the normal state of a 3090 in a
   workstation. Same conclusion from both geometries: a resident tower puts the
   engine at the headroom cliff, the offload puts it at the full margin, and
   that is why the default is on. On the current tree the pool prints 68,605
   tokens (`KV_MEM` has moved since the 69,758 above was measured), identical
   between `VISION=0` and `VISION=1`, and the image round-trip reads a marker
   that exists only in the pixels either way.
9. **`prompt_logprobs` on long prompts OOMs the engine at 0.972 utilization**
    (a 300-token prompt needs ~300 MB of fp32 logits and there is no headroom).
    Run quality checks at 0.93.
10. **Don't chase the DeltaNet kernels.** `bench/tune_gdn.py` microbenchmarks
    the decode kernel across block/warp configs: it already runs at ~85% of the
    3090's memory bandwidth and every variant lands within 3%. The state dtype is the
    lever, not the kernel: a 2-byte state instead of the model's fp32. Batch mode passes
    `--mamba-ssm-cache-dtype float16`. The single-user launchers pass `bfloat16`
    (`qwen_ssm_dtype`, launcher_common.sh), because vLLM's fused CUDA GDN spec-decode
    kernel takes only bf16 or fp32 state and float16 falls back to the Triton path:
    bf16 was 1.2-1.8% faster per DFlash2 step on a 3090 at 1k-64k context, 0.7-1.2% on
    a 4090 and 3-4% on a 5090, with no quality change on the 4090 (#487). A `--dtype
    float16` launch (Turing) keeps float16. (This used to cite a numbered entry that no
    longer exists.)
11. **The draft vocabulary is the single-user ceiling.** A draft head can only
    propose tokens in its id list; a miss is a certain rejection that also ends
    the chain. Count the list over the model's *own* outputs (`drafter/gen_data.py`,
    then the frequency step in `prepare/build_draft_vocab.py`), not over web text —
    92% vs 97.5% coverage was the difference between 98 and 109 tok/s greedy.
    Coverage saturates around 40k rows; the model only ever emits ~54k distinct
    tokens.
12. **FlashAttention-2 does not split KV for multi-query decode.** With k
    speculative tokens the verify step has k+1 queries per request and FA2's
    varlen path then runs one thread block per (request, head): 24 blocks on 82
    SMs, 57 µs per layer at 1.5k context and 1.3 ms at 16k. vLLM's Triton
    unified attention has the same restriction (`max_seqlen_q > 1` → 2-D
    kernel). `patches/spec-decode-attn.patch` (`VLLM_SPEC_DECODE_ATTN=1`, bf16
    KV only) is a 180-line Triton fix. Watch its query cap: the kernel used to
    handle at most `BLOCK_M / (heads per kv head)` = 10 query tokens and fall
    back silently past that, which doubled the step at 25k context the moment
    the verify block grew to 16. It now tiles the query rows instead. And
    watch the pool size: until #91 the kernel multiplied the block id by the
    cache stride in int32, so a pool of more than about 2,383 blocks (bf16,
    block 880) was silently reading the wrong memory for any request placed
    above that id (issue #86, a 64 GB card; a 24 GB card never gets there).
    The one `blk.to(tl.int64)` cast fixes it, `bench/test_spec_decode_bigpool.py`
    forces the shape on any card. The int8 prefill kernel carries the same
    pattern; its cast and test are pending in #109.
13. **Greedy is not deterministic across drafter configs.** The target rounds
    differently when it verifies 5 tokens vs 1, so a different drafter changes
    the generated text at near-ties and the 8-prompt acceptance numbers move
    ±3%. Repeat before trusting a small difference; `drafter/README.md` has an
    offline chain simulator that removes the noise.
14. **vLLM picks the speculative method from the model *path*.** `"dflash" in
    model_path` switches `method` to dflash — for the *target* too, since MTP
    uses the target path as its draft model. A checkout under a directory with
    "dflash" in its name turns `SPEC=mtp` into a crash in `EAGLEConfig`
    (`'Qwen3_5Config' object has no attribute 'vocab_size'`). Name your
    directories accordingly.
15. **The V2 model runner (`SPEC=dflash2`) does not count its CUDA graphs when
    sizing the KV pool** (~1.2 GiB on top of whatever `--gpu-memory-utilization`
    you asked for), the hybrid allocator sizes KV groups by the smallest layer
    bucket, and the profiled activation peak varies by ~1 GiB between starts of
    the *same* config — three ways to get a server that either wastes a quarter
    of its pool or dies mid-request. `patches/hybrid-kv-groups-v2-cudagraph.patch`
    fixes the first two; for the third, pin the pool in bytes
    (`--kv-cache-memory`, what `KV_MEM` does) instead of tuning utilization. That
    runner also answered `thinking_token_budget` with 400 (on vLLM 0.30 it enforces the budget instead), and the first request
    after a cold start JIT-compiles four Triton kernels (~5 s once; cached in
    `~/.triton`).
16. **`INT8_LAYERS=.` needs a `GPU_UTIL` below 0.28's 0.972.** On 0.31 it runs at batch's default 0.94, where
    the worst prefill step (64 new prompts in one step) clears by 134-176 MiB on a native 3090; do not raise it. Quantizing the activations of every linear
    layer (rather than just the MLP) is worth ~11% throughput — 1,042 vs 942 tok/s at 64
    concurrent — but the extra per-layer scratch no longer fits batch mode's 0.972: the
    engine dies with `torch.OutOfMemoryError` inside `chunk_fwd_o` once ~17 requests are
    resident, which reads as every request returning 500 while `/health` still answers.
17. **A Triton kernel's scratch buffers may not grow after CUDA graph capture.** The
    split-KV verify attention sizes its partial buffers from the longest query block it has
    been asked for. Once the block got longer than the drafter's — and once a small prefill
    chunk could land on the same kernel — that "longest so far" changed mid-run, the buffers
    were reallocated, and the captured decode graph went on reading the freed ones:
    `CUDA error: an illegal memory access was encountered`, a few hundred tokens into the
    first request. `VLLM_SPEC_DECODE_ATTN_QMAX` (set by `single-user/start_qwen.sh` from
    `DFLASH_TOKENS`) fixes the size at startup instead.
18. **Async scheduling pins the number of speculative tokens.** vLLM only feeds draft token
    ids — and therefore the *count* the worker wants verified — back to the scheduler on the
    synchronous path (`EngineCore.post_step`). With async scheduling on, every decode step is
    padded to `num_speculative_tokens` and a worker asking for fewer is ignored, silently.
    Adaptive block length (`LOOKUP=1` with `DFLASH_TOKENS > 7`) needs `ASYNC_SCHED=0`; at
    batch 1 that costs under 1%.
    Still true on 0.29.0, and worth knowing *why*, because 0.29 looks like it
    handles this for you and does not: `VllmConfig` disables async scheduling
    automatically for speculative methods outside an allowlist, but that
    allowlist is `EagleModelTypes`, and `DFlashModelTypes` is inside it
    (`config/speculative.py:69` on 0.29.0, `:67` on 0.28.0). So dflash keeps async scheduling on unless
    something turns it off, and the launcher is that something.
19. **`--async-scheduling` is already the default in 0.28.0 and 0.29.0.** The flag exists and passing it
    changes nothing; `--no-async-scheduling` is what turns it off. Two hours of "the adaptive
    block isn't working" was this.
20. **The DFlash draft pass is a captured CUDA graph, so its Python runs once.**
    `DFlashSpeculator._generate_draft` — everything the speculator does per step, including
    the lookup — is replayed from a graph. The Triton kernels inside it do run every step and
    do read live buffers, so the lookup itself works; but host-side Python in there executes
    at *capture* time only. A counter, a pinned copy of a flag, a decision computed there is
    frozen at whatever the warm-up produced, silently. Anything the host must see per step
    belongs in a method the model runner calls per step (`next_num_draft_tokens`), reading
    device tensors the replayed kernels wrote. Three separate "the trigger doesn't fire"
    debugging rounds were this.
21. **`torch.cuda.is_current_stream_capturing()` is not a usable guard on this path.** It
    reads True inside the captured draft pass — which is correct, and exactly why a guard
    written as `if not is_current_stream_capturing():` silently disables the code it guards
    for the entire run, not just during warm-up.
22. **rsync preserves mtimes, and Python trusts mtimes.** Copying a source file into
    `site-packages` with `rsync -a` can leave the `.pyc` newer than the `.py`, in which case
    the interpreter keeps running the old bytecode and every measurement lands on the
    previous revision. Delete `__pycache__` after installing patched files.
23. **A shorter draft block than `num_speculative_tokens` loses the decode CUDA graphs.**
    The V2 runner captures uniform-decode graphs at `decode_query_len = num_speculative_tokens
    + 1` and dispatch requires an exact match, so scheduling the drafter's 8-token block on a
    16-token server matches nothing and the step runs piecewise: 27.9 ms against 25.9 ms for
    the same work, on every short step. `cudagraph_utils.py` already knows how to capture
    several decode lengths (it does it for dynamic speculative decoding); the lookup patch
    adds the drafter's block to that list. Costs 1.8 GiB of graphs instead of 1.45.
24. **A verify block costs step time in steps, not smoothly, and the two stairs are at 16
    and 21 query tokens.** Measured on a copy at 25k context: 39.5 ms per step at 16 query
    tokens (`DFLASH_TOKENS=15`), 47.8 at 19, 47.2 at 21 — a jump between 16 and 19 and then
    flat. The first stair is the target's W4A16 GEMMs: GPTQ-Marlin tiles the M dimension in
    16 rows (`m_block_size = 16 * thread_m_blocks`, `thread_m_blocks = div_ceil(prob_m,
    16)`), so a 17th query token buys a second M block in all 64 layers and the tokens up to
    32 are then free. The second is the verify attention: `SpecDecodeAttention._plan`
    (patches/spec-decode-attn.patch) puts `q_len * G` rows in a 128-row tile, so with this
    model's `G = 24/4 = 6` one tile holds `128 // 6 = 21` query tokens and a 22nd re-reads
    the request's whole KV segment (250/583/1132 us per layer at 8/16/32).
    So there are exactly two sensible block lengths — 16 query tokens, the last one on the
    bottom stair, and 21, the most tokens obtainable for the price of the second. 31 pays
    both stairs and was never worth measuring; two attempts to start it died on memory
    first.
25. **A verify block that outgrows its CUDA-graph reservation OOMs at run time, not at
    startup.** `--kv-cache-memory` pins the pool, so `VLLM_V2_CUDAGRAPH_MEM_MIB` no longer
    sizes it — it only reserves headroom, and if it under-reserves, the server starts, logs a
    healthy pool, and then dies on the first prefill with 50 MiB left. Graph memory grows
    with the block: measured 1.82 GiB at `DFLASH_TOKENS=15`, 2.12 at 18, 2.27 at 20 (the
    capture list length barely matters — 2.21 GiB at 20 with `CG` cut from 63 to 42). Budget
    a request as `64 KiB * context + 102 MiB * (DFLASH_TOKENS + 2)`, the second term being
    the aligned recurrent-state pages, and take the extra graph memory out of the pool.
26. **The draft model is not redundant during a copy, even when the lookup overwrites every
    token it proposed.** It looks like free money: on a step the lookup controller selected,
    a qualifying match is long enough to take the head of the block too, so all seven of the
    drafter's tokens are replaced before anything is verified — skip its forward and save
    ~3 ms of a 39 ms step. Measured, that trade loses: 15.21 tokens per step becomes 13.79
    for a 5% cheaper step, a net 6% down. The drafter is covering the positions *past the
    end of the match*, which is exactly where a copy lands when the text it is reproducing
    diverges. Restricting the skip to steps where the match reaches the end of the block
    recovers the acceptance but only two runs in three — the flag it keys on is one step
    stale, and a stricter condition is more sensitive to that. Both variants are gone; this
    entry is here so the idea does not look untried.
27. **Any controller state that outlives one step has to be per-request, or batch > 1 stops
    being reproducible.** The lookup's block-length decision is batch-wide by design — a long
    block costs step time on every request in the batch — and taking it from the current
    step's flags is fine, because those are a function of the requests present. Holding it
    across steps is not: `VLLM_DFLASH2_LOOKUP_STICKY` keeps the long block on through steps
    where the flags say no, so with several requests in flight the block length a copying
    request gets depends on when the *others* arrived, and the block is one chunk through the
    recurrent layers, so that changes its greedy text. `bench/labd_soak.py` caught a verbatim
    copy coming out differently in two rounds of an identical four-way batch, and OK in three
    of three with the hold off. It is now applied only with one request in flight. The proper
    fix is per-request draft counts, which `get_uniform_token_count` in
    `gpu/cudagraph_utils.py` will not dispatch a graph for — a ragged batch runs piecewise
    and costs 8%, more than the hold is worth.
28. **Halving the KV element size can *cost* memory on a hybrid model with a draft model.**
    `unify_kv_cache_spec_page_size` equalizes page sizes by scaling a layer's block size up by
    the integer ratio `max_page / own_page`, and pads the *page* instead when that ratio is not
    an integer. Sliding-window layers are born at the backend's smallest kernel block — 16 —
    precisely because the code picking it assumes unify will scale it up
    (`_largest_kernel_block_within` in `model_executor/layers/attention/attention.py`: "the
    smallest block is fine — `unify` scales it up by an integer ratio"). When the ratio is not
    an integer that assumption fails silently and every block of that layer pays a whole
    primary page. Divisibility here holds at bf16 only by coincidence — the target's 4 KV heads
    × 256 and the DFlash2 drafter's 8 × 128 both come to 4096 B per token per layer — and
    `int8_per_token_head` breaks it by adding one fp32 scale *per head* (2080 vs 2112 B/token;
    2112 = 2⁶·3·11 shares no factor with the primary page). The drafter's 5 layers then took
    `cdiv(2047 + 4096, 16) + 1 = 385` blocks of 1.71 MiB at 1.88% utilisation — a constant
    5.155 GiB, 75.6% of the per-request budget. Measured: int8 needed **6.82 GiB to serve
    32,768 tokens** where bf16 serves 69,758 in 5.2 GiB, i.e. 2.4× worse from halving the
    dtype. `patches/hybrid-sw-block-promote.patch` rounds such a layer's block *up* instead
    (16 → 864), which turns that into 138,696 tokens. The tell in a log is an "estimated
    maximum model length" that is a small multiple of 16.
29. **The aligned recurrent-state pages scale with the verify block, not with the slot count.**
    Not per request slot, which is the natural guess and is wrong. Measured by asking for an impossible
    `max_model_len` and fitting the two numbers vLLM prints: the fixed term is 0.88 GiB at
    `DFLASH_TOKENS=7` and 1.66 GiB at 15 — the ratio 0.53 is exactly 9/17, i.e. `(k+2)` — while
    `MAX_SEQS` 1 against 8 moves it by about **8 MiB in total**. So dropping to one slot for a
    genuinely single-user server buys no context at all, and `MAX_SEQS=4` at a long block is
    about CUDA graph memory, not state pages.

    That is about the SIZE of the pool. It says nothing about how much of the pool a
    *running* request takes, and there the per-request model is right — it is the same
    page, and the two arrive at it independently (0.88 GiB fitted here, ~0.82 GiB from
    the live occupancy below). Measured live at `CTX=fast` (`bench/conc_ladder.py`, and the ramp in the
    issue-25 notes): one resident `dflash2` request with an empty context occupies
    **15.8%** of the 69,758-token pool, so six or seven fit and the next one is
    **preempted**; with 4k-token prompts it is 19.8% and five fit, with 16k-token
    prompts two. One MTP request takes 8.2% of its
    86,727, so eight fit. Both numbers are the k+1 recurrent-state slots, which is why
    they are in the ratio 8:5. The two facts together are the whole of the concurrency
    story for this mode: extra seats do not cost you pool, and they do not buy you
    residents either.
30. **Asking for an impossible `max_model_len` is the cheapest way to read the memory model.**
    vLLM prints "X GiB KV cache is needed ... available Y GiB ... estimated maximum model
    length is Z" and dies in ~90 s, before torch.compile finishes and long before graph
    capture. Two such points give slope and intercept for `needed(context)`, and the slope
    comes out at exactly `16 × 4 × 256 × 2 × 2 = 65,536` B/token for bf16 — so the fit can be
    checked against arithmetic rather than trusted. Beware that `estimate_max_model_len` is a
    binary search over `max_memory_usage_bytes`, which rounds up to whole blocks, so the
    estimate is quantised by the block size: at an 864-token block the granularity is coarse
    and a two-point inversion at small lengths is unreliable.
31. **`KV_MEM` assumes the card is headless, and the failure lands long after
    startup looks fine.** The single-user pool is pinned in bytes rather than sized
    from `GPU_UTIL` (gotcha 29 and the comment in `single-user/start_qwen.sh` say
    why), and 5.2 GiB is what fits when nothing else is on the GPU. With a desktop
    session on the same card — Xorg plus a compositor plus a browser is easily
    ~1.3 GiB — the server still starts, still captures its graphs, still reports a
    pool, and then dies later on a real request when the spec-decode `part_o`
    buffer cannot get its ~1.5 GiB (`spec_decode_attn.py`). Nothing at startup
    warns you. On a card you also render on, drop `KV_MEM` by at least what the
    desktop is holding (`nvidia-smi` before you start the server): `KV_MEM=4000000000`
    was enough for the reporter of
    [#12](https://github.com/syv-ai/HyperQwen/pull/12). Setting `KV_MEM=`
    empty falls back to `GPU_UTIL`, which profiles the actual free memory instead.
32. **A model dir with no `tokenizer.json` is not an error to transformers — it is an
    empty vocabulary, and vLLM reports it as a reasoning-parser problem.**
    `AutoTokenizer.from_pretrained` on a dir that has `config.json` but no tokenizer
    files returns a `Qwen2Tokenizer` with `vocab_size == 1` that encodes *everything*
    to `[]` — `tok.encode("hello world")` is `[]`, not an exception. Nothing complains
    until `VllmConfig.__post_init__` asks the qwen3 reasoning parser for `<think>`,
    gets `[]` back, and raises

    ```
    ReasoningConfig: failed to tokenize reasoning strings:
    reasoning_start_str='', reasoning_end_str=''.
    ```

    which names neither the tokenizer nor the directory, and prints the strings as
    empty because they are the *unset* config fields, not the ones the parser supplied.
    Reported as [#15](https://github.com/syv-ai/HyperQwen/issues/15), where it
    looked like a `SPEC=dflash2` bug: it reproduces with no speculative config at all,
    and the reason only the single-user modes failed is that they serve
    `models/Qwen3.8-27B-W4A16-AutoRound-fast` while batch mode serves the base dir.
    `verify.sh` now encodes `<think>` against every dir we pass to `--model` instead of
    only checking that the dir exists, and `docker/prepare.sh` counts `tokenizer.json`
    as part of a complete download.
33. **Bug B needs a prefix-cache HIT, and then fires at one prompt length in every
    128. It is not dflash2-only.**
    Under `CTX=huge` with a CAPTURED (FULL) verify step, a request that hits the
    prefix cache and whose prompt length lands on one particular residue mod 128
    collapses: `SPEC=dflash2 DFLASH_TOKENS=7` gives 1.97 tok/step and degenerate
    repetition (`4/3595` characters verbatim, one 40-char block ×79), `SPEC=mtp`
    stops dead and returns `""` or `"#"` with `finish_reason=stop`. Every other
    residue is 794/794 verbatim.

    **The location is deterministic; the damage is not.** Repeats are bit-identical
    on one server, but the same `mtp` residue has now produced three different
    outputs on three geometries: an empty answer, a one-character answer, and — on a
    box running `MAX_LEN=240000` with a tool parser attached — 400 tokens of fluent
    Danish that open with a malformed `<think>` under `enable_thinking=false` and
    invent a translation task, `2/1146` verbatim at 3.38 tok/step
    ([#25](https://github.com/syv-ai/HyperQwen/issues/25), mjungnickel18).
    So do not test for a symptom. The only property all three share is that the copy
    did not come back, which is what `bench/verbatim.py` scores and what both sweeps
    now judge on.

    Two conditions, and it took two people to see both. The **hit** is necessary:
    a fresh server, one request, no warm-up, never collapses at any length
    ([#13](https://github.com/syv-ai/HyperQwen/pull/13), mjungnickel18) —
    which is also why `PREFIX_CACHE=0` always looked clean on vLLM 0.27.1, where it meant
    no caching, as it does again at HEAD. The **residue** decides whether a hit
    corrupts, and it is a clean function of the draft count:

    | config | k | verify block L=k+1 | attention block | broken R | free slots 128-R |
    |---|---|---|---|---|---|
    | `dflash2`, `DFLASH_TOKENS=7` | 7 | 8 | 2176 (=17x128) | 124 | 4 |
    | `dflash2`, `DFLASH_TOKENS=5` | 5 | 6 | **2176** | **122** | 6 |
    | `dflash2`, `DFLASH_TOKENS=3` | 3 | 4 | 2048 (=16x128) | 120 | 8 |
    | `mtp`, `DRAFT_TOKENS=3` | 3 | 4 | 2048 | 120 | 8 |

    **R = 117 + k**, equivalently the final 128-token tile has exactly `11 - k`
    free slots, equivalently `L + free = 12` in every configuration measured.
    Fitted on three values of k across two speculators, so treat the constant as a
    fit rather than a derivation — but note what it implies: the step reserves or
    touches a **fixed 12 slots regardless of the verify block length**, which is
    the most specific lead this bug has produced.

    The `DFLASH_TOKENS=5` row is the one that matters for method. Same attention
    block as `DFLASH_TOKENS=7` (2176), different broken residue (122 against 124),
    which rules out the attention block size. An earlier version of this entry
    claimed R tracked the verify block on three points where the two co-varied;
    that was retracted as unevidenced, and then confirmed by running the
    configuration that separates them.

    Confirmed periodic in every case: 24,956 / 25,084 / 25,212 / 25,340 at k=7,
    25,082 / 25,210 / 25,338 at k=5, 25,080 / 25,208 / 25,336 at k=3. Hold the document
    byte-identical and pad the *instruction* by one token and a broken length goes
    clean, so it is the token count rather than the corpus. What is established: `mtp` and
    `dflash2` at the same draft count break at the same residue, so the drafter is
    not implicated and the shared multi-query verify against a partially-hit
    prefix is.

    Mitigation, as it stands at HEAD: `CTX=huge PREFIX_CACHE=1` forces
    `cudagraph_mode=PIECEWISE` for `SPEC=mtp`, which is clean at every residue and
    costs nothing measurable — `SPEC=mtp` over 8k/16k/32k/50k is 87.8/86.1/70.4/63.5
    tok/s captured against 93.5/83.8/70.3/59.6 piecewise. This repo previously scoped
    that workaround to `dflash2` on the theory that MTP's short verify step captures
    correctly; it does not, and `SPEC=mtp CTX=huge` shipped with the bug. Unset
    `PREFIX_CACHE` means 1, so unset gets the pin too. A sweep of all 128 residues at
    an 86% prefix-cache hit rate on vLLM 0.31 found 0 broken (2026-10-17), but it
    measured the path unset ran before the launcher passed the flag both ways (vLLM's
    default `FULL_AND_PIECEWISE` and caching, without the launcher's safeguards). It
    does not lift the pin on `PREFIX_CACHE=1`. The pinned path itself, `CTX=huge
    SPEC=mtp` with `PREFIX_CACHE` unset at HEAD, swept 0 of 128 broken on 0.31 too.

    `dflash2` has since got FULL capture back (`a75ee4b` fixed its residue, and
    `b356e31` swept **all 128** residues under FULL with 0 broken), so the two
    speculators are no longer on the same default. `mtp` with `PREFIX_CACHE=1` keeps
    PIECEWISE as a correctness constraint until residue 4 comes back verbatim under a
    full sweep of that path, not until a particular symptom stops appearing.

    A third trap, learned the hard way on `DFLASH_TOKENS=15`: `bench/bugb_sweep.py`
    used to report the RAW prompt length, not the chat-templated one the engine
    actually sees (+12 tokens for the Qwen3 wrapper). That offset is why the rule
    first read as `R = 117 + k` and then as a mysterious constant 12; both were the
    same relation seen through a harness bug. It also made a k=15 sweep look
    structureless until the offset was applied, at which point the lowest-acceptance
    row sat exactly on `== L`. The script now templates before counting.

    Do not judge a row by its failure signature, and that includes `repeats`. An
    earlier version of this entry said "only `repeats` tells you whether it actually
    collapsed"; two of the three shapes above repeat nothing, and a rule that
    demanded repetition is what filed the `mtp` break as "diverged, probably fine"
    through several full sweeps. Both sweeps now score **coverage** — the fraction of
    the answer's 40-character windows that occur in the source — against the median
    of the other lengths in the same run (`bench/verbatim.py`, which self-tests
    against all three shapes: `venv/bin/python bench/verbatim.py`). Coverage rather
    than the old longest-prefix column because a prefix match reports `38/791` for a
    single wrong character at offset 38 no matter how good the rest is; the prefix
    and repeat counts are still printed, but nothing is decided on them.

    Two traps for anyone measuring this. Sweep prompt length in steps of **1
    token** — at a coarse grid one broken sample below and one above reads as a
    cliff, which is how it was first diagnosed. And send each length to a **fresh
    server**, or request N inherits request N-1's blocks and you measure history
    instead of length; `bench/labd_bench.py` sends two warm-ups on `doc[:4000]`,
    which arms the trigger for everything after it. `bench/bugb_sweep.py` prints
    the `mod 128` column for this.

    And do not sample residues. With one broken length in 128, five distinct samples
    miss it `C(127,5)/C(128,5)` = 123/128 = **96%** of the time — this repo once
    wrote 82% there, which is the figure for six broken residues, and hung a
    "5 of 5 clean" claim on it. `bench/residue_sweep.py` walks all 128 by stepping
    the pad one token at a time, which covers each residue exactly once.
34. **The decode-graph budget is sized for 64 query tokens, and `MAX_SEQS` multiplies
    into it.** `CG = MAX_SEQS x (k+1)` is what the V2 runner captures, and
    `VLLM_V2_CUDAGRAPH_MEM_MIB` is reserved for what the shipped defaults produce —
    8x8 at `DFLASH_TOKENS=7`, 4x16 at 15, i.e. 64 either way. Ask for
    `DFLASH_TOKENS=15 MAX_SEQS=8` and it becomes 128: the server boots, captures its
    graphs, answers `/health`, and then dies on the first concurrent batch with
    `torch.OutOfMemoryError` inside the engine — `EngineDeadError`, every request 500,
    `/health` still 200. Same shape as gotcha 15 and as
    [#18](https://github.com/syv-ai/HyperQwen/issues/18): a memory bill that
    the startup profile does not see. `single-user/start_qwen.sh` now caps the derived
    `CG` at 64, which leaves every shipped default untouched and makes the oversized
    batches run piecewise instead of not at all. Set `CG` explicitly to override, and
    raise `VLLM_V2_CUDAGRAPH_MEM_MIB` with it.
35. **The engine needs non-KV headroom for its first real batch, `MAX_SEQS` and
    `KV_MEM` are two doors into the same shortfall — and on WSL2 the failure is
    silent.** First seen as a seat-count death: `MAX_SEQS > 12` at `CTX=huge` kills
    the engine and the graphs are innocent — same visible failure as gotcha 34
    (boots, captures, `/health` 200, dies on the first prompt with
    `torch.OutOfMemoryError`), different bill. `CG` is pinned at its 64 cap in every
    one of the runs below, so the memory is going to allocations that scale with
    `max_num_seqs` itself, not with the captured batch. Free VRAM after boot on one
    24 GiB 3090, `SPEC=dflash2 CTX=huge PREFIX_CACHE=1` k=7, then a single ~3.7k-token
    prompt:

    | `MAX_SEQS` | free after boot | one ~3.7k prompt |
    |---|---|---|
    | 8 | 596 MiB | ok |
    | 10 | 456 MiB | ok |
    | 12 | 416 MiB | ok |
    | **16** | **356 MiB** | **dead** |

    The allocator says it plainly: `expandable_segments: memory mapping failed with OOM
    on device 0 while trying to map 20971520 bytes (free: 20578304, total:
    25272516608)` — 20 MB wanted against 20 MB left, on a card with 24 GB. It needs no
    concurrency at all: `num_running_reqs=1`, `step_counter=0`, `kv_cache_usage=0.18`.
    Reproduced twice with byte-identical counters.

    The seat count is only one door into that shortfall.
    [@mjungnickel18 named the real subject](https://github.com/syv-ai/HyperQwen/issues/25#issuecomment-5392694387)
    — *how much non-KV headroom does the engine need*, with `MAX_SEQS` and `KV_MEM` as
    two doors into the same room — after a `KV_MEM` pin on his box produced a failure
    this table does not contain (below). The same room walked through the `KV_MEM`
    door, seats pinned at 8, salted prompts, best of 3, prefill tok/s from TTFT:

    | `KV_MEM` | free after boot | 4k / 16k prefill | 8×16k concurrent | outcome |
    |---|---|---|---|---|
    | 5,261,334,938 (stock) | 576 MiB | 1,156 / 1,107 | ok — free bottoms at 110 MiB | ok |
    | 5,414,427,034 | 436 MiB | 1,159 / 1,100 | ok — free bottoms at **8 MiB** | ok |
    | 5,466,855,834 | **396 MiB** | 1,155 / 1,099 — full speed | **dead in 34 s, every request 500** | dead, twice |

    Same fingerprint at the bottom: the identical four failed 20,971,520-byte mappings
    with byte-identical free counters across both repeats, ending in
    `torch.OutOfMemoryError: Tried to allocate 24.00 MiB ... 37.62 MiB is free`. Two
    refinements the second ladder forces. The transient working set is *elastic*: it
    takes ~380 MiB when the room exists (watch `memory.free` during a prefill: 576 →
    194 MiB at stock) but squeezes without measurable cost — at 436 MiB free the 8-way
    cell ran at full throughput with 8 MiB left. What is rigid is the first real
    batch's allocation bill, sized by `max_num_seqs` and by how many requests actually
    run: 16 seats died on a single prompt, while 8 seats at 396 MiB prefilled 16k
    single-stream at full speed and died the moment eight ran at once. No
    configuration anywhere on either ladder was ever merely *slow*.

    That last sentence is the platform note, and it is the part that cost a week of
    cross-box debugging in [#25](https://github.com/syv-ai/HyperQwen/issues/25):
    on bare-metal Linux this failure has exactly two states, full speed or a loud named
    `torch.OutOfMemoryError`. Under WSL2 the WDDM driver backs the failed mapping with
    host memory instead, so the same exhaustion produces **no error at all** — just
    prefill at a fifth of the rate (232 tok/s at 4k against ~1,000 healthy, measured by
    @mjungnickel18 under a `KV_MEM` pin that left ~630 MiB free). A WSL user who raises
    `KV_MEM` gets the context they asked for, no warning, and 5–10× the TTFT, with
    nothing in the logs and no `nvidia-smi` number that flags it. The two boxes in
    [#25](https://github.com/syv-ai/HyperQwen/issues/25) make it concrete: the
    same pin (`KV_MEM=6871947673` at `CTX=fast`, `MAX_SEQS=2`; the boxes produce
    byte-identical pool geometry, 81,368 tokens at the fixed sibling pin) read
    ~630 MiB free after boot on WSL and served — slowly — for four days, while on bare
    metal it boots with 98 MiB free and the first prompt kills the engine. WSL's free-after-boot overstates the Linux number by roughly whatever WDDM
    is host-backing, so a headroom rule of thumb tuned on one platform does not
    transfer to the other in either direction. The detector is the one that found it: a
    prompt-length ladder against a known-good rate. On WSL, ladder any `KV_MEM` above
    stock before trusting it; the launcher now prints a warning when the pin exceeds
    the profile default. A cheaper live check, from a second WSL2 box in
    [#61](https://github.com/syv-ai/HyperQwen/issues/61): `nvidia-smi dmon`
    while it generates. Healthy decode on a 24 GB card is high SM occupancy *and*
    high power draw; host-backed memory shows as **SM near 100% at only 100-200 W**,
    because the SMs are stalled on PCIe rather than doing work. That reporter's rule
    of thumb — keep ~2 GB of VRAM free by lowering `GPU_UTIL`, and do not chase the
    context back with `MAX_LEN`, since the pool is sized by `GPU_UTIL` — matches the
    two boxes above.

    The launcher warns above 12 seats rather than clamping, because unlike `CG` this is
    a VRAM budget rather than a shape: a card bigger than 24 GiB has room where this
    one does not. Seats and pool trade against each other — if you want seats, buy them
    with a lower `KV_MEM`; if you want context, the ladder above is the price list, and
    on this card the floor at 8 seats sits between 396 and 436 MiB of free headroom.
    The shipped `CTX=huge` default is `MAX_SEQS=2`, so nothing here is reachable
    without an override.

    Worth reading next to the concurrency section of the README: seats above the
    residency were already useless (they queue, then preempt). Past 12 at `CTX=huge`
    they stop being useless and become fatal.
36. **Tool calling / structured output under a speculator killed requests at the
    grammar's end** ([#31](https://github.com/syv-ai/HyperQwen/issues/31),
    fixed by `patches/xgrammar-spec-terminated.patch`). A speculative verify window
    can legally accept tokens past the point where the xgrammar matcher terminates —
    the newline after a closing `</tool_call>` tag, the stop token itself, anything
    after it under `ignore_eos`. The v0.28.0 base treats both arrivals as failure, the
    scheduler logs `Unexpected: grammar rejected tokens ... Terminating request`,
    and the client gets an HTTP error for a request whose output was completely
    valid. The longer the verify block, the more reliably the window covers the
    tokens around the stop, which is why `DFLASH_TOKENS=15` + `--tool-call-parser`
    surfaced it first. Reproduced on the shipped config with a `json_schema` +
    `ignore_eos` request — `grammar rejected tokens [16, 22, 198, 92, 248046, 198]`,
    where 92 is the brace that completes the JSON, 248046 the stop token that
    terminates the matcher, and the trailing newline killed the request. The patch
    backports upstream's current semantics: tokens after termination are ignored,
    real mid-grammar rejections still fail loudly.

    Two log signatures to keep apart, because they look alike. The fatal one is the
    `grammar rejected tokens` line above — gone with the patch. The non-fatal one is
    a burst of `Failed to advance FSM for request ... Please file an issue.` with
    **no** `Terminating request` after it: that is the bitmask builder advancing
    draft tokens past a reasoning end that landed mid-window, a rejection the code
    explicitly tolerates. It is noise, the request completes normally, and it
    predates (and survives) this fix.
37. **sm80 (GA100) Marlin repack can Xid-31 the whole card under memory
    pressure — and the kernel in the traceback is innocent.** Community
    finding, [@ahnguyen17 in #27](https://github.com/syv-ai/HyperQwen/issues/27#issuecomment-5397500895),
    on a CMP 170HX 40 GB: with ~27 GB resident, `gptq_marlin_repack`'s GB-scale
    int64 intermediates (k×n int64 ≈ 1.4 GB per 27B layer, several live at
    once) churn sm80 VMM mappings until an unrelated, trivially correct
    elementwise kernel takes an async write fault — the faulting frame drifts
    between runs, the Xid 31 wedges the card until reboot, and
    `compute-sanitizer` is clean on sm86 with identical inputs. Their
    workaround, serving in production since: compute the repack on CPU
    (bit-exact, ~3 min extra boot) —
    [`sm80-int8-repack-cpu-fallback.patch`](https://github.com/ahnguyen17/cmp-170hx-vllm)
    — with `expandable_segments` kept **off**, which on that card is an
    independent Xid-31 trigger. Not shipped here (no sm80 to regression-test
    against); recorded so the next GA100/A100 report starts from the answer
    instead of from five reboots.
    **On a GA100 mining card such as the CMP 170HX, set `VLLM_MARLIN_REPACK_STAGED=1`**
    (opt-in since 2026-09-28). `marlin-repack-staged-sm80` stages the repack's
    per-layer transients through one grow-only GPU buffer; on the 170HX that took the
    repack window from the CPU fallback's 403.7 s to 44.9 s, bit-exact (the patch
    header has the A/B). It is off by default everywhere because on a real A100 40 GB,
    against the stock GPU repack, it saves 0.85 s of load and holds 1.19 GiB of pool.
38. **The OffloadingConnector's CPU tier can be silently useless: uniform
    blocks meet asymmetric chunk sizes, and one request evicts everything
    (issue #33).** The tier allocates equal-size blocks sized for the LARGEST
    group's offload chunk. Under KVarN the drafter's sliding-window group
    carries 128-token chunks against the 2,176-token maximum, so every SW
    crumb occupies a full ~14.6 MiB block — a single 23k-token request eats
    ~264 of a 4 GiB tier's 293 blocks and LRU-evicts every previous
    document. Stores succeed, `complete_store` succeeds, and every
    cross-request lookup is a MISS: 41 GB written, 0 bytes ever read back,
    with nothing in the logs. On bf16 KV the SW group happens to share the
    large per-token size (gotcha 28's 4096-B coincidence), the geometry
    stays uniform, and the same connector uplifts at PCIe speed — the KV
    dtype was never the mechanism, the chunk geometry it induces was. Since
    `offload-dflash-eagle-groups.patch` the config builder warns at boot
    with the waste factor and the `cpu_bytes_to_use` multiplier that would
    compensate (~17x under KVarN). Same patch fixes an adjacent quiet bug:
    upstream only ever sets `is_eagle_group` for DeepSeek V4, so the
    connector's fallback marked EVERY group as draft attention under
    `method=dflash`/`mtp` and silently excluded each group's trailing chunk
    from store while decoding; with dflash the flag now lands on the
    drafter's sliding-window group alone. Also: on bare-metal Linux the
    connector refuses this stack's default allocator
    (`expandable_segments:True`) at config validation. All three launchers
    now default `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False` whenever
    `EXTRA_ARGS` carries `--kv-offloading-size` or `--kv-transfer-config`
    (and print a line saying so); an explicit `PYTORCH_CUDA_ALLOC_CONF` in
    the environment still wins, so setting it to `True` by hand reproduces
    the refusal. The MTP/EAGLE serve fixes are in the series as
    `offload-mtp-serve.patch` (upstream #52771 and #52807 plus the
    finished-request store watermark clamp, #54288): with it the tier serves
    stored hits under `SPEC=mtp` and the cached count on a replay lands on the
    same block formula as the GPU path, one 832-token block more than before.
    **Sizing the tier, and why a default boot can show it doing nothing.**
    Residency has no gauge in 0.28.0 or 0.29.0: both `kv_offload_cpu_cache_usage_perc`
    and its read twin count in-flight transfer pins (`num_used = allocated -
    free - evictable`, and `complete_store()` marks a block evictable the
    moment it lands), so a full tier reads 0.0 between transfers and a 0%
    reading is not an idle tier — read `vllm:kv_offload_total_bytes_total`
    and the external-prefix-cache hit counter instead. Size the tier from
    blocks x tokens-per-block for YOUR arm, never from a GiB constant:
    `blocks` = mmap bytes / bytes-per-block (the usage gauge quantises at
    1/blocks, e.g. 0.02252... = 10/444), and `tokens-per-block` = distinct
    tokens stored / `kv_offload_cpu_allocation_size_sum`. Measured on the
    3090, `CTX=long` (fp8, MTP) at `--kv-offloading-size 12`: mmap
    12,861,308,928 B over 444 blocks = 28,966,912 B per block; 367 blocks for
    123,148 distinct tokens = ~336 tok/block; 444 x ~336 ~= **149k tokens**,
    i.e. about ONE 150k session, not three. `CTX=huge` (KVarN) at the same
    12 GiB is 110 x 2048 ~= 225k. Then read the GPU side off the SAME boot
    log (`GPU KV cache size: N tokens`) and compare in TOKENS, not bytes: a
    tier several times the pool in bytes can be smaller in tokens (86.2 KB
    per tier token against 37.9 KB per pool token here, a 2.3x ratio), and a
    tier smaller in tokens than the GPU prefix cache can never hold anything
    the GPU cache has already dropped — which is the real reason a
    default-pool 3x150k workload can show the tier doing nothing useful.
    Capacity, not a scheduler veto. Both numbers must come from the same
    boot: the pool is profiled per boot and moves ~1 GiB between a cold and a
    warm compile cache (item 12), enough that a default `CTX=long` boot which
    fits beside a tier one day refuses at KV sizing the next. Sized right,
    the tier behaves as a high-churn working set rather than a resident
    store: the reporter in
    [#95](https://github.com/syv-ai/HyperQwen/issues/95) measured
    658 GiB CPU->GPU, 541 GiB GPU->CPU and 15.95M external prefix hits
    through a 12 GiB tier in ~3 h (dfein38347g).
    And when eviction probing, keep the resend prompt BYTE-identical: a
    two-token label difference shifts every block hash and manufactures a
    convincing, fake "per-request hash instability" (ask how we know).
39. **"Every request re-prefills" is measurable, and the cause is usually the
    client's bytes, not the cache.** Reported against an agent client in
    [#47](https://github.com/syv-ai/HyperQwen/issues/47) (44 s mean
    TTFT at ~44k context, i.e. a full recompute per turn, while plain chat
    clients on the same server sat at the documented decode rates). Work the
    list in order:

    1. **Measure, per request.** The launchers pass
       `--enable-prompt-tokens-details`, so every response's
       `usage.prompt_tokens_details.cached_tokens` says how much of that
       prompt hit. (vLLM never emits DeepSeek's `prompt_cache_hit_tokens`
       field; this is the equivalent.) Server-side,
       `vllm:prefix_cache_queries` / `vllm:prefix_cache_hits` on `/metrics`
       give the same as counters.
    2. **Know the floor, and it has a closed form.** Hits are counted in
       whole hash units and the recurrent state resumes only at aligned
       boundaries (`--mamba-cache-mode align`), so the hit length truncates
       DOWN to a multiple of the hybrid attention block `B` — and the final
       block of a cached request is never served, because its recurrent
       state was never checkpointed at that boundary. Measured on the box
       over two block sizes ([#102](https://github.com/syv-ai/HyperQwen/issues/102)):

           cached_tokens = max(0, floor(n_prefix / B) - 1) * B

       where `n_prefix` is the length of the EARLIER, cached request — not
       the replay's own `prompt_tokens`. Round lengths cannot tell those two
       apart; straddle lengths can. At B=480, a 958-token prompt replayed at
       961 tokens gives `cached_tokens` **0**, where `floor(961/480)-1`
       would predict 480; 1438 replayed at 1441 gives 480, not 960. So a
       prompt shorter than 2B can never hit at all, and a shared prefix pays
       up to two blocks of recompute past the match. This is a fixed tax,
       not the 100%-miss failure mode.

       **`B` is not a constant — read it from the boot log.** Every launch
       prints it:

           INFO [interface.py:928] Setting attention block size to 480 tokens
                to ensure that attention page size is >= mamba page size.
           INFO [interface.py:952] Padding mamba page size by 1.27% to ensure
                that mamba page size and attention page size are exactly equal.

       `B` is whatever makes one attention page cover one mamba page:
       `B = 16 * ceil(mamba_page / (16 * attn_page_1_token))`. On this model
       `attn_page_1_token` is 4096 B at bf16 KV, 2080 B at
       `int8_per_token_head` and 2048 B at fp8, and — the part that surprises
       people — `mamba_page` includes the speculative drafter's state, so it
       grows with the number of draft tokens: 1,634,304 B with no drafter
       plus 20,480 B per draft token. That makes `B` a function of
       `DFLASH_TOKENS`, not of the machine. Measured and reproduced pairs:

       | profile | KV dtype | drafts | B | mamba padding |
       |---|---|---|---|---|
       | CTX=fast (production) | bf16 | 15 | 480 | 1.27% |
       | CTX=fast | bf16 | 7 | 448 | 3.23% |
       | SPEC=dflash2 CTX=long | int8_per_token_head | 7 | 864 | 1.09% |
       | SPEC=mtp CTX=long | fp8 | 3 | 832 | 0.48% |

       Rows 1 and 3 are boot lines from this box; rows 2 and 4 are the same
       formula evaluated against this box's own config (no boot) and they
       reproduce a contributor's boot lines on other 3090s to the last digit,
       padding percentage included. That is the point: two boxes running the
       "same" profile print different `B` purely because their
       `DFLASH_TOKENS` differ (480 here at 15, 448 there at 7) — nothing
       about the silicon, the build or the int8 prefill path is involved.
       The contributor reports 448 and 832 stable from 0.28 to 0.29. Never
       hard-code `B` into a client's cache arithmetic — read the boot line.
    3. **Byte-identity is over the RENDERED prompt.** What the cache hashes
       is the chat-templated token stream: system prompt + tool definitions +
       every message, in order. One changed byte at position P invalidates
       everything after P. The classic offenders are dynamic content early in
       the payload: a timestamp or "current status" block in the system
       prompt, a heartbeat line spliced into the history, compaction that
       rewrites old turns, tool lists whose order is not stable. Diff two
       consecutive requests' FULL bodies (not just system + tools — the
       messages array too) and find the first differing byte; that byte is
       where your cache hit ends.
    4. **Interleaving evicts.** A cached prefix on this hybrid model holds
       KV blocks plus a recurrent-state page (~16% of the pool per request at
       k=7), and the pool is small. Two conversations round-robining — an
       agent's heartbeat pinging between chat turns is exactly that — can
       each evict the other before its recheck: measured as 0-of-3 warm in a
       3-context round-robin on 24 GB
       ([wsl2-4090.md](wsl2-4090.md), retention section). The CPU
       offload tier turns that back into 3-of-3 (a RAM restore instead of a
       re-prefill).
    5. **The isolating experiment.** Bypass every proxy and fire the same
       long prompt twice at bare vLLM: if TTFT collapses on the second call,
       the server cache is healthy and the variable is the client payload
       (or a proxy that mutates it); if it does not, look at the server —
       and at 2 and 4 above.
40. **`CTX=long`'s fp8 KV cache has exactly one attention backend on sm86, and
    it is the one cell of the matrix this repo cannot A/B.** `FLASH_ATTN`
    refuses fp8 KV at startup ("requires FA3 on SM90 or FA4 on SM100" —
    [#34](https://github.com/syv-ai/HyperQwen/issues/34)) and
    `TRITON_ATTN` refuses it too ("native FP8 (fp8e4nv) requires SM89+",
    measured on the reference 3090), so the tier always auto-selects
    FlashInfer. #34 tracks a deterministic Xid-31 MMU write-fault (same
    virtual address twice, ~40 h uptime each) on that combination with MTP +
    prefix caching + chunked prefill at 28-34k context; cause unattributed
    between flashinfer's workspace and the async-scheduling window as of this
    entry. If you hit it, the flashinfer-free fallback is the int8 tier: on a compute capability 8.6 GPU with `pthfa/` installed
    `SPEC=mtp CTX=long` already defaults to it on the pth-flash-attn kernel (`PTH_FA`, item 63); otherwise
    `SPEC=dflash2 CTX=long` ships it with `FA2_FP8KV=0` (its 8.6 default without `PTH_FA` is the fa2/ fp8 arm), and for `SPEC=mtp` it is
    `VLLM_SPEC_DECODE_ATTN=1 EXTRA_ARGS="--attention-backend=TRITON_ATTN
    --kv-cache-dtype=int8_per_token_head"`. Measured cost on the reference
    box: 17.9k in + 256 out takes 23.7 s against fp8/FlashInfer's 18.9
    (~25% wall at that depth, mostly Triton prefill). Without the 8.6 `PTH_FA` default above the default stays
    fp8/FlashInfer: two faults on one box do not justify that tax on every
    other box, but you should know which combination you are running.

    **What the escape actually buys and costs, measured** (reference 3090,
    250 W, vLLM 0.28.0, `SPEC=mtp CTX=long PREFIX_CACHE=1 GPU_UTIL=0.93
    MAX_SEQS=4 MAX_LEN=120000`, warm medians of 3 on `bench/real_rep.sh`,
    C1 = 8 realistic prompts x 1024 out, concurrency 1):

    | arm | decode tok/s | ms/step | tok/step | KV pool | GSM8K n=200 | PPL all |
    |---|---|---|---|---|---|---|
    | stock fp8 / FlashInfer / PIECEWISE | 101.1 | 27.2 | 2.68 | 172,500 | 0.960 | 8.2362 |
    | int8 / TRITON_ATTN / FULL graphs | 103.7 | 25.4 | 2.57 | 145,030 | 0.965 | 8.2375 |

    Three things to take from that. (a) The win at chat length is **+2.5%
    end-to-end**, not the +6% a step-time number alone suggests: dropping the
    spec-decode CUDA-graph downgrade really is worth −6.6% step time
    (27.2 → 25.4 ms), but int8 KV gives ~4% of it straight back in MTP
    acceptance (2.68 → 2.57 tok/step). Quote step time as step time.
    (b) It is **quality-neutral** — GSM8K 96.5 vs 96.0 (n=200, SE ≈ 1.3 pt,
    i.e. indistinguishable) and PPL +0.02%. Unlike int8 *activations*, int8
    KV costs no accuracy here. (c) It **costs pool, it does not save it**:
    145,030 vs 172,500 tokens, −15.9% at this geometry (per-token-head
    scales plus the FULL-decode-graph capture), the opposite sign of what an
    earlier version of this entry claimed.

    **Do not reach for it as the fast path.** The same C1 row under
    `SPEC=dflash2 CTX=fast` (FLASH_ATTN, bf16 KV, FULL graphs, 68,605-token
    pool) reads 135.5 decode tok/s / 3.49 tok/step at the same 26.6 ms/step
    — **+31% over the int8 escape**, all of it acceptance. If your work fits
    64k, that is the answer; the int8 tier is the #34 fallback and the
    `SPEC=mtp` + depth route, not a performance recommendation.

    **And it decays with depth.** Salted prompts (`cached_tokens = 0`), 256
    out, greedy, stock vs int8 escape: equal at 8K (81.7 / 82.9 decode),
    −22% decode at 25K (80.3 / 62.7), −34% decode and −44% fresh prefill at
    60K (70.7 / 46.7 and 872 / 490 tok/s), with TTFT 68.9 → 122.6 s at 60K.
    A WSL2 3090 contributor carried the same curve to 90K (stock ~80 decode
    / 878 prefill, escape 46.3 / 355) while stock stayed flat from 25K out.
    So: **stock fp8 FlashInfer for depth, the int8 escape only for
    short-context decode-heavy work or when #34 forces it.**

    **On sm89+ you do not have to give up the fp8 pool.** 0.28's
    `_create_draft_vllm_config` deliberately does not inherit the target's
    attention backend into the proposer, so the knob is the *speculative
    config's own* `attention_backend` field — put TRITON_ATTN there, leave
    the target on fp8/FlashInfer, and the downgrade goes away with the pool
    intact. Unreachable on sm86: Triton refuses fp8 KV below SM89
    ("native FP8 (fp8e4nv) requires SM89+"), so int8 is the only
    flashinfer-free option on a 3090. Reported and verified on a 4090 by a
    contributor ([#87](https://github.com/syv-ai/HyperQwen/issues/87)).
41. **On a low-RAM host, don't let the stock loader race page-cache eviction —
    stream the weights.** A 16 GB host (~10 GiB actually free) died loading the
    15.9 GiB checkpoint at shard 5/8
    ([#39](https://github.com/syv-ai/HyperQwen/issues/39)). Measured
    here under a 10 GiB cgroup cap standing in for that box: the **stock
    loader's memory peak was the cap to the byte** (10,737,418,240) — it loads
    by consuming everything and betting reclaim keeps up, which a fast NVMe
    wins and a busy desktop loses; pushed past the edge it reclaim-thrashes so
    hard the process stops responding even to SIGKILL (uninterruptible I/O),
    which is also what a "hung load" looks like from the outside. The **Run:ai
    streamer bounds the load instead, and is faster here**: 6.3 s vs 11.7 s to
    load, 8.46 GB process-wide peak under the same cap (its `memory_limit`
    caps the staging window; the rest is the engine's ordinary host
    footprint):

    ```bash
    venv/bin/pip install runai-model-streamer humanize
    # NOT runai-model-streamer-s3: it force-imports boto3 at package import
    # and breaks the loader on a box without it; local files don't need it.
    EXTRA_ARGS='--load-format=runai_streamer --model-loader-extra-config={"memory_limit":2147483648}' \
      bash single-user/start_qwen.sh
    ```

    Two adjacent facts from the same experiment: `swapon` cannot save the
    stock loader (mmap'd read-only file pages evict, they never swap — only
    the engine's anonymous memory benefits), and the whole test ran under
    `SPEC=off`, which as of this entry is a real mode rather than a silent
    fall-through to mtp.

    Two more from the #39 reporter's own box, once the loader was solved:
    `memory_limit` sized at or above the checkpoint's largest single tensor is
    the conservative setting (the bf16 `embed_tokens` is 2,542,796,800 bytes on
    both variants; the 2 GiB above loaded fine on the reference box, 2542796800
    is what they settled on) — and the *next* failure on a 24 GB card was not
    RAM at all: the plain `-W4A16-AutoRound` checkpoint leaves only 1.56 GiB for
    KV at `GPU_UTIL=0.93`, which cannot hold the 64k default (`max seq len
    65536 ... 4.76 GiB KV cache is needed`). The `-fast` variant (int4 lm_head
    and MTP head, `prepare/fetch_fast_variant.py`) is the launcher default for
    exactly that reason; with it the same box came up at a 72k-token pool.
42. **`vllm bench serve` defaults to `--seed 0`, and with prefix caching that
    poisons every A/B.** Same seed = same prompts call to call; later calls
    get partial prefix-cache hits whose size depends on the arm's pool
    geometry, so the contamination differs *between the configs you are
    comparing*. Measured: a 16k prefill "at" 4.0 s that cold costs 11.2 s
    (spec-off arm, big pool) next to a baseline reading 15-20% low. Every
    random-dataset call needs its own `--seed`; `bench/run_benchmarks.sh`
    does this now (`SEED_BASE` pins the sequence).
43. **`--max-num-batched-tokens` above 2048 costs pool, and 8192 does not boot.**
    Re-measured on vLLM 0.28.0, `SPEC=dflash2 CTX=fast`, pinned `KV_MEM`, three
    cold boots on the reference 3090:

    | `--max-num-batched-tokens` | result | pool |
    |---|---|---:|
    | 2048 (default) | boots | 68,605 tokens, 1.05x |
    | 4096 | **boots** | 66,945 tokens, 1.02x |
    | 8192 | refuses | — |

    Two corrections to what this entry used to say. **4096 boots** — it costs
    2.4% of the pool and takes the concurrency margin from 1.05x to 1.02x, which
    is a trade rather than a wall. And the mechanism is not "inflates the
    profiled activation peak": with `KV_MEM` pinned the engine skips memory
    profiling entirely and says so in the log. What the bigger chunk grows is
    the per-request KV requirement, so 8192 fails as a clean startup refusal —
    `5.35 GiB KV cache is needed, which is larger than the available KV cache
    memory (5.2 GiB) ... estimated maximum model length is 63168` — not as a
    mid-init OOM. Batch mode documents the softer version of the same thing:
    unpinned, bigger chunks shrink the pool instead of refusing.
44. **Align-mode prefix caching periodically drops whole conversations to a
    0% hit — a geometry lottery plus an inverted eviction order on the one
    mamba state page that unlocks them.** A hybrid cache hit is the
    *intersection* of per-group hits, and the mamba group can only resume
    from a retained state snapshot; without one at or below the attention
    match (minus one 448-token EAGLE margin with spec decode), a fully
    cached multi-thousand-token attention prefix reads as a 0% miss and
    re-prefills from scratch (issue #52, upstream vllm#45238 — the same
    veto is why `--prefix-match-unit` can make things *worse* with spec
    decode). Three stock behaviors compose: align mode materializes ~one
    usable snapshot per turn at the last prefill chunk boundary, and on
    ~22% of turns (448/2048) it lands inside the EAGLE margin — that is
    the reported "every 4-5 turns" period; the fallback (the previous
    turn's snapshot, i.e. the block the hit resumed from) is CoW-released
    early in the turn; and mid-decode frees put every reusable snapshot at
    the *front* of the free queue while the attention blocks they unlock
    sit at the back. Any interleaved traffic evicts the snapshots first,
    and an unlucky turn with the fallback gone reconciles to 0. Measured
    (12-turn conversation, two unrelated requests between turns, shrunk
    pool): 81-91% hits for five turns, then 0% on every turn, TTFT 2.1 s →
    17-31 s, the coordinator logging a discarded 16,576-token attention
    match. `patches/mamba-align-checkpoint-order.patch` keeps up to three
    state blocks per running request per mamba group — the CoW-carried key
    plus the last written prompt-region snapshots — until request end,
    freed last. It ships **default off** (measured no-harm at two pool
    sizes, but the win regime — context comparable to the pool over many
    turns — is not cheaply reproducible in a short cell); enable with
    `VLLM_MAMBA_ALIGN_KEEP_CHECKPOINTS=1` if you see the periodic spikes. Two stronger variants — pinning the snapshots against
    eviction, bounded or not — measured *worse*: each skipped eviction
    lands on the conversation's own attention tail instead, which breaks
    the same hit from the other side. If between-turn traffic exceeds the
    whole free pool, nothing survives by policy; that regime needs a
    bigger `KV_MEM`, not a smarter queue. A second align-mode cost, fixed
    since #101 (`patches/mamba-align-retire-null-gaps.patch`, upstream
    #55450): a long prefill leaves null gaps between the state snapshots
    awaiting retirement, and the base block remover stopped at the first
    gap, so every older state stayed allocated until the request ended. The
    maintainer's per-request counter of live non-null state blocks (inside
    `remove_skipped_blocks`, on the repo's reference 3090, #101 review) read
    up to 16 before the patch and 5 with it on every request; on that box
    peak pool usage during a fresh 20k-token prefill fell 40 percent on
    `SPEC=mtp CTX=long` and 21 to 23 percent where a large cached prefix
    dominated the pool. On a second native 3090 and a WSL2 box, with the
    pool pinned identical across arms, the peak fell 30 to 50 percent across
    14k to 56k-token prefills at 0.28 and 0.29 (the reduction grows with
    depth and is smaller on 0.29, which leaks less before the fix). No gap
    forms on `CTX=fast` with DFlash2, so the fix is inert there: on the
    maintainer's production profile the sampled peak agreed to four decimals
    across 20 requests with and without it (#101 review). The win is
    mtp/long shaped. One note for anyone
    editing that patch file: it carries blank context lines that are a single
    space, and a trailing-whitespace trim turns it into a malformed patch that
    `git apply --check` rejects.
45. **First-request Triton compiles on a fresh boot came from four separate
    warmup gaps, and the last one is invisible without logging what Triton
    specialises on.** Issue #48's fingerprint — a stall in the first large
    chunked prefill after boot, preceded by `jit_monitor` warnings — had, on
    the reference 3090 (`SPEC=dflash2 CTX=huge`, one 30k-token first
    request), four kernels compiling inside request 1, each with its own
    cause: (1) `_prepare_dflash_inputs_kernel`'s `BLOCK_SIZE` ladder only
    reaches 256 on a large prefill continuation, never in decode-shaped
    dummies (`patches/dflash2-prewarm.patch` compiles every rung at boot);
    (2) the rejection sampler's three kernels are upstream vLLM's and never
    run in the profile-time dummy sampler pass, which has no draft tokens
    (`patches/spec-sampler-prewarm.patch` runs one spec-shaped verify in
    `kernel_warmup()`); (3) KVarN's block→slot lookup was sized to a 1024
    floor at profile time and resized by the first serving build, and its
    size is a kernel constexpr (`NUM_BLOCKS_LOOKUP`) — now derived once at
    impl construction from the KV budget as an upper bound (48,934 slots for
    6,103 real blocks; the kernels bound-check, so over-sizing is free); and
    (4) the one that survived all of the above: Triton specialises *integer*
    arguments on divisibility by 16, and the block table's row stride is its
    width — the warmup's `cdiv(max_model_len, group)` = 1920 carries the
    attribute, the runner's real table is 1921 wide and does not, so the two
    launches were different compiled variants however faithfully the shapes
    were mirrored. `stride_bt_b` joined `MAX_BLOCKS_PER_REQ` in the kernel's
    `do_not_specialize`. Measured after all four: **zero** `JIT compilation
    during inference` lines on the same boot and request. The tool that
    found (4): `KVARN_SPEC_DEBUG=1` logs pointer alignment and integer
    divisibility / equal-to-1 for the warmup launch and the first real
    launches of the packed-kv kernel — diff the two lines.
    `--jit-monitor-verbose` prints the signature of each in-request compile
    but truncates the specialisation attributes at 120 characters, which is
    why it could name the kernel and not the cause. `KVARN_LOOKUP_BLOCKS`
    pins the lookup size if a deployment ever needs to.

    One scope note, because the zero was measured on one path: that boot was
    `SPEC=dflash2 CTX=huge`. The int8 prefill path shipped since and brings its
    own uncovered kernels — a current production boot (`CTX=fast`,
    `INT8_ACT=int8 PREFILL_ATTN=int8`) still logs three `JIT compilation during
    inference` lines, for `_k_stats_kernel`, `_k_quant_kernel` and
    `_prefill_attn_kernel`. Same class of gap, different kernels, not yet
    prewarmed.
46. **`prompt_logprobs` was wrong on `CTX=huge` + `SPEC=mtp` + prefix caching up to vLLM
    0.28, and the NaN 400s were only its visible half.** Reported as
    [#64](https://github.com/syv-ai/HyperQwen/issues/64) from a WSL2
    3090 — `bench/quality_battery.py --ppl-only` failing with
    `{"message":"Out of range float values are not JSON compliant: nan"}` on
    some documents, and perplexity drifting 3.7% between identical runs.
    Reproduced here on bare metal, on the reporter's own document indices, so
    it is not a WSL2 effect. What it actually takes is all three of KVarN, MTP
    and `PREFIX_CACHE=1`; the same 106-document battery, same checkpoint, two
    concurrent workers:

    | profile | NaN batteries | en perplexity |
    |---|---|---|
    | `CTX=huge` `SPEC=mtp` `PREFIX_CACHE=1` | 4 of 5 | 12.6-13.7, drifting |
    | `CTX=huge` `SPEC=mtp` `PREFIX_CACHE=0` | 0 of 5 | **10.7628**, identical across runs |
    | `CTX=huge` `SPEC=off` `PREFIX_CACHE=1` | 0 of 5 | 10.7646 |
    | `CTX=huge` `SPEC=dflash2` `PREFIX_CACHE=1` | 0 of 5 | 10.7643 |
    | `CTX=fast`, `off` / `mtp` / `dflash2` | 0 of 6 | 10.7614 / 10.7659 / 10.7633 |

    So the inflated perplexity and the NaN are one bug, not two: in the broken
    combination the logprobs that come back are ~23% worse on English than the
    same server produces with `PREFIX_CACHE=0` (measured on vLLM 0.27.1, where that
    meant no prefix caching), and the requests whose
    corruption reaches a non-finite float are the ones that 400. Every clean
    configuration agrees to four decimals, which is also what makes the broken
    one unmistakable.

    Two things that look like the cause and are not. **The documents**: sent one
    at a time on a single thread, all of them return clean logprobs — it needs
    co-scheduled requests, and the failures land on adjacent index pairs, which
    under two workers are exactly the pairs that share a prefill batch. **The
    pool size**: within MTP it is geometry-dependent (failed at 299k and 312k
    tokens of pool, clean at 265k, 352k, 359k and 390k), which is what makes it
    look intermittent across boots — but `SPEC=dflash2` pinned to 312,242
    tokens, matching the failing MTP geometry to 0.02%, is clean, so the
    speculator is the variable and the geometry only decides whether it fires.
    `MAX_LEN` is not involved: 240000 and the 245760 default both fail and both
    pass depending on the rest.

    Fixed by the vLLM 0.29 pin (`858c3b7`, #64 closed 2026-09-23): clean on 0.29
    on two machines, still corrupt on 0.28 on both, and the mechanism was never
    identified. On 0.31 (a 3090, 332-336k-token pool, 2026-10-17) the `--ppl-only`
    battery read 10.76 on English with caching off, with `PREFIX_CACHE` unset and
    with `PREFIX_CACHE=1`, three runs each. If it comes back on a later pin, compare
    against caching off, which is `PREFIX_CACHE=0` again. Ordinary generation was
    never implicated — needle retrieval and decode rates were normal on the same
    server.
47. **`DFLASH_TOKENS=15` asserted at engine start on the int4 path, because the
    drafter's promoted block only has to *cover* the primary page, not divide
    it.** Filed as
    [#63](https://github.com/syv-ai/HyperQwen/issues/63), fixed in
    `patches/hybrid-sw-block-promote.patch`. `alternative.sh`
    (`int4_per_token_head`) died in a bare `assert` in
    `kv_cache_coordinator.py` at `DFLASH_TOKENS=15` — at any `MAX_LEN`, with
    prefix caching on or off — while `DFLASH_TOKENS=7` on the identical config
    booted.

    The chain, all of it visible in the boot log:

    | | `DFLASH_TOKENS=7` | `DFLASH_TOKENS=15` |
    |---|---|---|
    | mamba page (grows with the spec-decode state) → primary block | 1696 | **1840** |
    | drafter's covering block (16 → smallest multiple whose page covers) | 848 | **928** |
    | primary / drafter | exactly 2 | 1.983 |
    | result | boots | `AssertionError` |

    The scheduler's granularity is the LCM of the primary groups' blocks and
    every group's block has to divide it. `_promote_indivisible_block_sizes`
    only guaranteed the drafter's page *covers* the maximum, and 848 divided
    1696 by luck. The fix rounds the promotion up to the smallest divisor of
    the primary block instead — 928 → 1840, after which the primary layers
    scale 1840 → 3680 through the branch they already take.

    Two things worth knowing. **It is an int4-only shape**: on
    `int8_per_token_head` (`CTX=long`) the primary block and the drafter's
    covering block come out *equal* (864 at 7, 944 at 15), so divisibility is
    free and both arms are byte-identical before and after the fix —
    `CTX=long DFLASH_TOKENS=7` still pools 138,696 tokens. **The wider verify
    block is not free on int4**: at 15 the pool is 53,908 tokens against
    142,843 at 7, and the 256k default no longer fits (`estimated maximum
    model length is 180320`, a clear `ValueError` rather than an assert).
48. **A benchmark row without its compile-cache state is not reproducible, because the
    autotuner's timing race picks the kernels and the kernels pick the trajectory.**
    Filed as [#75](https://github.com/syv-ai/HyperQwen/issues/75). Six Triton
    kernels in the chunked Gated DeltaNet path are autotuned at first use; vLLM caches the
    winners, but a fresh container or `VLLM_DISABLE_COMPILE_CACHE=1` re-runs the race, and a
    different winner is a different reduction order, a different last bit, and at greedy a
    different token at the first near tie. Measured on one image with the cache wiped before
    each boot: 8 boots, 8 distinct winner sets, 5 distinct trajectories, the same twelve-turn
    tool conversation ranging from 58 to 189 tool calls. With the cache persisted, two boots
    were identical to the call. So: mount a persistent cache into bench containers rather than
    disabling it for hygiene, and copy the `*.autotune.json` records beside a published row so
    a reader can tell whether two rows are even comparable. A quiet bare box re-times to the
    same winners even with the cache deleted; container timing noise is what makes the draw
    vary. The same cache state also moves the profiled peak activation and therefore the KV
    pool, by 0.92 GiB on the reference 3090, which is a separate channel with a separate fix
    (state it, or pin `--kv-cache-memory`).
49. **A high acceptance rate can mean the drafter is good or the generation has collapsed,
    and the counter cannot tell you which.** Degenerate text is trivially predictable. One
    repetition loop during the [#73](https://github.com/syv-ai/HyperQwen/issues/73)
    work scored 79.7% acceptance per drafted token against a normal 35 to 45%, with a
    distinct-word ratio of 0.051 against 0.77 to 0.83, and it was echoing the instruction
    appended to its own prompt. So acceptance is heavy-tailed, a t-test over a dozen short
    generations is the wrong instrument, and an arm that happens to sample more collapsed
    trajectories looks like an acceptance *improvement*. Guard on drafted tokens per round
    above about 1.2 times the drafter width (calibrated on 96 rows: above the width flags 40%
    of ordinary rows, above 1.2 times it flags only the real events), or on distinct-word
    ratio when the text is available. The guard reads the engine's own repetition signal,
    because adaptive verify length extends the block only while a request is reproducing its
    context. Run the guard **before** any stratification on block size: a degenerate row sorts
    into the long-block stratum by construction and one such row moved a stratum estimate by
    two tokens per step.
50. **Per-request acceptance figures depend on what ran before the request, and on some boxes the
    request's whole trajectory does.** Two observations, two boxes. On a quiet native 3090, same
    build, same seeds, one boot, only the request order changed: drafts and accepted tokens came back
    identical on every seed and drafted tokens did not, so `1 + accepted / drafts` repeated exactly
    while `accepted / drafted` had an order-dependent denominator. On an RTX 4090 under WSL2 with a
    prompt that keeps the long block engaged, the same design changed drafts and accepted tokens too
    on four of six seeds, one seed by a factor of two, so there tokens per step itself moved with
    order. Two mechanisms, both real: the long block is sticky and coasts on prior state without
    consulting the emitted count, so a request that follows a long-block request inherits some of its
    block length; and a different block length is a different verify batch shape, which on a
    numerically knife-edged model can flip a near-tie token even with the seed fixed. Prefix caching
    was the obvious third candidate, since the requests share a prompt; with the engine started
    `--no-enable-prefix-caching` and the log confirming it, the order effect was unchanged, so it
    is not the driver. What follows is the same either way: hold the request
    order fixed within a comparison, report tokens per step rather than acceptance per drafted token,
    and treat per-request figures from a sequence as dependent samples, never as independent ones.
51. **At `DFLASH_TOKENS=15` on ordinary text the engine drafts 7 and queries 8, so 15 and 7 are
    the same experiment unless the text repeats.** With the lookup on, the drafter's block is
    clamped to the checkpoint's trained block (7), `num_query_per_req` follows it (8), and
    adaptive verify length asks for the long block only while a request is reproducing its
    context (`dflash2/speculator.py`, on by default). Measured over sixty single-prompt rows
    on the reference 3090: 55% at exactly 7.000 drafted tokens per round, and the lookup
    supplying 4.3% of the eight positions it could fill. On an eight-prompt cohort at 1024
    output tokens the long block engaged on 44% of rows and those rows ran markedly faster.
    Consequences: matching results at both widths are weak evidence that an effect is not
    lookup-specific; anything that acts only in the long block, including
    `dflash2-z-adaptive-emitted.patch`, is invisible on a short single-prompt cell and only
    shows on a cohort; and `VLLM_DFLASH2_LOOKUP_CHEAP_CTX` (default 0, so the branch is dead)
    takes the long block unconditionally below a context threshold and would invalidate any
    bisect run across it. The same split shows in any production log without
    instrumentation: at width 15 the engine's own per-position acceptance line reads seven
    positions in the 0.79-0.96 band and a flat eight-position tail near 0.15 (0.958, 0.921,
    0.899, 0.862, 0.845, 0.820, 0.793, then 0.155 x 6, 0.153, 0.148 -- reference 3090 under
    real traffic).
52. **Two passes with a fixed seed are two replays, and a short single-prompt cell cannot see a
    cohort-scale effect at any number of seeds.** The engine seeds from zero and the noise draw
    is a function of seed and position, so repeat boots on a quiet box come back bit-identical
    on every counter, and "reproducible to three significant figures from two passes" measures
    a deterministic harness rather than bounding an effect. The 16% DFlash2 acceptance
    regression in [#73](https://github.com/syv-ai/HyperQwen/issues/73) was invisible
    on one README prompt at 256 output tokens with six seeds *and* with thirty (seed spread
    ten points, sd about four), and reproduced immediately through `bench/prefill_ab.sh` on the
    cohort at 1024. Prompt choice alone moved acceptance from 22.7% on the cohort to 36.8% on a
    236-character prompt, larger than the regression. Three different questions were asked of
    that short cell during the bisect and it was underpowered for all of them. Match the
    workload to the claim, vary the seed per request, and read a bare number from a fixed-seed
    pass as one draw.
53. **On WSL2 the card's usable dedicated memory is about half a gigabyte
    smaller than the same card on bare metal, the shipped `SPEC=dflash2` boot
    sits about 50 MiB under that line, and anything larger runs slow instead
    of failing.** Windows accounts each adapter's memory as *dedicated* (on
    the card) and *shared* (host memory the driver backs GPU allocations
    with). On two RTX 4090s under WSL2 the dedicated figure tops out at about
    23,371 MiB of a 24,564 MiB card, where a bare-metal 3090 of the same size
    reports 23.3 GiB free at boot (the engine's log figure), about 490 MiB more. The default `SPEC=dflash2 CTX=fast` boot
    lands about 50 MiB under the ceiling. Anything that adds to the working
    set crosses it, and crossing it does not fail: the remainder lands in
    host shared memory and the step runs two to six times slower, with
    nothing in vLLM's log to show it. Four separately discovered "4090 costs"
    were this one thing, each measured over the line and then with room:

    | working set | over the line | with room |
    |---|---|---|
    | `DFLASH_TOKENS=15` (about 420 MiB over) | 56.5 ms/step | 23.4 |
    | verify-kernel query maximum 16 at width 7 | 63.5 | 23.2 |
    | a boot that recompiles the drafter's graph while loading the backbone's (about 300 MiB more) | 45.0 | 23.2 |
    | a 4 GiB bf16 drafter at the shipped pin (1.8 GB in host memory) | 150 to 264 | 39 |

    Three things to know and one to do:

    - **Read the counters, not the log.** `nvidia-smi` shows the card full
      either way. The Windows performance counters
      `\GPU Adapter Memory(*)\Dedicated Usage` and `\Shared Usage`
      (PowerShell `Get-Counter`, sampled every 10 s) show the split: shared
      usage at its idle baseline (about 86 MiB here) through a run means the
      working set is on the card; anything above it means part of it is not.
      Gotcha 35's `nvidia-smi dmon` power-and-SM signature is the same state
      seen from the other side.
    - **Acceptance is untouched; only step costs lie.** The spill moves memory,
      not arithmetic. Accepted-tokens-per-step columns from a spilled run
      stand; its tok/s does not.
    - **Boot class and memory state have to be matched before two hosts are
      compared.** With both matched, a 4090 under WSL2 and a bare-metal 3090
      agree on a drafter to a few percent; every cross-host "penalty" in the
      #25 thread that did not survive came from one of the two being
      unmatched.
    - **Give it room.** `KV_MEM=3000000000 DFLASH_MAX_LEN=8192` runs every
      configuration in the table at its bare-metal speed and costs the shipped
      head nothing at width 7 (23.3 against 23.2 ms/step, 3.77 against 3.80
      tokens/step). `SPEC_ATTN=0` frees about a gigabyte of graph capture
      (1.32 against 0.33 GiB, the same on a 3090), which on this host is the
      difference between fitting and not; on bare metal the room absorbs it.
    - **Pin cards with `CUDA_VISIBLE_DEVICES`, not `--gpus device=N`.** On this
      Docker Desktop host the device request is recorded (`docker inspect`
      shows `"DeviceIDs":["1"]`) and not enforced: a container started with
      `--gpus '"device=1"'` enumerated both cards and its CUDA device 0 was
      host GPU 0. `-e NVIDIA_VISIBLE_DEVICES=<uuid> -e CUDA_VISIBLE_DEVICES=<uuid>`
      pinned it, verified in-process before any GPU work. Everything above was
      run with the variable set, and the adapter counters put each run on the
      card it named.

    Measured in the
    [#25](https://github.com/syv-ai/HyperQwen/issues/25) comments of
    2026-09-05 (items 13 and 14, and the corrections to items 9 and 11).

54. **`verify.sh` reported two patches as not applied on a correctly patched
    tree, because a `find -name '*.orig' -delete` cleanup removed files the
    verifier was requiring.** `dflash2-lookup-drafting.patch` and
    `dflash2-prewarm.patch` carried file-creation hunks for three `.orig`
    backups of vLLM source (3,685 lines of copied upstream that were nobody's
    patch). `patches/_check_applied.py` builds its file list from every `+++`
    line in a patch, so those backup paths became files that had to exist in
    the installed tree. Delete the junk and the verifier calls the patch
    missing:

    ```
    dflash2-lookup-drafting: applied(0)      # patched tree, .orig present
    --- find -name '*.orig' -delete ---
    dflash2-lookup-drafting: NOT applied(1)  # same tree, unchanged code
    ```

    It cost a cross-card comparison in
    [#89](https://github.com/syv-ai/HyperQwen/pull/89), where a real
    paired result on the native 3090 was discounted as "not like-for-like"
    on the strength of that false negative. Fixed in
    [#92](https://github.com/syv-ai/HyperQwen/pull/92): the hunks are
    gone, the installed tree no longer collects them, and a box that ran the
    cleanup verifies green. The general rule is that a patch which creates a
    file makes that file part of what verification demands, so a patch should
    only create files it means to own.

55. **A streaming response sends nothing during prefill, and a proxy in front
    of the server closes the connection before the first token.** vLLM's SSE
    stream is silent from the moment the request is accepted until the first
    output token, so a long prefill looks like a dead socket to anything with
    an idle read timeout — Bifrost's default is 120 s, and a cold 90K-token
    prompt on this card prefills for ~105 s. The client sees a dropped
    connection, not an error. `patches/sse-keep-alive.patch` (upstream vLLM
    [#51034](https://github.com/vllm-project/vllm/pull/51034), backported to
    0.28.0) adds `--sse-keep-alive-interval`, which emits a `: keep-alive`
    comment line while the stream is idle; comment lines are part of SSE and
    every conforming client ignores them.

    `single-user/start_qwen.sh` sets it from `SSE_KEEP_ALIVE`, default 30 s —
    **so every stream now carries a comment line every 30 seconds by default.**
    That is deliberate (4x margin against a 120 s timeout) but it is not
    nothing if you log raw SSE frames: measured on the reference 3090, an
    18.2 s request emitted 18 comment lines at an interval of 1, and would
    emit none at all at 30.
    Set `SSE_KEEP_ALIVE=0` to turn the emission off, or `SSE_KEEP_ALIVE=`
    (empty) to drop the flag entirely — which is also what you need if the
    launcher is pointed at a vLLM tree that has not had the series applied,
    since the flag only exists because the patch is in it.

56. **Registering an env var in vLLM's `envs.py` puts it in the torch.compile
    cache key, so `VLLM_INT4_MQ_3D_DEBUG=1` now recompiles from cold.**
    `patches/int4-mq3d-envs.patch`
    ([#93](https://github.com/syv-ai/HyperQwen/pull/93)) registers
    `VLLM_INT4_MQ_3D` and `VLLM_INT4_MQ_3D_DEBUG`. That is not cosmetic:
    `vllm/envs.py:compile_factors()` starts from every known vLLM env var,
    drops only the names in its `ignored_factors` set, and hashes the rest;
    `vllm/compilation/backends.py:1031-1066` folds that hash into the compile
    cache directory key. Neither new knob is in `ignored_factors`, so each
    value now selects its own compile cache.

    Two consequences. The good one: an A/B of `INT4_MQ_3D=0` against `=1` on a
    warm cache is no longer a stale-graph trap, and the per-arm
    `rm -rf ~/.cache/vllm/torch_compile_cache` that the #93 review had to do by
    hand is no longer required. The one to watch: a boot with
    `VLLM_INT4_MQ_3D_DEBUG=1` has a different cache key from production, so it
    compiles cold and must never be timed against a warm production boot.
    "Never time an instrumented boot" arrives here by a new route: the
    instrumentation does not have to be in the hot path to cost you the
    startup, it only has to be registered.

57. **The fp8 split-KV verify route is sm89 and up, and `INT8_ACT=int8` does not
    stack on it.** `patches/triton-spec-attn-fp8-kv.patch` lets the split-KV
    verify kernel read vLLM's per-tensor fp8 cache, so `--kv-cache-dtype fp8`
    can run with `TRITON_ATTN` on both the target and the drafter and keep FULL
    CUDA graphs (the launch line, verbatim, is in `docs/long-context.md`; the
    `"attention_backend":"TRITON_ATTN"` inside the speculative config is the
    part that is easy to drop, and dropping it silently costs the FULL graphs).
    Two limits. Triton has no fp8e4nv conversion on sm86, so on a 3090 the
    route does not exist: the compiler refuses the kernel outright (gotcha 40
    has the backend map), and `bench/test_spec_decode_fp8.py` skips there by
    design rather than dying. And `INT8_ACT=int8` on the fp8 route is slow with
    or without this patch (a Marlin variant choice, tracked separately), so do
    not stack the two until the memory-pressure question behind it is
    understood; the measured rows in `docs/long-context.md` are fp8 KV with
    bf16 activations.

58. **`reasoning_effort: "minimal"` from an OpenAI-protocol client 400s every
    request that carries it.** The shipped `chat_template.jinja` accepts only
    xhigh/medium/low and defaults to xhigh, while gpt-5-era clients speak the
    OpenAI vocabulary (none/minimal/low/medium/high/xhigh/max). vLLM's
    `ChatCompletionRequest.reasoning_effort` accepts all seven and passes the
    value verbatim into `apply_chat_template` (`vllm/renderers/hf.py`
    `safe_apply_chat_template`), so `minimal` reaches the template's
    `raise_exception` and comes back as a 400 Bad Request. Headroom passes it
    through untouched — its effort router only rewrites Responses-API turns and
    deliberately does not run on chat/completions (`shape_openai_chat_request`,
    headroom `proxy/output_shaper.py`). First seen 2026-09-15: one 400 among
    eleven requests, session otherwise healthy.
    Fix: `prepare/translate_chat_template.py` rewrites the effort block in
    place — it maps only the names the template does not know (minimal→low,
    high/max→xhigh) and lets every other value fall through unchanged, so the
    template's own levels keep their behaviour and an omitted effort keeps the
    template default (`xhigh`): no measured baseline moves. The raise is
    dropped, so an unknown value no longer 400s — it ends up with no reasoning
    instruction, the same outcome as `medium`. Idempotent (v2 marker, with a
    v1→v2 upgrade so a dir translated by the first cut does not keep its
    `medium` default) and self-healing: `docker/prepare.sh` re-runs it on every
    boot (`TRANSLATE_EFFORT=0` skips the step), including on the model actually
    served (`MODEL`), so a re-download that clobbers the template is
    re-translated. A template whose effort block matches no known shape warns
    and is left alone — this runs under `set -e` after the download, so it must
    not fail a ready model dir. A running server loads the template at startup
    — restart to pick up a translation.
59. **Two prepares at once leave a model dir half-written.** Every step of
    `docker/prepare.sh` is idempotent, but the script is not concurrency-safe:
    two runs against one model dir can interleave a shard rewrite with an index
    write, and the damage surfaces much later — a shard missing from
    `model.safetensors.index.json`, a config that disagrees with the tensors on
    disk, or a half-fetched fast variant that `verify.sh` then reports far from
    its cause. It happens without anyone typing two commands: the entrypoint
    runs `prepare` before every start, so a booting container races
    `docker compose run --rm prepare`, and two servers starting together after a
    crash race each other. Fix: the script takes an exclusive `flock` on
    `<models dir>/.prepare.lock` — beside the model dir rather than inside it,
    so `BASE_MODEL_DIR` cannot move it out of the volume — and waits up to
    `PREPARE_LOCK_WAIT` seconds (default 600) for a holder before refusing to
    run. The lock is advisory and is released when the holder exits, so a
    leftover `.prepare.lock` file is inert: it is a lock, not a marker, and
    nothing has to clean it up.
60. **Two long conversations advanced in turn can evict each other completely at
    `CTX=huge`, and the hit rate goes to 0, not to a remainder.** With DFlash2 and
    `PREFIX_CACHE=1`, vLLM retains one Mamba state snapshot per attention block by
    default ("dense"). Each long conversation then pins dozens of snapshots, and
    once two of them no longer fit beside each other, whichever one ran last
    evicts the other — every group, attention included, so `cached_tokens` reads
    exactly 0 and every turn re-prefills the whole prompt. On the reference 3090
    (pool 268,169) two ~32.6K chats alternating reused 0% and spent 31.8 s per
    turn re-prefilling; two ~14.9K chats were fine; one ~103K chat alone was
    fine. The knee scales with the pool (#174 found it at ~50-55K per side on a
    542K pool, and halving `--kv-cache-memory` halved it), so it is capacity, not
    a structural trigger. It is invisible in single-user benchmarks and is
    how two agents taking turns on one server run. Fix: retain one snapshot in six
    (`VLLM_PREFIX_CACHE_RETENTION_INTERVAL`, a CLI flag from 0.29 on), which the
    launcher now sets at `CTX=huge` with DFlash2 — 93-99.5% reuse on the same
    pair, no cost to a single long chat, and a reuse needle inside the restored
    prefix still comes back right. The interval must be a multiple of the
    attention block, and that block moves with the draft count (2176 at 7 drafts,
    2432 at 15), so the launcher only sets it for measured counts; for any other,
    `PREFIX_RETENTION` = 6 x the `attention block size` line the boot prints.
    Upstream on 0.29, hybrid + EAGLE models are *forced* to dense unless the flag
    is set explicitly, under a boot line ("defaulting prefix_cache_retention_interval
    to dense checkpointing") that reads like a managed setting and is the arm that
    fails ([#174](https://github.com/syv-ai/HyperQwen/issues/174)).
    **What the sparse interval costs, so you can turn it the right way.** It also
    sets hit granularity: a new conversation's first one or two follow-up turns
    reuse only down to the last retained snapshot, and a conversation shorter than
    one interval reuses nothing on those turns. After that all settings are
    the same. Reference 3090, vLLM 0.29, 7 drafts (block 2176), one
    conversation and no other traffic unless stated, cached tokens per turn:

    | workload | dense | `PREFIX_RETENTION=4352` (2 blocks) | 13056 (default) |
    |---|---|---|---|
    | ~8K chat, turns 2-3 | 81% (1.7 s) | 54% (3.6 s) | **0%** (7.3 s) |
    | ~8K chat, turn 4 on | ~98% | ~98% | ~98% |
    | ~20K chat, turn 2 | 98% (0.8 s) | 87% (3.0 s) | 65% (7.2 s) |
    | ~20K chat, turn 3 on | 99% | 99% | 99% |
    | two ~32.6K chats alternating | **0%** (31.8 s) | 93% (2.7 s) | 93-99.5% |

    So the default trades a few seconds on each new conversation's early turns for
    never losing a long one outright while conversations take turns. The knob runs one way: a **smaller** interval
    (`PREFIX_RETENTION`, any multiple of the block) gives finer early hits and
    less capacity before two long conversations collide; a **larger** one the
    reverse. Two blocks already halves the early-turn cost and still held the
    ~32.6K pair; where its collision knee sits is not measured, so a workload of
    many short-to-medium chats is the one to try it on, and one that keeps two
    or more long documents live should stay on the default.
    **Turns, not concurrency.** The retained snapshots keep long conversations that
    are advanced one request at a time; two whose requests are in flight together
    still evict each other. On a native RTX 3090, pool 268,169, 7 drafts, retention
    13056: two ~60K conversations taking turns reused 94.5% on turn 2 (56,576
    tokens, 4.1 s), the same as one alone, on two fresh boots of 0.30.0; the same
    two with both requests in flight reused anything in 1 of 20 conversations
    across 0.30.0 and 0.31.0. Other intervals were not tried concurrently.
    One report from the other direction, on a different box
    ([#208](https://github.com/syv-ai/HyperQwen/issues/208), 2x3090 TP=2,
    DFlash2 k=3, so a 2048-token block, with its own client): at 32 streams of
    32K each, 12 blocks (24576) read 130.6 tok/s and 92% cached against 6
    blocks' (12288) 116.4 and 90%, and dense read 55.0 and 67%. So under heavy
    concurrency of long prompts, a coarser interval than the default can pay.
    On 0.30, 0.29's forcing to dense is gone (vllm #55760 went to the 0.29 release
    branch only), and an unset interval means 0: the replay boundaries only. That does not zero
    reuse, but each turn's hit now ends inside the previous prompt, two blocks (864
    tokens at the MTP block) before 0.29's, which reached a few hundred tokens
    into the reply, so a turn prefills those again. So both single-user launchers now pass the
    interval on every draft profile: the measured one above, else `None` (dense,
    0.29's behaviour). `PREFIX_RETENTION=0` asks for boundaries only
    ([vllm-0.30.md](vllm-0.30.md) has the measurement). At `CTX=long`, the dense
    default can also evict long documents cycled in turn: on vLLM 0.33.0,
    2x RTX 3090, TP=2, DFlash2, `DFLASH_TOKENS=7`, 220 W, seven different
    ~88K-token documents then the first again gave
    0 cached tokens / 81.04 s TTFT dense, against 88,128 / 0.44 s with
    `PREFIX_RETENTION=0`; an immediate re-read hit in both (0.42 s,
    [#482](https://github.com/syv-ai/HyperQwen/issues/482)). `single-user/start_qwen.sh` hints when
    `CTX=long` uses dense implicitly with speculation and prefix caching on; set
    `PREFIX_RETENTION=0` to keep replay boundaries only, or `PREFIX_RETENTION=`
    (empty) to keep dense explicitly and silence the hint. The default stays dense.
    `alternative.sh` passes `0`,
    because at dense two ~60K conversations on its int4 pool evicted each other
    completely (0 / 0 cached, where `0` held 93.5% for both). ~~With
    `--kv-offloading-size` it passes `None`, which the tier serves from (96-98% on
    0.30, where beside `0` a tier served nothing on 0.29).~~ Until 0.34 a KV tier
    switched it to `None`. On 0.34 that cost the first of two ~59K conversations its
    GPU hit: dense caches a Mamba state at every block (34 per group per
    conversation), the second conversation's prefill evicted the first's, and its
    turn 2 came from the tier at 9.9 s instead of 0.7 s. 0.33 cached as densely and
    survived on one state its 1,696-token block put past the prompt end; 0.34's
    1,728-token block puts that boundary inside the prompt. At `0` with the tier,
    both turn 2s hit the GPU (58,752 each), and the tier still serves a forced miss
    (46,656 tokens in 2.9 s). So the tier no longer changes the default
    (RTX 3090, `alternative.sh` at 160k with vision and an 8 GB tier, 11-20).
61. **The shipped MTP draft vocabulary is English, Danish and code. On Chinese
    output it covers about 6% of tokens, and `SPEC=mtp` collapses to ~1.06
    tokens per step.** The 40,960-id list (`prepare/draft_vocab_ids.json`, and
    `mtp_draft_vocab_ids.pt` in every checkpoint built from it) was counted over
    Danish web text, English Wikipedia, Python and the model's own outputs, and
    a token outside it can never be drafted, so it is a certain rejection that
    also ends the chain. Measured with the model's own tokenizer: the repo's
    docs 96.4%, its Python 92.8%, its shell 93.4%, a Chinese prose sample 6.4%.
    A 3090 serving mostly Chinese traffic read 1.06 mean acceptance and 35.5
    tok/s, and 2.23 and 80.6 tok/s at `MTP_DRAFT_VOCAB=0`
    ([#196](https://github.com/syv-ai/HyperQwen/issues/196)). So for any
    language outside the list's corpus, start with `MTP_DRAFT_VOCAB=0` (the
    full `lm_head`; exact either way). Or rebuild the list from your own
    traffic with `prepare/build_draft_vocab.py --corpus`. That report's rebuilt
    list (99.8% held-out coverage on its own corpus) reached 61-64 tok/s at
    `CTX=long` k=3, still below the full head's 80.6 there. The truncated head's
    win in the `CTX=fast` k=4 ladder has not been re-measured at `CTX=long`.
    DFlash2 does not use this list.

    The list's per-script shortfall is measurable rather than described:
    `prepare/build_draft_vocab.py <model> --ids prepare/draft_vocab_ids.json --stats`
    prints it against your own checkpoint's tokenizer. On this one the 40,960 ids
    hold 3 of 55,328 Han, 2 of 5,476 kana, 4 of 6,807 Hangul, 1 of 18,580 Cyrillic
    -- 10 of 67,842 CJK rows, 0.0%. Those are row counts; #196's 5.4-8.0% is
    token-weighted over running text, so it is the higher bound of the same gap.

    A third option, beside the full head and a rebuild from scratch, is
    `--add-scripts`: it writes a *variant* list -- the base ids unchanged and in
    order, whole-UTF-8 rows of the named scripts appended, ranked by your corpus
    and capped at `--script-budget` rows (default 16,384). The cap is the point: a
    head row is 2,560 B on this checkpoint, so a complete CJK union is +168.8 MB
    against +41.9 MB for the cap, and 2.6x the shipped head against 1.4x. At
    16,384 rows over a small Chinese sample, Han coverage goes 0.0% -> 28.7%.
    The shipped list and the default head are untouched; a variant is a second
    run with `--ids`. Numbers and caveats: gotcha 61 above, and the
    syv-ai/HyperQwen#196 thread.

    **Cyrillic is the same gap, measured on 0.32** ([#411](https://github.com/syv-ai/HyperQwen/issues/411)).
    The same eight prompts in Russian and English at T=0.7 (thinking off, up to 700
    tokens, one request at a time, tok/step from the server's own counters), 3090,
    `SPEC=mtp CTX=long`, k=3, `-fast` checkpoint with its int4 head:

    | draft head | rows | RU tok/step | RU tok/s | EN tok/step | EN tok/s |
    |---|---:|---:|---:|---:|---:|
    | shipped list | 40,960 | 1.38 / 1.45 | 55.2 / 57.5 | 2.69 / 2.85 | 107.1 / 112.4 |
    | full head (`MTP_DRAFT_VOCAB=0`) | 248,320 | 2.69 / 2.70 | 102.8 / 100.7 | 2.74 / 2.96 | 105.1 / 110.2 |
    | shipped + whole Cyrillic script (`--add-scripts cyrillic --script-budget 20000`) | 59,539 | 2.60 | 101.5 | 2.71 | 101.9 |

    (First figure: the reporter's box, one pass per arm; second: the maintainer's
    3090, two boots per arm, which agreed to 0.2%.) The shipped list costs about 45%
    of Russian throughput. On English the full head was inside the +-5% spread on
    the reporter's box, and a consistent 2% slower on the maintainer's (109.9-110.2
    against 112.4-112.5 tok/s, both boots), so it is not free for English-only
    traffic, though it gives the largest KV pool, since there is no second head
    tensor. The Cyrillic variant
    recovers the full head's Russian figure for +47.6 MB of int4 head. So for
    Russian output, `MTP_DRAFT_VOCAB=0` is the simplest fix and the variant list the
    smaller one. A ready-made variant is in-tree: `prepare/draft_vocab_ids_cyrillic.json`
    (build the head with `--ids prepare/draft_vocab_ids_cyrillic.json`; the sliced int4 head
    is also published at https://huggingface.co/sanasol2008/qwen3.8-27b-draft-vocab-cyrillic).
    How much it matters depends on the mix: in the reporter's agent
    traffic reasoning (64% of output) and tool calls (26%) are almost all English and
    only the final answer (10%, one third Cyrillic) is Russian, so the variant is
    worth about +80% on the part a person reads and a few percent overall. The
    default list is unchanged.

62. **A KV offload tier larger than `/dev/shm` allows fails at boot, and there
    are two limits, not one: the tmpfs size and a per-user quota.** vLLM backs
    the CPU tier (`KV_OFFLOAD_GB`, `--kv-offloading-size`) with a file,
    `/dev/shm/vllm_offload_<engine_id>.mmap`, and pins all of it at boot
    (36 GiB asked = a 38.65 GB file). A default `/dev/shm` is half the RAM, so
    on a 64 GB host a tier past ~30 GiB does not fit until the tmpfs grows
    (`/etc/fstab`: `tmpfs /dev/shm tmpfs defaults,nosuid,nodev,size=52G 0 0`,
    then `mount -o remount /dev/shm`). Recent systemd also mounts it with
    `usrquota` and gives each user 80% of the size (seen on Fedora 44,
    systemd 259: `size=52G`, quota 42,599 MiB); a remount with a bigger size
    does not raise the quota, and a `setquota` does not survive a reboot.
    Over the quota the failure is not "no space" but an `EFAULT` from
    `madvise` inside the region's constructor. Check both before sizing:
    `df -h /dev/shm` and `quota -s -f /dev/shm`. The launchers warn when `df`
    shows less room than the tier (`qwen_kv_offload_shm_check`), but `df`
    cannot see the quota. Leave room for anything else in `/dev/shm`:
    `--mm-processor-cache-type shm` puts the multimodal processor cache there
    too.
    On vLLM 0.31 the size also matters after boot: a tier that fills while a
    long request is still running loses chunks its next lookup needs
    (upstream #51787; the series' `vllm-pr61050-lru-running-prefix` keeps the
    first chunks, `docs/vllm-0.31.md` has the numbers), so size it above
    what it holds.
63. **`PTH_FA=1` is two arms and one cache, and an explicit `CUSTOM` it cannot serve fails at load,
    not quietly.** The pth-flash-attn backend (`pthfa/`, `docs/long-context.md`) serves exactly
    `--kv-cache-dtype int8_per_token_head` on compute capability 8.0, 8.6 and 8.9 (A100/A30/CMP
    170HX, RTX 30xx, RTX 40xx), head sizes 64, 128 and 256, decoder self-attention without ALiBi,
    attention sinks, a logits soft cap, a bidirectional multimodal prefix or R-SWA, and no DCP/PCP.
    Causal attention is served at all three head sizes; a sliding window and non-causal attention
    only at head size 128, the shape of the DFlash2 drafter's five layers (window 2048, non-causal,
    8 query tokens per request; the windowed kernels exist for D = 128 only). The library carries
    SASS for those three archs and no PTX, so an sm90 or sm120 card is refused rather than
    JIT-compiled into something nobody measured. Outside the list, an explicit
    `--attention-backend CUSTOM` stops at model load with `pth_flash_attn does not support: <what>`,
    and a sliding window or non-causal layer at head size 64 or 256 is refused at backend selection
    with `... at head size <D> (the windowed kernels exist for D = 128 only)`
    (`pthfa/tests/gate_test.py` checks each reason); nothing in vLLM selects `CUSTOM` on its own, so
    an arm that does not ask for it cannot reach it. That is why the knob is gated to
    `SPEC=mtp CTX=long` and `SPEC=dflash2 CTX=long`, and why its default is narrower still: an unset
    `PTH_FA` resolves to 1 only on those two arms, on a compute capability 8.6 GPU (the only one
    measured), with the package installed and the arm's measured setup (on dflash2 no explicit
    `FA2_FP8KV`, KV offload tier or connector, backend flags in `EXTRA_ARGS`, `DRAFT`, `DRAFT_METHOD`,
    `DFLASH_TOKENS`, `LOOKUP=0`, `DYNAMIC_K` or `VISION=1`; on mtp no explicit `FA2_FP8KV`, KV offload tier
    or connector, backend flags in `EXTRA_ARGS`, `DYNAMIC_K`, `VISION=1` or `DRAFT_TOKENS` other than 3);
    anything else keeps the arm's own default without a word (the FA2 arm on dflash2, fp8 on FlashInfer on
    mtp), a missing install says so once, and `PTH_FA=0` opts out. The effective-config line says
    `PTH_FA=1 (default; ...)` or
    `(explicit; ...)`. On both arms the target and the drafter run
    `CUSTOM`: a drafter takes its backend from the speculative config, so the knob writes
    `"attention_backend":"CUSTOM"` there as well as `--attention-backend CUSTOM`. It writes no
    `kv_cache_dtype` into the speculative config, so the drafter's cache keeps the target's
    `int8_per_token_head` (vLLM 0.31.0 overrides the drafter's dtype only when that key is set).
    The other arms are not measured. Refused rather than combined, all untested here: a KV
    offload tier (`KV_OFFLOAD_GB`); `--attention-backend`, `--kv-cache-dtype` or
    `--speculative-config` in `EXTRA_ARGS`, which would silently override what the knob sets (the
    speculative config is where the drafter's `"attention_backend":"CUSTOM"` lives, and dropping it
    puts the drafter on another backend); an explicit `FA2_FP8KV=1` with an explicit `PTH_FA=1`, the
    other knob that picks the dflash2 backend (an unset one, which defaults to 1 on that arm on a compute
    capability 8.6 GPU, is overridden: `PTH_FA=1`, set or defaulted, keeps it at 0, and the effective-config
    line reads `FA2_FP8KV=0 (PTH_FA=1 overrides the 8.6 default)`); and on dflash2 any drafting setup but
    the measured one: `DRAFT_METHOD` other than
    `dflash` (a different drafter), `DFLASH_TOKENS` other than 7 (a different verify block on the
    target, adaptive in length above 7), `LOOKUP=0` and `DYNAMIC_K` (a draft count per batch size,
    which varies the verify block). `VISION=1` on dflash2 is accepted but
    untested: it adds the vision tower, which does not run on this backend, and leaves the target's
    attention as it is (on mtp the measured shape has `VISION=1`). There are no tuning knobs: the
    library reads no environment variables, and its launch shape comes from a planner that is a pure
    function of the batch descriptor and, for a windowed layer, its window. The numbers so far are
    from one box, two RTX 3080 20 GB at TP=2, on vLLM 0.30.0 and 0.31.0; on any other card they are
    still owed (`docs/long-context.md` says which).
64. **On vLLM 0.31.0 at `GPU_UTIL=0.94`, `prompt_logprobs=10` on a 32k prompt kills the engine with a
    CUDA OOM, whatever the attention backend.** The V2 runner computes prompt logprobs in chunks of
    1024 tokens and all-gathers each chunk's logits over the full vocabulary
    (`v1/worker/gpu/sample/prompt_logprob.py`): 486 MiB wanted with 208 MiB free, `torch.OutOfMemoryError`,
    HTTP 500, engine dead. Seen on two RTX 3080 20 GB at TP=2 with the `SPEC=mtp CTX=long` production
    shape (`PREFIX_CACHE=1 VISION=1 MAX_SEQS=2 MAX_LEN=262144`), on `PTH_FA=1`, on `TRITON_ATTN` int8 and
    on a FlashAttention bf16-KV reference alike, on fresh boots, so it is the engine plus the 0.94 sizing,
    not this branch or a kernel; the same requests ran on 0.30.0 at the same setting. `GPU_UTIL=0.90`
    served them on all three, with every KV pool still above 128k tokens. Known class upstream: vllm
    #5424 and #5907 (prompt_logprobs memory spike; leave headroom). Ordinary generation is not affected;
    a client that asks for prompt logprobs (perplexity scoring, `bench/quality_battery.py`'s PPL half)
    needs the headroom.
