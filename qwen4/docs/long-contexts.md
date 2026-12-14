# Long contexts

[← Qwen4-35B-A3B: setup](../README.md) · [Results](results.md) · **Long contexts** · [Serving](serving.md) ·
[Copies and edits](spec-lookup.md) · [Docker](docker.md) · [Other cards](other-cards.md) ·
[Checkpoint](checkpoint.md) · [Stack](stack.md) · [Benchmarks](benchmarks.md) ·
[Tried and rejected](tried-and-rejected.md)

The model takes up to 1,048,576 tokens of context. `MML` is what the server accepts, and the KV cache (`KVM`, in
bytes) has to hold it: a token of context costs 10.9 KB in `MODE=conc`, 12.2 KB in `MODE=mtp` and 11.1 KB
in `MODE=dflash`. One request at a time (`SEQS=1`) on the 3090, greedy summaries of up to 256 tokens:

| mode | in front of the serve line | prompt tokens | first token after | decode |
|---|---|---|---|---|
| conc | `MML=131072 SEQS=1` (the default cache holds 235k tokens) | 26k / 60k / 100k / 126k | 4.8 / 11.0 / 18.6 / 24.0 s | 188 / 185 / 182 / 180 tok/s |
| conc | `MML=327680 SEQS=1 KVM=3600000000` (holds 329k tokens, 0.46 GB of the card stay free) | 200k / 320k | 38.9 / 66.4 s | 175 / 170 tok/s |
| mtp | `MML=163840 SEQS=1 KVM=2200000000 LOOKUP=0` (holds 175k tokens, 0.7 GB stay free) | 126k / 158k | 24.4-25.9 / 31.5-37.4 s | 342-343 / 269-271 tok/s |

The `mtp` line was measured before `spec-lookup`, whose pages `LOOKUP=0` leaves out; without `LOOKUP=0` the line
holds 168k tokens (175k with `KCOPY=24`) and a prompt of that length has not been sent that way.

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
| `HOST_KV=6`, `MODE=mtp` (up to 524,288 tokens) | 300k / 500k | 63 / 124 s | 234 / 216 tok/s | 23,584 MiB |

A 1M-token prompt starts to answer after 295 s where `HQ_MOE_MANAGED=1` (below) takes 825, and is then decoded at
129 tok/s instead of 27-35.

The server with `HOST_KV=11` takes 48.5 GiB of host memory. On a host with less than 53 GiB free the launcher
reads the model's n-gram table from the disk ([`LOW_RAM`](serving.md#the-recipe)) and it takes 15.4: the
300k-token prompt then starts to answer after 75 to 86 s and is decoded at 134 tok/s, with the same answer.

Twelve codes planted at even distances in the prompt, with the question for all of them at its end, come back
under their archives' names at 300k, 400k and 1M tokens in `MODE=conc` and at 300k and 400k in `MODE=mtp`.
At 500k tokens ten of the twelve come back, and the two that are missing are the same with the tier in
`MODE=conc` and with all of the K/V on the card (`HQ_MOE_MANAGED=1 MML=524288`: the same answer and the same
log-probabilities, to the last bit). `MODE=mtp` returned eleven there with up to 3 drafts a step (ten with
prefix caching) and returns all twelve with the 6 it drafts now: a greedy answer changes with the draft limit
where the model is undecided. Those misses are the model's on that text, not the tier's. The arithmetic QA is
65/65 in both modes with the tier.

The answers are the card's own. With the same chunk size, the log-probabilities of every token of an answer and
of the five likeliest alternatives of each are the same to the last bit with the K/V on the card and with most
of them in host memory: at 300k tokens against a boot without the tier (chunks of 1024: a 276-token summary and
the list of twelve codes), at 500k tokens against `HQ_MOE_MANAGED=1` with all of the K/V on the card (chunks of
4096: the list of codes), and in `MODE=mtp` at 90k tokens against a boot with everything on the card (with 3, 6 and
8 drafts at most, and for an answer whose every step has the most drafts and so two or three launches of the
resolver) and at 300k and 500k between card caches of 1.2, 1.4 and 1.5 GB.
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
back). PR #512 ran MTP at that length and without the screen too, with 1.45 GB of card cache. A one-line
prompt has its first token after 0.10 s. With `--enable-prefix-caching` after the line, a 500k-token text that
was read once (127 s) answers the next question about it after 0.8 s (a 300k-token one, read in 66 s, after
0.5 s); as without the tier, the answers of a boot with the flag differ in the last bits from those of a boot
without it. `MODE=dflash` drafts 7 tokens and does not take `HOST_KV`.

**The index in 8 bits.** `--attention-config '{"indexer_kv_dtype":"fp8"}'` at the end of the line keeps the
sparse attention's index in fp8 instead of bf16 (PR #519): half its memory, on the card and, with `HOST_CHATS`, in
host memory. With it, `HOST_KV=12 MML=1048576 MODE=mtp` starts at the launcher's sizes; with the index in bf16 that
cache holds 863k tokens. Twelve codes planted in the prompt, bf16 against fp8 on the same line: 12 and 12 at 90k
tokens; 12 and 11 at 850k on our 3090 (`MODE=mtp HOST_KV=12 MML=860000`); 12 and 12, with the same answer, at
967,767 tokens on a 3090 Ti. Prompts that long are read 10 to 13% slower. Decode after them: 184 against 273
tok/s in one 200-token answer here, 134 against 127 on the 3090 Ti.

**Several chats on one tier server: `HOST_CHATS`.** With prefix caching alone a chat's state stays on the card
only until the next long prompt is read: every 1,472-token block of a prompt takes fresh pages for the GDN
states, so one long read goes through the card's whole cache, and a chat that comes back behind another one is
read again from its first token. `HOST_CHATS=<n>` in front of the `MODE=mtp` line keeps what the card loses in
host memory, next to the K/V that `HOST_KV` holds there anyway: the sparse attention's index of every token in
the pool and the GDN states of n chats (two a chat, so that a chat's new state does not push out another chat's
only one). It turns prefix caching on, and `HOST_KV` is then the pool of all the chats together.

    HOST_KV=6 HOST_CHATS=12 MODE=mtp MODEL=<checkpoint> bash qwen4/serve.sh

Twelve chats of 40k tokens each that take turns, on the 3090 (2026-12-10):

| | a chat's first turn | its next turn, behind the eleven others | twelve such turns |
|---|---|---|---|
| `HOST_KV=6` and `--enable-prefix-caching` | first token after 7.0 s | 7.1 s, read again | 89 s |
| `HOST_KV=6 HOST_CHATS=12` | 7.0 s | 0.34 s (0.30 to 0.38) | 5 s |

The first turns give the same answer with and without it, to the last digit of every log-probability, and a chat
that came back gives the same tokens as one that was read again (twelve of twelve; the log-probabilities differ
by 0.002 in the mean, as they do between any two ways of grouping a prompt into steps). Answers of 1,600 tokens
behind a chat that came back decode at 232 to 325 tok/s. As on the card, the cache holds prompts, not answers:
the turn behind such an answer reads the answer too (2,100 tokens, first token after 0.6 s). It takes none of
the card and 2.6 GiB of host memory at these sizes: a GDN state is 47 MB, the index 0.7 MB per 1,000 tokens, and
PyTorch rounds every pinned pool up to a power of two (the launcher's low-memory check counts 4 GiB here). A chat
beyond the n kept ones, or beyond the tokens the pool holds, is read again when it comes back. `MODE=conc` keeps
its GDN state as int8, in a form prefix caching does not carry, so the launcher refuses `HOST_CHATS` there.

This is vLLM's `OffloadingConnector` next to the tier in a `MultiConnector`, with a host pool for each KV cache
group instead of one pool of equal blocks (`PerGroupCPUOffloadingSpec`, PR #520, which measured an evicted
360k-token chat back in 1.2 s instead of 90). `hisparse-per-group-offload-fixes` addresses the GDN blocks by
the tier's pool block (as submitted, a state was read and written inside another block's bytes) and sizes the
pools by what they hold (`index_tokens`, `window_states`). On our card a 150k-token chat that had left the card
came back in 0.3 s instead of 31 s.

A step drafts up to 6 tokens with the tier, not 8 (`K=8` in front allows 8), and keeps their GDN updates in the
replay ring as without it (PR #517). On SM86 the kernel that resolves which of a step's rows are on the card has
shared memory for the rows of 4 tokens, of 3 once a step can hold 8 or 9, so a longer step takes one launch of
it for each such run; with 6 drafts a step of 3 is still one launch and no step takes more than two. Behind 90k
tokens a step takes 6.7 ms and 0.92 ms more per draft, and the second launch 0.15 ms (with `K=8` 0.45 ms, and
the third 0.2). One request at a time behind 90k tokens of text, greedy (2026-12-10), the mean of five answers
in prose / of five programs / a list of twelve codes copied from the text:

| drafts at most | prose | programs | the copied list | the card at 90k / 500k tokens |
|---|---|---|---|---|
| 3 (the limit before) | 237 tok/s | 332 | 396 | 23,212 / 23,574 MiB |
| 6 | 239 | 322 | 478 | 23,290 / 23,566 MiB |
| 8 (`K=8`) | 241 | 319 | 505 | 23,290 / 23,660 MiB |

A greedy answer parts from another limit's where the model is undecided, so those are different texts per row.
Replayed over 16 recorded answers, the same text for every limit, 6 drafts give 4.5% more tokens per second in
the mean than 3 (the copied list 24% more, quoted passages 12%, prose 2% less, programs 1% less) and 8 drafts
3.1%: with 8, a step of 3 drafts already takes two launches. With 6 drafts the list of codes comes at 431 tok/s
behind 300k tokens and at 340 behind 500k, twelve of twelve each time.

Under WSL2 the pool is allocated another way. HiSparse's kernels read it through its host address, and there a
kernel cannot read memory that was pinned with `cudaHostRegister` that way
(`cudaDevAttrCanUseHostPointerForRegisteredMem` is 0): the first request ended in `CUDA error: an illegal memory
access was encountered` (issue #531). Where the device reports that, the pool comes from `cudaHostAlloc`, in the
same size (`hisparse-host-alloc`; `HQ_HOST_ALLOC=1` does it on any machine, `0` never). On our 3090 under Linux
the answers behind 90k tokens are the same to the last bit of every log-probability with either pool, at the same
speed. The issue's reporter ran the change under WSL2 on a 3090 at 250 W: 336k tokens in `MODE=conc HOST_KV=4`
(first token after 77 s, 120 tok/s) and 509k in `MODE=mtp HOST_KV=6` with prefix caching (169 s, 170 tok/s).

If WSL2 rejects the full mapped allocation despite free system RAM, there is an
[experimental WSL2 overlay](../experimental/wsl_hisparse/README.md) for one GPU. It stages rows from pageable
RAM through smaller mapped buffers. It is separate from the default patch series and may slow host misses.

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
serve line (`serve.sh` passed 1024 then) a 126k-token prompt starts to answer after 20.9 s instead of 23.9, a 3.5k-token
prompt in `MODE=mtp` after 0.56-0.60 s instead of 0.67-0.82, and 0.56 GB less of the card stay free (0.66 GB in
`MODE=mtp`); the NLL of the mixed eval set is 1.5643 against 1.5632. Measured again on the 3090 (2026-12-09,
`MODE=mtp`): prompts of 1.5k / 2.5k / 3.5k tokens start to answer after 0.26 / 0.41 / 0.56 s instead of 0.32 /
0.48 / 0.66, and with `MML=32768` an 8k-token prompt is read at 6,290 tok/s against 5,420-5,470 and a 26k-token one
at 6,040-6,070 against 5,180-5,220, for 0.81 GB more of the card (22.8 of 24 GB in use; 23.0 in `MODE=dflash`
before `dflash2-draft-fast` took 0.2 GB off its drafter, and the times are the same there). 2048 gives about
half of that for 0.33 GB, and `serve.sh` takes it at the single-stream defaults since 2026-12-10; with a larger
`KVM` it stays at 1024 ([Serving](serving.md#the-recipe) has both measurements). 8192 does not fit next to the
single-stream defaults: its first prompt runs out of memory and the engine stops.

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
On the 3090 with the launcher's defaults (2026-12-08): `MODE=mtp` with `MML=32768 SEQS=4 KVM=1600000000` (holds
90k tokens since `spec-lookup`) answers a 26k-token prompt after 5.0 s at 259-262 tok/s, takes four 13k-token
prompts at once, and `overlap_check.py 6000 2 2` flags none of 4 answers. `MODE=dflash` with `MML=32768
KVM=1500000000` (holds 84k tokens since `spec-lookup`, 105k before): 4.8 s, then 247-251 tok/s at 2.36 tokens
per step and 9.4-9.6 ms a step (2026-12-09, with `dflash2-draft-fast`; the summary is another text than the day
before, when it ran at 191-193 tok/s with 1.79 tokens per step, and at 179-181 before `gdn-null-state-scatter`,
when the drafts past the drafter's window were rejected), two 13k-token prompts at once, none of 4 flagged.
