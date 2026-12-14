# Serving

[← Qwen4-35B-A3B: setup](../README.md) · [Results](results.md) · [Long contexts](long-contexts.md) · **Serving** ·
[Copies and edits](spec-lookup.md) · [Docker](docker.md) · [Other cards](other-cards.md) ·
[Checkpoint](checkpoint.md) · [Stack](stack.md) · [Benchmarks](benchmarks.md) ·
[Tried and rejected](tried-and-rejected.md)

The server listens on `127.0.0.1:8000` once it logs `Application startup complete.`, and `[qwen4 warm-up] done`
follows when the first-use kernels are compiled (on our 3090 box two minutes to the first line and 5 s more to the second; the first boot of a fresh install compiles the kernels and takes 7 to 8 minutes and half a minute). It is `vllm serve`'s OpenAI API with the model name
`qwen4`, with tool calling on.

## What to start it with

| you want | start it with |
|---|---|
| the most tokens per second over many requests | `MODE=conc`: up to 96 requests at a time (80 with a checkpoint that has no int4 sidecar), each with up to 2048 tokens of context. The requests share the KV cache: 96 at a time have about 560 tokens each, prompt and answer together, 48 have 3k and 16 have 13k ([Streams and context](results.md#streams-and-context)). When the running requests need more, vLLM preempts some and resumes them later |
| the fastest single answer | `MODE=mtp`: speculative decoding with the model's own MTP head, 1 to 8 draft tokens per step by how the request's drafts fare; 2 requests at a time, 4096 tokens each |
| the fastest single answer in code, edits and worked math | `MODE=dflash` with `DRAFT=<drafter directory>`: speculative decoding with the DFlash2 drafter, 1 to 7 draft tokens per step. Faster than `MODE=mtp` where most drafts are kept (HumanEval problems at 881 tok/s against 757), slower on prose (205 against 226) |
| one coding agent or chat app (Hermes, Cline, Open WebUI) | `MODE=agent`: `MODE=mtp` with requests of up to 98,304 tokens, one at a time, and prefix caching, so that a turn of a long conversation reads only what is new ([Agents and chat apps](#agents-and-chat-apps)) |
| long prompts | `MML=32768 SEQS=4` in front of the `conc` or the `mtp` line, and `KVM=1600000000` too in `MODE=mtp`; `MML=32768 KVM=1500000000` in `MODE=dflash` (on the 3090 a 26k-token prompt starts to answer after 5 s and then runs at 186 tok/s in `MODE=conc`, 260 in `MODE=mtp` and 250 in `MODE=dflash`; four 13k-token prompts at once fit in `conc` and `mtp`, two in `dflash`). One request with up to 320k tokens of context: `MODE=conc MML=327680 SEQS=1 KVM=3600000000` (first token after 66 s, then 170 tok/s), and up to the model's 1M tokens with `HQ_MOE_MANAGED=1` (slowly: see [Long contexts](long-contexts.md)) Past 320k tokens: `HOST_KV=11` in front of the `conc` line keeps the context's K/V in 11 GiB of host memory, for one request of up to 1M tokens (a 1M-token prompt starts to answer after 295 s) |
| more context in the same memory | `KV=nvfp4` in front: the QSA layers' K/V in NVFP4 instead of fp8, 1.6 times the tokens in the same `KVM` (209,129 instead of 128,687 at `MODE=mtp K=4 SEQS=8 KVM=1700000000` with vision on the 3090 Ti; on the 3090 +25% in `MODE=conc`, +43% at `MODE=mtp MML=32768 SEQS=1`), 1 to 2% slower where the cache is not the limit, a little slower to the first token of a long prompt. Next-token NLL over 100k-token texts against a bf16 cache: +0.0022, fp8 +0.0007; against fp8 on the 3090, +0.0013 over 30,000-token windows. HumanEval 149 and 148 of 164 against fp8's 152 and 151 (`mtp`, `dflash`). Not with `HOST_KV` |
| a long prefix that repeats (a document or a system prompt asked again; of a chat's earlier turns the prompt, not the answer) | `--enable-prefix-caching` after the `MODE=mtp` or the `MODE=dflash` line: what the cache holds is not read again (on the 3090 a 26k-token prompt then starts to answer after 0.12 s, not 5 s). It takes room in the KV cache (with the settings for long prompts above it holds 56,772 tokens in `MODE=mtp` instead of 90,415, and 54,494 instead of 83,558 in `MODE=dflash`; 79,389 and 73,361 with `KCOPY=24`), and `MODE=conc` refuses it: see [Serving](#serving) |
| to reach it from another machine | `VLLM_API_KEY=<key>` in front and `--host 0.0.0.0` at the end, with compose `VLLM_API_KEY=<key> BIND=0.0.0.0` in front; as shipped it listens on 127.0.0.1 without a key |
| another port | `PORT=8001` in front |
| a host short of free memory | `serve.sh` automatically reads the n-gram table from disk below the [host memory budget](#the-recipe). With the default settings the server then takes 5 GiB of host memory instead of 37 and gives the same answers, about 10% slower with one stream and 15-20% with 96. `LOW_RAM=0` forces memory and `LOW_RAM=1` forces disk. |
| `json_schema` output whose arrays have `uniqueItems` | `HQ_UNIQUE_ITEMS=1` in front: the schema is served by xgrammar without enforcing the uniqueness (everything else in it binds), so an array can repeat an item and the client has to check. Without it such a request fails with HTTP 400: vLLM hands the schema to guidance, which does not take Qwen4's tokenizer |
| images as input | `VISION=1` and a checkpoint with the vision tower, which `qwen4/scripts/add_vision.py` adds to the published one (a 0.9 GB download): [Images](#images) |
| the answer without the reasoning block | `"chat_template_kwargs": {"enable_thinking": false}` in the request, as in the [quick start](../README.md#quick-start) |
| no Chinese, Japanese or Korean character in any answer | `NO_CJK=1` in front, for a server that never answers in those languages: the model's [stray Chinese words](#stray-chinese-words-and-danish-answered-in-norwegian) are gone, and so is its ability to write those scripts |

Everything after the script name goes to `vllm serve`, and the knobs are listed at the top of `serve.sh` and
under [The recipe](#the-recipe).

**The int4 sidecar.** The checkpoint carries `w4_gptq.safetensors`, which puts the two GDN projections of every layer in int4 instead of int8. That frees 0.6 GB for the KV cache, which is what takes `MODE=conc` from 80 to 96 requests, and it makes every step a little faster ([Results](results.md) has the numbers with and without it). `serve.sh` uses the sidecar when it is in the checkpoint directory. A checkpoint you convert yourself has none until you make one from a calibration run over text of your own: the three commands are under [Checkpoint](checkpoint.md).

## Agents and chat apps

A coding agent (Hermes, Cline) or a chat app (Open WebUI) sends its instructions, its tool definitions and the
whole conversation with every request: thousands of tokens before the user has typed a word, and more with every
turn. The other modes ship with 4,096 tokens a request (`conc`: 2,048), which is where they are fastest, so such
a client fails on its first message: the server answers HTTP 400, and Hermes shows that as "this conversation has
grown too long".

    MODE=agent MODEL=<checkpoint> bash qwen4/serve.sh     # with compose: MODE=agent docker compose up -d

is `MODE=mtp` with `MML=98304 SEQS=1 KVM=2200000000` and `--enable-prefix-caching`: requests of up to 98,304
tokens, one at a time, and what the server has read of a conversation it does not read again. A client that asks
the server finds the context length at `/v1/models` (`max_model_len`); where the client wants it typed in, it is
98304. On the 3090, with a conversation as an agent sends it (a 12,000-token system prompt, 30 tool definitions
and 30 turns that each add 2,600 tokens, as a tool's output would):

| | first turn, 20,774 tokens | the 29 turns after it, up to 96,315 tokens |
|---|---|---|
| `MODE=agent` | first token after 4.3 s | after 0.61 to 0.89 s, 0.81 at the median |
| the same context without prefix caching | 4.1 s | 4.5 s at 23,428 tokens, 7.7 s at 39,901: every turn reads the conversation again, at about 5,000 tokens a second |

The 15 access codes planted in its turns all came back, QA is 65/65, and a new document of 96,929 tokens starts
to answer after 19.8 s (asked again: 0.18 s), with its three planted codes. The card is at 24.1 GiB. Prefix
caching costs speed on prose, 211 tok/s against `MODE=mtp`'s 226; math and code are as there (375 to 386 and 394
to 401).

- A second request while one runs waits for it. `MML`, `SEQS` and `KVM` in front of the line are taken as they
  are: `MODE=agent MML=32768 SEQS=4 KVM=1600000000` serves four shorter conversations at a time.
- The KV cache holds 126,744 tokens, one conversation of the full length and the start of a second. For several
  long chats in turn, [`HOST_CHATS`](long-contexts.md) keeps them ready in host memory.
- A request past 98,304 tokens is refused with HTTP 400, and the message names both numbers.
- With `VISION=1` it serves requests of up to 32,768 tokens, and its prefix cache has little room
  ([Images](#images)).
- With the DFlash2 drafter, for code and edits: `MODE=dflash MML=65536 SEQS=1 KVM=1900000000` in front and
  `--enable-prefix-caching` behind the line. A conversation of 16 turns up to 59,973 tokens there: 4.3 s for the
  first turn, then 0.60 to 0.90 s.

## Stray Chinese words, and Danish answered in Norwegian

Qwen4-35B-A3B now and then writes one Chinese word inside an answer in another language ("Maren had kept the灯
for thirty-one years"). It is the released model, not this build:
[QwenLM/Qwen4#15](https://github.com/QwenLM/Qwen4/issues/15) counts it in 4 to 10% of German answers on every
quantisation and runtime. On the 3090 it shows where a request samples freely. With temperature 1 and no `top_k`
or `top_p`, 8 of 16 German and 10 of 16 Danish short stories held East Asian characters, and 1 of 16 English
ones; at temperature 0.7, `top_p` 0.8 and `top_k` 20 none of those 48 did, and 0 to 2 of 24 in earlier runs.

`NO_CJK=1` in front of the line removes it, for a server that never answers in Chinese, Japanese or Korean. The
66,539 tokens of those scripts get no probability at all (`head-block` in [the stack](stack.md)). None of 288
sampled stories held such a character (`MODE=mtp`, `MODE=dflash`, `MODE=conc` and `MODE=mtp HOST_KV=6`, both
samplings above), the arithmetic QA stays at 65/65, the speed is the same (200 prompts at 257 tok/s both ways in
`MODE=mtp`, 232 against 228 in `MODE=dflash`, 96 streams at 2,796 to 2,799 tok/s against 2,791) and 0.13 GB less
of the card is in use. A prompt in those scripts is still read. The model cannot write them: asked to translate
into Chinese, it answers in English. It needs the checkpoint's `tiktoken.model` and one GPU.

A community adapter for the LM head
([LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA))
takes the stray words out of German and Danish without that limit. Merged into this checkpoint's int8 head it
ended two of 48 Danish stories in a loop and made the English case more frequent, so it is not part of it.

A second effect looks alike and is not: a terse Danish prompt that is also valid Norwegian ("Skriv en kort
historie på cirka 150 ord om en fyrpasser.") was answered in Norwegian or Swedish 6 times in 40. A system prompt
in Danish ("Du er en hjælpsom assistent. Svar altid på dansk.") settles it: 56 of 56 answers Danish.

## Images

The published checkpoint is text-only: it has the vision tower's configuration and the image processor's files,
not the tower's weights. `qwen4/scripts/add_vision.py` adds them without converting anything: it downloads the
bf16 tower (0.9 GB, one byte range of a shard of the NVFP4 release), checks its sha256, and writes
`<checkpoint>-vision` next to the checkpoint, whose other files are hard links, so it takes 0.9 GB of disk. That
directory is then `MODEL`, with `VISION=1`:

    python qwen4/scripts/add_vision.py models/Qwen4-35B-A3B-HyperQwen
    MODE=mtp MODEL=models/Qwen4-35B-A3B-HyperQwen-vision VISION=1 bash qwen4/serve.sh

and with compose:

    docker compose run --rm qwen4 venv/bin/python qwen4/scripts/add_vision.py /models/Qwen4-35B-A3B-HyperQwen
    MODE=mtp MODEL=/models/Qwen4-35B-A3B-HyperQwen-vision VISION=1 docker compose up -d

`convert_q4.py --vision keep` writes the same directory from the release ([Checkpoint](checkpoint.md)).

The tower takes about 0.9 GiB of the card (on the 3090, 0.86 GiB more at the same KV cache). Where a mode's own KV
cache leaves no room for it, `serve.sh` takes the room from the cache; `MML`, `SEQS` and `KVM` in front of the line
are taken as they are. On the 3090:

| `MODE=` with `VISION=1` | what `serve.sh` sets | on the 3090 |
|---|---|---|
| `mtp` | nothing: 2 requests of 4,096 tokens, a KV cache of 0.7 GB (12,101 tokens) | an image of 241 to 553 prompt tokens starts to answer after 0.11 to 0.37 s, a 2400x1600 one (2,047 tokens) after 0.75 to 0.94 s; text as without the tower (QA 65/65; 225, 380 and 396 tok/s on prose, math and code); the card at 24,164 MiB at the most |
| `conc` | 48 requests of up to 4,096 tokens, a KV cache of 1.6 GB (99,593 tokens) | 2,361 tok/s over 48 streams, first token after 0.43 s at the median; images as in `mtp`; the card at 24,106 MiB at the most |
| `agent` | requests of up to 32,768 tokens, one at a time, a KV cache of 1.0 GB (35,435 tokens), prefix caching | 8 pages (11,586 tokens) start to answer after 4.0 to 4.9 s, 10 pages (14,471) after 5.0 to 5.8 s, 30,134 tokens of text after 6.3 s with its 3 planted codes, images after that as in `mtp`; QA 65/65; 207, 378 and 396 tok/s. The cache has little room for the prefix cache: the same 8 pages asked again were read again (4.0 s; with 1.2 GB they came back after 0.3 s, but a long session then ran the card out of memory); the card at 24,156 MiB at the most |
| `dflash` | nothing, and a note: it does not fit on a 24 GB card | the drafter runs out of memory while it loads, before the KV cache is sized, so no `KVM` helps; `MODE=mtp`'s MTP head drafts on image prompts too |

Each image is scaled to at most `VISION_MAX_PIXELS` (2,097,152, about 2,000 tokens; an A4 page at 150 dpi is
2,182,400), which bounds the encoder peak vLLM reserves at boot. A request takes up to vLLM's 999 images;
`VISION_IMAGES` caps them but saves no memory (the same 23,066 MiB on a 3090 Ti with or without a cap of 22),
except with `HOST_KV`, whose 4096-token chunks have the encoder profiled at two images unless `VISION_IMAGES=1`. On
that 3090 Ti (#524), with `VISION_MAX_PIXELS=2182400 K=4 HQ_LM_SCREEN=1 SEQS=8 MML=122880 KVM=1700000000` and int4
experts, it read 22 A4 pages (46k tokens) in 11 s and 40 (84k tokens) in 20 s, peak 23,206 of 24,564 MiB.

## The recipe

    MODE=conc MODEL=<checkpoint> bash qwen4/serve.sh     # throughput: 96 short requests at a time, KV 2.6 GB
    MODE=mtp  MODEL=<checkpoint> bash qwen4/serve.sh     # single stream: MTP head, 1 to 8 drafts a step
    MODE=dflash MODEL=<checkpoint> DRAFT=<Qwen4-35B-A3B-Dflash2> bash qwen4/serve.sh   # single stream: DFlash2, 1 to 7
    MODE=agent MODEL=<checkpoint> bash qwen4/serve.sh    # one agent or chat app: MODE=mtp, 98k tokens, prefix caching

`<checkpoint>` is the published directory or a `-v2m` conversion; a `-v2` conversion serves `conc` and `dflash`.
Without `MODEL` and `DRAFT` the launcher takes `models/Qwen4-35B-A3B-HyperQwen` and `models/Qwen4-35B-A3B-Dflash2`
at the top of the checkout, the directories the [setup guide](../README.md#without-docker)'s `hf download` lines
make.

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
  same to the last bit with either block size (`repeat_check.py` with `COMPARE=`). The ring has a record for
  every draft row a step can have, so with the 63 rows of a step that copies (`KCOPY`, below) the block is 784
  tokens in `MODE=mtp` and 864 in `MODE=dflash`.
- `--max-num-batched-tokens`: a prompt is read in chunks of 2048 tokens in `MODE=mtp` and `MODE=dflash` at the
  mode's own KV cache size, of 1024 in `MODE=conc` (its KV cache takes what the card has) and with a larger `KVM`,
  and of 4096 with `HOST_KV`. On the 3090 with the defaults, 2048 against 1024: a prompt of 1,500 / 2,500 / 3,500
  tokens starts to answer after 0.27 / 0.45 / 0.62 s instead of 0.39 / 0.56 / 0.73 in `MODE=mtp`, and after 0.27 /
  0.44 / 0.61 s instead of 0.38 / 0.56 / 0.72 in `MODE=dflash`, with 0.3 GB more of the card in use at the peak
  (23,158 MiB against 22,864, and 23,264 against 23,000). The settings for long prompts leave less room. With
  `MML=32768 SEQS=4 KVM=1600000000` the card is at 23,926 MiB and 2048 still fits (`--max-num-batched-tokens 2048`
  at the end of the line: an 8k-token prompt starts after 1.40 s instead of 1.50 and a 26k one after 4.60 s
  instead of 4.95, at 24,116 MiB). With `MML=163840 SEQS=1 KVM=2200000000` it is at 24,150 MiB and the first
  request with 2048 runs out of memory. So the launcher keeps 1024 once `KVM` is above the mode's own.
  The chunk does not change how well a long prompt is read: over 344k tokens in windows of 4,095 the NLL per
  token is 1.9601 with 1024-token chunks, 1.9608 with 2048 and 1.9604 with 4096 (2048 against 1024, window by
  window: 0.0007 with a standard error of 0.0004). Single log-probs do move, by 0.1 nats on average, as with any
  other grouping of a step, so a greedy answer to a prompt longer than the old chunk can be worded differently
  than before; `--max-num-batched-tokens 1024` at the end of the line gives the old ones to the last digit.
- Prefill graphs. A prefill step above the largest captured CUDA graph runs without one, and starting it takes
  about 190 ms whatever its size. In `MODE=mtp` and `MODE=dflash` at the mode's own KV cache size the launcher
  captures prefill graphs up to 1,024 tokens (`prefill_cudagraph_capture_token_sizes`; up to 256 with a larger
  `KVM` and with `HOST_KV`, where the card is nearly full). On the 3090, one request at a time, a prompt of 285 /
  435 / 535 / 735 / 935 tokens starts to answer after 88 / 106 / 133 / 147 / 182 ms instead of about 210, for
  158 MiB of the card (23,220 MiB after the start in `MODE=mtp`). From 1,035 tokens on nothing changes, and
  graphs of 1,536 and 2,048 tokens gain nothing: such a step takes the GPU 270 and 340 ms with or without one.
  The text is read as well: NLL per token over 687k tokens in windows of 100 to 1,535 tokens, graphs up to 2,048
  against none at all, +0.0001 with a standard error of 0.0006. Single log-probs move, as with the chunk, so a
  greedy answer to a prompt of 257 to 1,024 tokens, or one whose last chunk has that size, can be worded
  differently than before.
  In `MODE=conc` a step that reads a new prompt holds the streams' decode rows too, so with many streams most
  steps with a prompt in them are prefill steps of a few hundred tokens. vLLM's own prefill graphs for 96
  requests are 27 sizes in steps of 8 that end at 192 tokens: a prompt of a hundred tokens or more put its step
  above them, and that step took 200 ms for every stream in it. At the mode's own KV cache size the launcher
  passes a coarser grid up to the 1,024-token step instead (21 sizes, 28 MiB less of the card: 24,036 MiB after
  the start). On the 3090, 96 streams with 190-token prompts run at 2,127 tok/s instead of 1,597 and get their
  first token after 0.28 s instead of 0.64; 64 streams with 440-token prompts at 1,932 instead of 1,601; with
  one-line prompts 2,857 to 2,879 instead of 2,808 to 2,812, the first token after 0.70 s instead of 1.09
  ([Results](results.md) has the table by prompt length). A prompt that arrives alone starts to answer after 74
  to 181 ms for 51 to 935 tokens. With a larger `KVM` (one long request) and with `HOST_KV` nothing changes.
- `MODE=conc` passes `--watermark 0.03`: vLLM keeps 3% of the KV cache's pages free when it admits a waiting
  request, so that the running ones can grow without one of them being preempted (its pages freed, its context
  read again). It acts only when the cache is nearly full. 96 streams with 444-token prompts run at 1,764 tok/s
  instead of 1,713 with 6 preemptions in two minutes instead of 87, and wait 2.9 s for their first token instead
  of 2.2 ([Results](results.md#streams-and-context)); with one-line prompts, staggered or not, and with 190-token
  prompts nothing moves. 6% gives no more. `-- --watermark 0` behind the line turns it off.
- `MODE=conc` passes `--prefill-schedule-interval 4`: while requests decode, the prompts that arrive are read in
  every fourth step, several in one step. A step that reads a prompt next to 96 decode rows takes about 51 ms
  where a decode step takes 31, and with requests arriving all the time every step was such a step. 96 streams
  whose requests arrive as the answers end run at 2,800 tok/s instead of 2,668 (answers of 256 to 768 tokens)
  and at 2,170 instead of 1,874 with answers of 32 to 96 tokens, and their first token comes no later
  ([Results](results.md#streams-and-context)). A prompt that arrives at an idle server is read at once, and so
  is a prompt that is longer than a step (1,024 tokens less the decode rows): it starts in the next step and is
  read in every step, as without the interval (`prefill-interval-chunks`: under vLLM's own rule it waits for
  its first chunk and for every one after it, and 12k-token prompts got their first token after 2.7 s instead
  of 2.3). An interval of 2 gives 2,785 and 2,084 tok/s, 8 no more than 4 with the first token 0.13 s later.
  The 96-stream figure above, whose requests start together, does not move, and neither do requests that wait
  for KV pages. `-- --prefill-schedule-interval 1` behind the line turns it off.
- PyTorch's allocator is left as it is. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` in front (compose
  passes it on) held 0.27 GB less of a 3090 Ti in `MODE=mtp` (PR #525). On our 3090 it was 0.04 GB less with the
  defaults and 0.08 GB more with `MML=32768 SEQS=4 KVM=1600000000`, where 2048-token chunks then ran out of
  memory while decoding, and with `MML=163840 SEQS=1 KVM=2200000000` the server's first request failed for lack
  of memory. vLLM refuses it next to a KV connector (`HOST_KV`).
- `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64`. The QSA indexer's 512 MB prefill workspace is not profiled and OOMs next
  to a full KV cache.
- `HQ_HC_INT8=1 HQ_EMBED_HOST=1`. int8 HC weights, and the NVFP4 embedding in pinned host memory.
- `LOW_RAM` (unset: by the host's free memory). The engine keeps the model's n-gram table in pinned host memory,
  reserving 32 GiB with the default allocator. A server then uses 36.5 GiB of host memory (48.5 with
  `HOST_KV=11`). `LOW_RAM=1` passes `--engram-config.disk_offload=true` to read the rows each step needs
  from the checkpoint file. This takes 4.5 GiB (5.8 during first-start compilation, 15.4 with `HOST_KV=11`).
  In auto mode, `serve.sh` selects disk reads and logs that choice when `MemAvailable` or the free memory
  within the container is below the budget. Start with 42 GiB, then add `HOST_KV` and the memory pinned by
  `HOST_CHATS`. With `HQ_MOE_MANAGED=1`, add 17 GiB for the host copy of the routed NVFP4 experts across all
  ranks (59 GiB without a host KV pool). The copy is needed even with disk reads. `LOW_RAM=0` keeps the table
  in memory. With either setting the gate's prompts give identical tokens and log-probs, QA is 65/65, and a 300k-token
  request returns the same 191 tokens. On the 3090 box (the checkpoint on an NVMe SSD), with the container held
  to the free memory of a smaller host:

  | free host memory | the table | one stream in `MODE=mtp`: prose / math / code | 96 streams in `MODE=conc` | a 300k-token prompt, `MODE=conc HOST_KV=11` |
  |---|---|---|---|---|
  | 63 GiB | in memory | 224 / 387 / 399 tok/s | 2,779-2,801 tok/s | first token after 58 s, then 149 tok/s |
  | 24 GiB | disk | 206 / 310-345 / 361-365 | | 86 s, then 134 tok/s |
  | 16 GiB | disk | 201 / 355 / 362 (a first start) | 2,300-2,327 | |
  | 12 GiB | disk | 202 / 340 / 358 | | |
  | 8 GiB | disk | 208 / 357 / 370 | | |

  One of the two prose runs at 24 GiB read 154 tok/s. With `LOW_RAM=1` set by hand and the whole box's memory
  free, so that the page cache holds the file, one stream costs the same (207-210 tok/s on prose against 228 in
  the same minutes), 96 streams lose 14-15%, and the 300k-token prompt starts to answer after 75 s. A slower disk
  than an NVMe SSD was not measured.

  To keep the table in memory with less free RAM on the Qwen4 PyTorch 2.14 stack, set
  `PYTORCH_ALLOC_CONF=pinned_max_round_threshold_mb:512` and leave `LOW_RAM` unset. PyTorch then skips
  power-of-two rounding for pinned allocations larger than 512 MiB. On two 12 GB RTX 3060 cards with TP2,
  this reduced shared host memory during generation from 32.31 to 19.38 GiB with the same FP8 table.
  With no host KV pool, this lowers the budget including startup headroom to 31 GiB, or 48 GiB with
  `HQ_MOE_MANAGED=1`. With `HOST_KV` the usual budget above still applies. These are estimates for the
  published NVFP4 checkpoint. Other expert formats and larger host allocations can need more memory.

  With other allocator options, add `pinned_max_round_threshold_mb:512` once as a comma-separated entry.
  PyTorch reads the first defined variable in the order `PYTORCH_CUDA_ALLOC_CONF`, `PYTORCH_HIP_ALLOC_CONF`,
  `PYTORCH_ALLOC_CONF`. The launcher leaves all three untouched. `LOW_RAM=0` and `LOW_RAM=1` still override
  the automatic choice. A 32 GiB machine may have less than 31 GiB free after the OS and other processes.
- `HQ_LM_SCREEN=1`. Vocabulary-sharded target heads use the normal tensor-parallel logits processor.
  An unsharded head reads a 4-bit plane of itself first and rescores only the rows that can reach
  the top K, so sampling is unchanged. It is a 0.5 GB copy of the head and cuts the sampling step on the GPU from
  0.67 to 0.43 ms at one token and 0.71 to 0.52 ms at MTP verify. It needs top_k <= 64 (the checkpoint's default
  is 20) or greedy decoding, and no logprobs, penalties or grammar; other requests get the full head.
- `HQ_PROMPT_LOGPROBS_CHUNK=128`. Prompt logprobs computed 1024 rows of logits at once, 0.5 GB; next to the
  screen that OOMed at 2.2 GB of KV cache and killed the engine.
- `HQ_W4='linear_attn\.(in_proj|out_proj)'` with `HQ_W4_SIDECAR`, when the sidecar exists. 0.5 ms off the
  single-token step, and 0.6 GB that goes to the KV cache.
- `TOOLS=1`. Tool calling: `--enable-auto-tool-choice --tool-call-parser qwen4 --tool-strict-level parameter`
  (`TOOL_PARSER` and `TOOL_STRICT` override, `TOOLS=0` turns it off). Requests without tools are not affected.
  `parameter` holds every call to its tool's schema; vLLM's default, `auto`, only the tools marked `strict: true`,
  and a forced call (`tool_choice` `required` or named) to a tool without parameters then gets invented arguments.
  `parameter` needs the xgrammar build `install.sh` makes from `qwen3.8/xgrammar/` (same tool-call format as the
  Qwen3.8 track): on the release a no-argument call can run to `max_tokens` and a string with `maxLength` decodes at
  ~7 tok/s. Without that build (a venv from before it, `XGRAMMAR=0`) `qwen3.8/xgrammar/check.py` fails at boot and
  the launcher keeps vLLM's default, with one line that says so.
  A tool without `parameters` takes any arguments; `"parameters": {"type": "object", "properties": {},
  "additionalProperties": false}` holds its calls to none.
- `HOST_KV=<GiB>` (off). The attention K/V of a context in that much pinned host memory, for contexts past the
  320k tokens that fit on the card: `VLLM_KV_CACHE_LAYOUT=BLNHC`, vLLM's `HiSparseConnector`, 4096-token prefill
  chunks, one request at a time with graphs for batches of up to 256 tokens, and in `MODE=mtp` up to 6 drafts
  (`K`, at most 8; [Long contexts](long-contexts.md)).
- `HOST_CHATS=<n>` (off; with `HOST_KV`, in `MODE=mtp`). The chats of the pool that left the card stay ready in
  host memory: the index of the pool's tokens and two GDN states a chat, through vLLM's `OffloadingConnector`
  next to the tier (`MultiConnector`, `PerGroupCPUOffloadingSpec`), with prefix caching on. Of twelve 40k-token
  chats that take turns, one that comes back has its first token after 0.34 s instead of 7.1 s
  ([Long contexts](long-contexts.md)).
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
  pages: [Streams and context](results.md#streams-and-context)), 80 and 2.0 GB with the int8 state alone. 128 sequences do not fit (graph capture OOMs at 2.8 GB of KV).
  With the bf16 state: 64 and 2.8 GB with int4 projections (93k tokens), else 2.2 GB (73k); there 72 streams
  preempt even at 2.9 GB, and without int4 2.4 GB does not start and 1.9 GB preempts at 48 streams (1600 tok/s).
- Throughput by streams, int8 state, on the full series: 16 1321-1324, 20 1457-1464, 24 1639, 32 1962-1964,
  48 2320-2322, 64 2652-2660, 96 2857-2879 tok/s. Before `MODE=conc` had its prefill graphs (the start of each
  request was a step without a graph): 16 1292-1308, 20 1409-1430, 24 1622-1629, 32 1911-1914, 48 2306-2315,
  64 2654-2655, 96 2811-2831. Before moe-share: 24 1550-1575, 48 2230-2250, 64 2560-2580, 80 2550,
  96 2710-2770. 48 was 2145 before kv-alloc-fastpath and the hot-swept int8 table, 96 was 2506-2600 before
  hc-mid-m, gemm-mid-m and sampler-raw. Before hc-large-m it stopped at ~2270 from 64 streams up: the HC down
  projection took 8 ms of a 38 ms step at 80 sequences.
- MTP and DFlash: the number of drafts of a step follows the request (`spec-adapt-k`). `K` is the most a step
  drafts (8 in `MODE=mtp`, 7 in `MODE=dflash`) and `ADAPT` what one more draft token costs relative to a step
  without drafts (0.15 and 0.065, from the step times in [Results](results.md#single-stream-by-workload)). A request starts at five drafts in `MODE=mtp` and
  seven in `MODE=dflash`, and is at its text's count within a few steps. `ADAPT=0` drafts `K` tokens in every
  step, and `K` is then 2 in `MODE=mtp`. No single count suits every text. With the MTP head, greedy, prose /
  math / code: K=2 231-233 / 332 / 344-346 tok/s, K=3 221-223 / 371-372 / 387-389, K=4 198-199 / 395-399 /
  407-411, K=5 203-204 / 396-398 / 399-400, K=6 181-182 / 393-394 / 391-393; by acceptance 230-231 /
  400 / 408.
  The graphs of the eight counts take 10 s and 0.61 GiB at boot (one count: 6 s and 0.46 GiB).
  With the MTP weights of before 2026-12-07 a third draft did not pay (2026-12-06, alternating boots: K=2 prose
  208-225 / math 293-306 / code 317-320, K=3 209-210 / 291-305 / 307-318).
- MTP and DFlash: an answer that repeats the request's own text is drafted from that text (`spec-lookup`,
  [Copies and edits](spec-lookup.md)). `LOOKUP` is how many tokens have to repeat before the text is drafted (16;
  `0` turns it off) and `KCOPY` the most draft rows of a step for a request that repeats its text (63, which is
  also the most a step verifies; `K` or less keeps every step at the drafter's count). The cost is KV cache: a
  page grows with `KCOPY` (10.7 MB at 63 rows in `MODE=mtp`, 5.0 at 24, 3.1 with `LOOKUP=0`), and a request holds
  a fixed number of pages for its recurrent state whatever its length. The default 700 MB hold 12,101 tokens in
  `MODE=mtp` and
  10,386 in `MODE=dflash` (27,679 and 19,005 with `LOOKUP=0`); at `MML=8192` 19,721 and 17,625 (37,281 and 29,239
  with `LOOKUP=0`, 30,996 and 24,401 with `KCOPY=24`, which has about two thirds of the speed on a long copy).
  With less than 325 MB of `KVM` per sequence (a running request holds 182 MB of it at 63 rows, whatever its
  length) the launcher leaves the rows out and says so: with `SEQS=8 KVM=1400000000` the 63 rows let 5 of 8
  requests run and made the others wait 3 to 7 s for their first token
  ([Copies and edits](spec-lookup.md#what-it-takes)).
  With `ADAPT=0` and with `HOST_KV` a step keeps the drafter's count: `MODE=dflash` then still takes the text
  into the drafter's seven slots, `MODE=mtp` does without.
- DFlash: `MODE=dflash` serves the same checkpoint (its MTP layer, if it has one, is not used) with the bf16 GDN state,
  `HQ_GDN_REPLAY=1` and the drafter named by `DRAFT`. The drafter runs on vLLM's FLASH_ATTN backend with a bf16
  cache of its own, which the speculative config has to say (`attention_backend`, `kv_cache_dtype`): the target's
  cache is fp8 on the sparse-attention backend.
  The drafter's projections are int8 (`HQ_DFLASH_W8=1`, which `serve.sh` sets; `HQ_DFLASH_W8=0` keeps them bf16) and
  its candidates come from the LM head's screen (`HQ_DFLASH_SCREEN=0` takes them from the whole head):
  `dflash2-draft-fast`, about 4% more tokens per second with the same drafts kept.
  The drafter's window of 2,048 tokens sits in the same KV cache: the default 700 MB hold 10,386 tokens of context
  (12,101 in `MODE=mtp`), and with `LOOKUP=0` 19,005 (27,679).
  vLLM's adaptive verification (`enable_adaptive_verification`), which would verify fewer rows where the drafter
  is unsure, is refused at boot: the PLE short-conv backend cannot trim a step's rows on the device.
- MTP: `HQ_GDN_REPLAY=1` makes drafts affordable. `HQ_MTP_VOCAB` cuts the draft head from 0.59 ms to a fraction of
  that. Graph capture sizes up to 256 keep short prefills in graphs, which takes TTFT from ~185 ms to ~80 ms
  (up to 1,024 at the mode's own KV cache size: Prefill graphs, above).
- `--no-enable-prefix-caching` by default in all modes. The int8 GDN state (`MODE=conc`) keeps a request's state in a
  form the prefix cache's block migration does not carry and refuses `--enable-prefix-caching` at boot. In
  `MODE=mtp` append `--enable-prefix-caching` to reuse a repeated prompt prefix (`gdn-replay-prefix-cache`): a cached
  41k-token prefix answers after 0.05 s instead of 5.5 s. Only prompt blocks are cached, so a follow-up turn reuses
  the earlier prompt, not the earlier answer, and the extra state blocks per request cost about 10% of the KV cache
  (112,646 instead of 125,850 tokens at `SEQS=8 KVM=1700000000 K=2 ADAPT=0`). `repeat_check.py` then sees the first run of a
  prompt longer than one GDN block (192 tokens at K=2, 256 at K=8) differ in its logprobs from the cached runs (the text does not).
  On the 3090 at the launcher's 1 to 8 drafts (`MML=32768 SEQS=4 KVM=1700000000`, `LOOKUP=0`) the cost is 18%
  (100,525 instead of 122,710 tokens), a 26k-token prompt answers after 0.12-0.13 s cached and 5.0-5.9 s cold, and
  `overlap_check.py` flags none of 26 answers while 142k of 202k prompt tokens come from the cache. A long
  prompt's cached answer can be worded differently from its cold one, which is the answer of a boot without the
  flag: the 26k-token prompt returns its three planted codes either way, as a numbered list when cached.
  `MODE=dflash` takes the flag too (`MML=16384 KVM=1200000000`: QA 65/65, none of 10 answers flagged, a 12k-token
  prompt after 0.27 s instead of 3.2 s, and on a cached prompt past its window the drafter has 0.40-0.49 of its
  drafts kept). With `spec-lookup` a page is three times the size, and the cache keeps a page of recurrent state
  for every page of a prompt: `MML=32768 SEQS=4 KVM=1600000000` then holds 56,772 tokens with the flag and 90,415
  without it (79,389 with `KCOPY=24`), `MODE=dflash` with `MML=32768 KVM=1500000000` 54,494 and 83,558 (73,361),
  and with `MML=16384 KVM=1200000000` 27,232. With Docker the flag follows `serve`, or goes in `SERVE_ARGS` with
  compose.
