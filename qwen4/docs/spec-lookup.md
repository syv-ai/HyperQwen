# Copies and edits

[← Qwen4-35B-A3B: setup](../README.md) · [Results](results.md) · [Long contexts](long-contexts.md) ·
[Serving](serving.md) · **Copies and edits** · [Docker](docker.md) · [Other cards](other-cards.md) ·
[Checkpoint](checkpoint.md) · [Stack](stack.md) · [Benchmarks](benchmarks.md) ·
[Tried and rejected](tried-and-rejected.md)

A file sent back with an edit, a passage quoted word for word, a table written out again with one column
changed: most of such an answer already stands in the request, and in `MODE=mtp` and `MODE=dflash` the server
drafts it from there (`spec-lookup`, on by default). One request at a time on the 3090 at 270 W, greedy, with
`bench/copy_bench.py` at `MML=8192`, decode tok/s:

| the answer | `MODE=dflash` | with `LOOKUP=0` | `MODE=mtp` | with `LOOKUP=0` |
|---|---|---|---|---|
| 220 lines of Python, sent back as they are (2,256 tokens) | 2,125 | 398 | 1,974 | 639 |
| the same with one comment line added | 2,048 | 391 | 1,925 | 645 |
| the same with an identifier renamed, an edit every few lines | 1,526 | 398 | 1,643 | 635 |
| 60 lines with that rename (662 tokens) | 1,547 | 667 | 1,569 | 660 |
| 60 lines of a README, sent back as they are | 1,900 | 657 | 1,732 | 609 |
| 166 lines with type hints added to every function | 1,258 | 685 | 1,170 | 655 |
| 140 lines of prose with the spelling fixed, an edit of a token or two per line | 1,151 | 377 | 1,502 | 615 |
| 40 JSON records with one field changed in some (2,839 tokens) | 1,275 | 687 | 1,150 | 642 |
| a paragraph quoted from a 200-line text, then explained | 333 | 288 | 344 | 338 |
| the board's rename in a 30-line file (212 tokens) | 946 | 734 | 754 | 624 |
| the board's prose / code / JSON, nothing to copy | 263 / 449 / 450 | 263 / 450 / 450 | 286 / 421 / 462 | 286 / 422 / 462 |
| HumanEval-164, mean of the problems' rates | 881 | 691 | 757 | 592 |
| GSM8K-200 | 545 | 547 | 470 | 473 |
| 200 prompts with nothing to copy (`bench/al3.py`) | 228 | 230 | 254 | 256 |

A HumanEval answer repeats the signature and the docstring of its prompt, which is where its tokens per step go
from 6.8 to 9.7 (`MODE=dflash`) and from 6.3 to 8.7 (`MODE=mtp`). An answer with nothing to copy pays for the
two kernels and the scheduler's look at its text, 0.02 to 0.06 ms a step: the board's three, GSM8K and the 200
prompts.

A draft is kept only where it is the target's own token, so the lookup changes how fast an answer comes and
not what the model writes: each of the copy tasks came back with the same lines in all four columns. As with
any other number of drafts in a step, an answer can part from the `LOOKUP=0` run's at a token whose two best
candidates are close, because a step with other rows rounds differently: 20 of the 164 HumanEval answers and 2
of the 200 GSM8K answers did. The same problems get solved within one: 152 of 164 with it and 153 without in
`MODE=dflash`, 152 and 151 in `MODE=mtp`; 196 of 200 both ways in `MODE=dflash`, 194 in `MODE=mtp`.

Two requests at a time that both copy the 220 lines get 1,244 and 1,367 tok/s in `MODE=dflash` (1,314 and 1,170
in `MODE=mtp`). With the settings for long requests (`MML=32768`, below) a file of 1,100 lines and 8,567 tokens
comes back at 2,081 tok/s in `MODE=dflash` and 2,012 in `MODE=mtp`, and with the rename at 1,923 and 1,831.

## What it does

The worker looks, after every step, for where the request's text goes on: behind the latest earlier occurrence
of its last 16 tokens (`LOOKUP`). The tokens that stand there are the next step's drafts. They cost a verify row
each and nothing else, so a step can carry many more of them than a drafter makes: 63 (`KCOPY`) instead of the
MTP head's eight or DFlash2's seven.

An edit breaks the repeat, and by that rule it would take 16 tokens to find the text again. The copy goes on
sooner, a few tokens to the left or right of where it was: after a break, four tokens that repeat within 48
tokens of the place the text had reached are enough. And where the text and the drafter propose different
tokens, one of the two is wrong, the drafter because it copies less well than a copy does, or the text because
the request changes it there. A step's drafts are then the drafter's with the text behind them, from the place
the drafter's last tokens lead to (the drafter writes the edit and the copy goes on behind it), or the text's
alone once the text was right where the two differed.

How many rows a step gets is the scheduler's choice, per step, from each request's own text: 24 or 63 rows while
the request is in a repeat that pays, the drafter's count otherwise. What pays follows from how long the
request's repeats have been running between two edits: a step of R rows on a text that goes on with chance p per
token keeps p + p² + … + p^R of them, and the count with the most tokens per unit of time is drafted. A request
whose text only happens to repeat (a common phrase) has to stay on a source twice as long each time before its
steps get more rows again. Requests that share a step share its count, so a step has the many rows only when
every request in it is copying.

## What it takes

- **KV cache.** A request's recurrent state keeps a record of every draft row of its last step, and every page
  of the KV cache has that state's size: 9.5 MB with 63 rows instead of 3.1. A request holds a fixed number of
  such pages whatever its length, so the same `KVM` holds fewer tokens. The default 700 MB hold 12,101 tokens in
  `MODE=mtp` and 10,386 in `MODE=dflash` (27,679 and 19,005 with `LOOKUP=0`), which is still the two requests of
  4,096 tokens the modes ship with; at `MML=8192` it is 19,721 and 17,625 (37,281 and 29,239). `KCOPY=24` gives
  most of it back (30,996 and 24,401 at `MML=8192`), `LOOKUP=0` all of it; a larger `KVM` buys it instead. The
  settings for long requests hold 90,415 tokens in `MODE=mtp` (`MML=32768 SEQS=4 KVM=1600000000`) and 83,558 in
  `MODE=dflash` (`MML=32768 KVM=1500000000`), and one request of 163,840 tokens still fits in `MODE=mtp`
  (`MML=163840 SEQS=1 KVM=2200000000`: 167,936 tokens, 175,400 with `KCOPY=24`).
- **Card memory.** 0.33 to 0.36 GiB more than without it (the CUDA graphs of the two row counts and the buffers
  of a 64-row step).
- **Start.** 4 to 7 s longer (the same graphs).
- **Prefix caching** (`--enable-prefix-caching`) caches whole pages of a prompt, and a page now holds 784 tokens
  in `MODE=mtp` and 864 in `MODE=dflash` (256 and 272 with `LOOKUP=0`): a prompt that is asked again reuses its
  first pages and reads at most that many tokens again. The 220-line request sent a second time starts its
  answer after 0.2 s instead of 0.6. The flag keeps a page of recurrent state for every page of a prompt, at
  the size above: with it the settings for long requests hold 56,772 tokens in `MODE=mtp` and 54,494 in
  `MODE=dflash`, which is one request of 32,768 tokens and what the cache keeps of the one before (79,389 and
  73,361 with `KCOPY=24`).

## Settings

In front of the serve line, as `MODE`:

| | |
|---|---|
| `LOOKUP=16` | the tokens a request has to repeat before its text is drafted; `0` turns it off |
| `KCOPY=63` | the most draft rows of a step for a request that repeats its text, up to 63. `KCOPY=24` keeps most of the KV cache and about two thirds of the speed |

With `ADAPT=0` (the same number of drafts in every step) and with `HOST_KV` a step keeps the drafter's count;
`MODE=dflash` then still takes the text into the drafter's seven slots, `MODE=mtp` does without. Under the
launcher it is `HQ_SPEC_LOOKUP=match[:drafter[:rows]]` next to `num_speculative_tokens`, which becomes the most
rows of a step (`vllm/v1/core/sched/hq_spec_adapt.py`).

## Limits

- 63 draft rows a step: the sparse attention's index kernel takes 64 rows of one request on this card.
- Sampled requests (a temperature above 0) take the text in `MODE=mtp`, where a draft is a proposal like any
  other. In `MODE=dflash` the drafter hands the probabilities of its drafts to the rejection sampler, and a copied
  token has none: there the text is drafted for greedy requests only.
- Two requests at a time get the many rows while both are copying. A request that copies next to one that
  writes something new keeps the drafter's count (in `MODE=dflash` with its text in the drafter's seven slots).
- An edit at the start of every line is slower with the lookup than without it, because a step gets its rows
  for a repeat that breaks at the next line. The 220 lines sent back four spaces deeper run at 362 tok/s in
  `MODE=dflash` and 549 in `MODE=mtp` (397 and 633 with `LOOKUP=0`), with `# ` in front of every line at 366 and
  580 (408 and 641); 60 lines indented at 660 and 630 (667 and 664). Where only a block of the file is indented
  the rest still copies: 1,154 and 1,232 tok/s (381 and 629).
- An answer that copies nothing but whose own lines resemble each other can get rows that keep little: one of
  the two code prompts of `bench/al_eval.py`, a class with methods that look alike, runs 6% slower in
  `MODE=dflash` (the two together 415 to 417 tok/s against 426 to 431).

## Checks

`bench/test_spec_lookup.py` (on a GPU) compares the two kernels with a plain model of the rule over random
histories and fifty-odd cases with a known answer; `bench/test_spec_adapt.py` (CPU) covers the scheduler's rule;
`bench/test_serve_defaults.sh` the launcher's settings; `bench/copy_bench.py` measures the tasks of the table on
a running server.
