# Reproductions

Other people's hardware, running this stack. The write-ups in this folder are
full reproductions; the list below collects the shorter reports from issues.

[← back to the main README](../../README.md)

- [native-3090.md](native-3090.md) — the reference bare-metal 3090 run
  (Python 3.14, no container): hardware table, README-parity benches, needle
  recall, the prompt-shape finding
- [turing-0.33.md](turing-0.33.md) — native vLLM 0.33.0 on two modified 22 GB
  RTX 2080 Ti cards: one- and two-GPU benchmarks, graph and GDN comparisons,
  FP8 KV capacity, and functional checks after the upstream and moderator merges
- [turing-0.33-premerge.md](turing-0.33-premerge.md) — archived initial Turing
  measurements, version comparisons and source-isolation experiments
- [../ubuntu-3090.md](../ubuntu-3090.md) — the later campaign on that same box:
  the offload-fix control arm, retention bisection, the MAX_SEQS ladder, and the
  batch arm only a headless box can run
- [../wsl2-4090.md](../wsl2-4090.md) — RTX 4090 under Windows 11 / WSL2, the
  cross-platform half of the same campaign
- [cmp-170hx-64gb.md](cmp-170hx-64gb.md) — the third sm80 box the README asked for:
  unlocked CMP 170HX 64 GB, Docker, vLLM 0.27.1 AND 0.29.0. The #72/#98 fault did
  not reproduce on either image (including a stock positive control and the
  maintainer's closing protocol past the 24-request boundary on main), plus the two
  boot-log lines the thread asked for and a 0.29.0 harness row
- [5070ti-16gb-tp2.md](5070ti-16gb-tp2.md) — 2x RTX 5070 Ti 16 GB (sm120, Blackwell, TP=2), Docker, SPEC=mtp CTX=huge, 762k-token KV pool, ~75-80 tok/s decode at C1-C8
- [a5000-230w.md](a5000-230w.md) — RTX A5000 24 GB (sm86) at a 230 W cap: the
  1× batch profile, the first 4× TP4 at 150k (0.28 and 0.29 tied within noise —
  the 0.28→0.29 regression is 1M-specific) and at 1M (0.29 regresses −10 to
  −22 %), the 24 GB mamba-align ceiling (~16–32k per single request) and the
  cudagraph-64 capture OOM, plus a **0.30 follow-up: the 1M regression is
  unchanged on vLLM 0.30, 1× stays GO** and a **TP=2 all-reduce-count test: TP2
  is worse than TP4 (−22 to −34 % prefill, −53 % C8, grows with size) and cannot
  hold 1M on 24 GB (~860k)** — so the regression is a 1M-profile effect, not an
  all-reduce-count effect — consolidates the #228 / #229 field reports
- [3070m-16gb-tp2.md](3070m-16gb-tp2.md) — 2x Dicasver RTX 3070M 16 GB (GA104M, sm86, TP=2), no P2P
  (`CNS`), PCIe 3.0 x8, 115 W fixed by the vBIOS, Docker on a Proxmox host: setups A-E. B 103.3 tok/s C1
  greedy, D 98.8 with a 382,914-token pool; A does not boot as shipped (out of memory in CUDA-graph capture;
  capping capture at 16, the A5000 report's workaround, boots but runs out of memory at 64 concurrent requests)
  and needs `GPU_UTIL=0.90` (740 tok/s decode at 64 concurrent)
- [3070m-16gb-tp4.md](3070m-16gb-tp4.md) — 4x Dicasver RTX 3070M 16 GB (GA104M, sm86, TP=4), no P2P
  (`CNS`), PCIe 3.0 x8, 115 W fixed by the vBIOS, Docker on a Proxmox host: a data point for "Four Ampere cards",
  setups A-E plus the TP=2 to TP=4 scaling on the same cards (+12-41% decode, 3x the pool). D 138.9 tok/s
  C1 greedy with a 1,164,572-token pool, E a 1,993,718-token pool; A needs `GPU_UTIL=0.90` (out of memory in
  the JIT kernel warmup as shipped), then 833 tok/s decode at 64 concurrent

## Results from other hardware

Community reproductions of the single-user headline number, harness runs first.
`bench/run_benchmarks.sh single`, greedy, second run (the first reads low):

**Set the power limit before you compare anything.** Every number in this repo
is an RTX 3090 at 250 W, and on this card that is not a soft preference. A
sustained-load ladder from [#62](https://github.com/syv-ai/HyperQwen/issues/62)
(14 minutes per cell, same service): 200 W gives 57.5 tok/s at 781 MHz, 250 W
gives 85.6 at 978 MHz, and 280 W gives 86.7 — it hits 90 °C within two minutes,
pins the fan at 100% and throttles back to the same throughput. Prefill loses
about the same third at 200 W. So a quiet home box capped at 200 W is measuring
its power cap rather than this stack, and nothing above 250 W is worth the
noise.

**"Nothing above 250 W" is a sustained-load statement, and a harness cohort is
not sustained load.** The 280 W cell above is flat because 14 minutes of it
reaches 90 °C and throttles back. A WSL2 3090 running the harness at its stock
370 W cap measured C1 greedy decode at 125.9 tok/s against 110.7 at a hard
250 W (+14%), drawing 312-354 W in short bursts that never get hot enough to
throttle ([#156](https://github.com/syv-ai/HyperQwen/issues/156)). Both
readings are correct and they do not contradict each other: a benchmark cohort
is minutes of burst, a served box is hours of sustained decode. Every number in
this repo is at 250 W because that is what a box in service can hold; if you
compare against one of them, cap yours too, or you are measuring headroom you
will not have in production.

| card | power | C1 decode | notes | source |
|---|---|---|---|---|
| RTX 3090 (reference) | 250 W | 133 tok/s | pool 57,669 tok, ppl 8.09 | [main README](../../README.md) |
| RTX 4090 | 450 W | **135.5 tok/s** | pool 57,669 and ppl 8.0921 reproduce exactly; no-spec control 60.3 (DFlash2 worth 2.31x); +1.9% from ~8% more bandwidth — batch-1 decode is bandwidth-bound, the extra compute has nothing to bite on | [#32](https://github.com/syv-ai/HyperQwen/issues/32) |
| 2x RTX 3090 NVLink (TP=2) | 250 W | **182.8 tok/s** | setup B, greedy, GSM8K 0.965 over 200. Two arms, one variable: 171.8 with `--disable-custom-all-reduce` (NCCL carrying the collectives), 182.8 with custom all-reduce working, which on this box needs `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False` -- the CUDA-graph capture crash at `custom_all_reduce.cuh:164 'invalid argument'` is gotcha 3, not NVLink. 3.32 tok/step in both arms | [#159](https://github.com/syv-ai/HyperQwen/issues/159), [#163](https://github.com/syv-ai/HyperQwen/issues/163) |
| RTX 3090, Windows 11 / WSL2 | 250 W | 110.7 tok/s | setup B, greedy, `tok/step` 3.28 — the reference profile's own acceptance, so this is the WSL2 tax on step *time*, not on the drafter. 125.9 at the card's stock 370 W cap, which is a burst effect: see the power note below | [#156](https://github.com/syv-ai/HyperQwen/issues/156) |
| RTX 4080 Super 32 GB (sm89), WSL2 | 250 W | 115.2 tok/s | setup B, greedy, GSM8K 0.960 over 200; a clamshell memory-modded board (the stock SKU is 16 GB, which this stack does not fit), confirmed by the reporter with `nvidia-smi` and the startup log | [#149](https://github.com/syv-ai/HyperQwen/issues/149) |
| RTX 4080 Super 32 GB (sm89), native Debian | 250 W | 118.8 tok/s | setup B (`SPEC=dflash2 PREFIX_CACHE=1`), greedy (124.1 at the default temperature), `tok/step` 3.11 / 3.27, GSM8K 0.965 over 200, main at 3acb93f (vLLM 0.30), Docker on Debian 13.7, driver 610.43.02 / CUDA 13.3. A 32 GB board as reported (the stock SKU is 16 GB). The row above is a different board under WSL2 on an older image, so the two are not a native-vs-WSL2 pair. Decode aggregate, greedy: C2 230.9, C4 435.3, C8 532.3; mean TTFT 245 ms at C1, 2.2 s at C8 | [#297](https://github.com/syv-ai/HyperQwen/issues/297) |
| 2x RTX 3060 12 GB (TP=2), setup D | 170 W stock (draws ~135) | 59.1 tok/s | the first 12 GB-card harness row: `SPEC=mtp CTX=long`, greedy (52.9 at the default temperature), `tok/step` 3.01, GSM8K 0.965 over 200. About 60% of a 3090 on the same setup (98.0): acceptance is normal, the gap is the PCIe all-reduce on every layer. That is vLLM 0.28; re-run on 0.29 it reads 58.3 greedy and 58.2 at the default temperature (tok/step 2.96 / 3.01), with the per-card KV pin lowered by ~105 MiB to boot. Run with `MAX_SEQS=1`, so only its C1 row is a measurement | [#68](https://github.com/syv-ai/HyperQwen/issues/68) |
| RTX 3090, setup D on vLLM 0.29 | 250 W | 95.4 tok/s | `SPEC=mtp CTX=long`, greedy (89.8 at the default temperature), `tok/step` 2.62, GSM8K 0.955 over 200. Two runs on one boot: the same harness uncapped (420 W) reads 99.4, +4%, the burst effect in the power note above. Docker image at 1cf8665 | [#192](https://github.com/syv-ai/HyperQwen/issues/192) |
| RTX 3090, `SPEC=dflash2 CTX=long` | 250 W | 113.4 tok/s | greedy (120.3 at the default temperature), `tok/step` 3.23 / 3.27, GSM8K 0.960 over 200, Docker at 73fd65d (vLLM 0.29). This profile is int8 KV on `TRITON_ATTN` (the launcher's DFlash2 long-context arm), not setup D's fp8 | [#194](https://github.com/syv-ai/HyperQwen/issues/194) |
| 2x RTX 3060 12 GB (TP=2), setup D, a second box | 170 W | 62.4 tok/s | greedy (56.7 at the default temperature), `tok/step` 2.73 / 2.58, GSM8K 0.955 over 200, vLLM 0.29 at 1cf8665. Peer-to-peer enabled by a community-patched driver (aikitoria's open-gpu-kernel-modules) but custom all-reduce off, `VISION=1`, `MAX_SEQS=4`, `GPU_UTIL=0.89`, `MAX_LEN=131072`: not the same launch as the row above, so read the +7% loosely | [#205](https://github.com/syv-ai/HyperQwen/issues/205) |
| 4x RTX 3060 Ti 8 GB (TP=4), setup E | 110 W/card | 118.1 tok/s | the only official profile that boots on 4x8 GB: `SPEC=dflash2 CTX=huge` at the launcher's own settings (380,218-token pool), greedy, `tok/step` 3.50 (113.9 / 3.45 at the default temperature), GSM8K 0.955 over 200. C8 lost 3/8 requests at the default temperature and 1/8 greedy. A, B, C and D all ran out of memory at startup; the adapted profiles that booted, and what each needed, are in the issue | [#210](https://github.com/syv-ai/HyperQwen/issues/210) |
| CMP 170HX 64 GB unlocked (sm80) | 180 W pinned | **164.7 tok/s** | setup B (`SPEC=dflash2 CTX=fast`), greedy (155.3 at the default temperature), `tok/step` 3.38, vLLM 0.29.0 at da8a8e9, Docker. At the pin this is a power-capped number (see the note above), yet still 3090-class. Also the #72/#98 non-repro on this card, the stock-image positive control, and the boot-log lines from the thread: [cmp-170hx-64gb.md](cmp-170hx-64gb.md) | this write-up |
| 2x RTX 3090 (TP=2), no NVLink, peer-to-peer by a patched driver | 420 W (uncapped) | 90.9 tok/s | setup D as shipped: greedy (80.5 at the default temperature), `tok/step` 2.73 / 2.53, GSM8K 0.950 over 200, vLLM 0.29 at 1cf8665. The same profile with `EXTRA_ARGS="--attention-backend TRITON_ATTN --kv-cache-dtype int8_per_token_head"` reads **156.0** greedy (146.2 default) at the same `tok/step` 2.59 / 2.57, so the gap is the fp8/FlashInfer path's step time, not the drafter (~31 to ~18 ms per step). `SPEC=dflash2` on the same box, 170.6 greedy / 166.9 default at 3.40 / 3.41, GSM8K 0.960. Uncapped, so read it against other uncapped rows | [#217](https://github.com/syv-ai/HyperQwen/issues/217) |
| 2x RTX 3080 20 GB (memory-modded, TP=2) | 220 W | 117.8 tok/s | `SPEC=dflash2 CTX=long` (int8 KV on `TRITON_ATTN`), greedy (114.8 at the default temperature), `tok/step` 3.28 / 3.25, GSM8K 0.970 over 200, on a third-party finetune (`ukisai/Swift-1.5-Qwen3.8-27b-W4A16-AutoRound`) with the stock DFlash2 drafter. Native Fedora, Docker, vLLM 0.29 at 1cf8665. `CTX=fast` read 122.0 greedy in one indicative run | [#216](https://github.com/syv-ai/HyperQwen/issues/216) |
| 2x RTX 3080 20 GB (memory-modded, TP=2), no P2P, base checkpoint | 220 W | 147.3 tok/s | setup B (`SPEC=dflash2 PREFIX_CACHE=1`, `CTX=fast`) on `dbirks/Qwen3.8-27B-W4A16-AutoRound`, greedy (141.6 at the default temperature), `tok/step` 3.34 / 3.25, GSM8K 0.960 over 200, Docker at 3acb93f (vLLM 0.30) in a Proxmox LXC, driver 615.71.09. `NCCL_P2P_DISABLE=1` and `--disable-custom-all-reduce`, KV pool 240,298 tokens. Decode aggregate, greedy: C2 246.6, C4 354.9, C8 441.5. The same cards as the row above, but the checkpoint, commit and vLLM version all differ, so the gap is not attributed to any one of them. The issue also has a `SPEC=mtp` 128k-prompt comparison of `FLASH_ATTN` bf16 KV against `TRITON_ATTN` int8 KV on that box | [#304](https://github.com/syv-ai/HyperQwen/issues/304) |
| RTX 5090 (sm120, Blackwell) | 400 W | **212.8 tok/s** | setup E (`CTX=huge`), single, Docker compose on CachyOS, driver 615.71.09 / CUDA 13.4, main at d5e2a01 (vLLM 0.30). Greedy (204.9 at the default temperature), `tok/step` 3.34 / 3.28, GSM8K 0.960 over 200. The first Blackwell row and the first above 200 tok/s at C1. Cohort ladder, greedy decode aggregate: C2 383.9, C4 781.2, C8 1,609.7 tok/s (e2e 340.5 / 348.9 / 394.5); mean TTFT 69 ms at C1 and about 4.2 s at C4, 8.1 s at C8 (the C4/C8 TTFT is the prefill queue of a huge-context profile, not a stall). Power is 400 W, not 250 W, so it is a headroom number: read it against the uncapped rows and against the power note above, not against the 3090 at 250 W. The reporter's follow-up confirms the settings (`SPEC=dflash2`, `PREFIX_CACHE=1`, `CTX=huge`, so KVarN `k4v2_g128` with the mamba align cache) and that 400 W is this card's **minimum** power limit (`nvidia-smi -pl 250` is refused: "should be between 400.00 W and 600.00 W"), so there is no 250 W run to ask for. The same box on a second configuration, `DFLASH_TOKENS=15` and `MAX_LEN=261744` with a hand-set `KV_MEM` of 5,798,205,824 bytes: C1 greedy 211.0 tok/s (192.3 at the default temperature), `tok/step` 3.63 / 3.35, GSM8K 0.950 over 200, C8 greedy decode 1,326.7 tok/s; that is about 26.5-27.5 GB in use with room left, and the reporter needed to override the launcher's pinned pool constant on a 32 GB card to get it to boot | [#247](https://github.com/syv-ai/HyperQwen/issues/247) |
| RTX 3090, 2x (TP=2), peer access and interconnect not stated | 250 W | 176.8 tok/s | setup B (`SPEC=dflash2 PREFIX_CACHE=1`, `MAX_LEN=262144`, `VISION=1`), greedy (166.1 at the default temperature), `tok/step` 3.62 / 3.40, Ryzen 9 5950X, driver 615.71.09 / CUDA 13.0, Docker, main at e1459c7. `--disable-custom-all-reduce`, so NCCL carries the collectives: read it against the 171.8 NCCL arm in the NVLink row above, not the 182.8 one. Decode aggregate, greedy: C2 317.5, C4 449.9, C8 614.0. No GSM8K line was reported | [#256](https://github.com/syv-ai/HyperQwen/issues/256) |
| RTX L40S 48 GB (sm89) | 350 W (the card's stock limit) | 150.4 tok/s | setup B (`SPEC=dflash2 PREFIX_CACHE=1`), greedy (133.9 at the default temperature), `tok/step` 3.46 / 3.08, GSM8K 0.965 over 200, main at e1459c7 (vLLM 0.30), Docker on Rocky 10. Decode aggregate, greedy: C2 278.2, C4 482.5, C8 792.9. The same box on setup E (`CTX=huge`): 133.3 greedy (129.7 default), 3.26 / 3.12, GSM8K 0.955, C8 mean TTFT 5.7 s (the huge-context prefill queue); on setup D (`SPEC=mtp CTX=long`): 106.8 greedy (105.6 default), 2.66 / 2.63, GSM8K 0.955. Not the stock launch: `GPU_UTIL=0.96`, `MAX_SEQS=16`, `VISION=1` with offload, `--max-num-batched-tokens 4096`. A second, smaller card sits in the box, so this is the case behind [#258](https://github.com/syv-ai/HyperQwen/issues/258) | [#257](https://github.com/syv-ai/HyperQwen/issues/257), [#253](https://github.com/syv-ai/HyperQwen/issues/253), [#252](https://github.com/syv-ai/HyperQwen/issues/252) |
| RTX PRO 4000 Blackwell SFF 24 GB (sm120) | 70 W (the SKU's default) | 60.1 tok/s | setup D (`SPEC=mtp CTX=long`), greedy (59.4 at the default temperature), `tok/step` 2.60 / 2.59, GSM8K 0.965 over 200, main at e1459c7. Bare-metal venv on Ubuntu 26.04, driver 595.91.07, torch 2.13.0+cu130. Decode aggregate, greedy: C2 121.4, C4 213.6, C8 331.5; mean TTFT 233 ms at C1, 1.2 s at C8. The first 70 W card in the table, so the power note above does not apply: 70 W is what this card is | [#266](https://github.com/syv-ai/HyperQwen/issues/266) |
| 2x RTX 3060 12 GB (TP=2), a fourth box, x16 + x4 | 100-170 W per card (ladder in the list below) | 64.5 tok/s at 170 W | `SPEC=mtp CTX=long`, `MAX_LEN=131072`, `MAX_SEQS=4`, `GPU_UTIL=0.89`, greedy (60.2 at the default temperature), `tok/step` 2.64 / 2.50, GSM8K 0.950 over 200, main at d5e2a01, Ubuntu 26.04 VM on Proxmox, driver 580.178.04. C1 reads 63.9 greedy at 100 W: see the ladder, power is not what limits this pair | [#255](https://github.com/syv-ai/HyperQwen/issues/255) |
| 2x RTX 3080 20 GB (memory-modded, TP=2), no P2P, a second box | 250 W | 126.9 tok/s | setup B (`SPEC=dflash2 PREFIX_CACHE=1`, `CTX=fast`, `MAX_SEQS=8`) on the repo-default `dbirks/Qwen3.8-27B-W4A16-AutoRound`, greedy (122.1 at the default temperature), `tok/step` 3.43 / 3.22, GSM8K 0.960 over 200. Ubuntu 24.04, driver 595.71.05, Docker; `NCCL_P2P_DISABLE=1` and `--disable-custom-all-reduce`. Decode aggregate, greedy: C2 229.4, C4 279.3, C8 366.0; mean TTFT 171 ms at C1, 815 ms at C8. The commit and vLLM version were not stated, so this row is not set against the 147.3 of the same cards in the row above. Setup note from the thread: get.docker.com wrote a Debian Trixie repo on Ubuntu 24.04 (a Docker script issue, not this repo's) | [#350](https://github.com/syv-ai/HyperQwen/issues/350) |
| RTX PRO 6000 Blackwell 96 GB (sm120), shared card | 300 W (half the card's 600 W default), memory clock +21% | **239.8 tok/s** | setup B (`SPEC=dflash2 PREFIX_CACHE=1`, `CTX=fast`), greedy (232.6 at the default temperature), `tok/step` 3.40 / 3.32, GSM8K 0.960 over 200, image `sha-969ed21` (vLLM 0.31), driver 615.71.09, Unraid 7.2.8, `docker run` with `GPU_UTIL=0.50` because ~31 GB of the card held other idle services. Decode aggregate, greedy: C2 389.1, C4 573.9, C8 732.6. A memory overclock and a 300 W cap: read it as this card's number, not against the 250 W rows. The issue also has four 262,144-token tiers at an equal ~24-25 GiB KV budget (bf16 / int8 + Triton / setup D fp8 / dflash2 with fp8 KV on FlashInfer forced through `EXTRA_ARGS`). On sm120 the shipped `CTX=long` falls back to int8 on `TRITON_ATTN` (the FA2 fp8 plugin is built for sm86 only, and pth-flash-attn ships SASS for sm80/86/89 with no PTX, so neither runs on sm120) and pays 2.6x on 100k prefill (929 against 2,393 tok/s); the forced fp8/FlashInfer dflash2 tier kept bf16-level speed with 1.6x the bf16 pool and passed the reporter's quality battery, but it is not a launcher profile. Stock `vllm/vllm-openai:v0.28.0` with the official FP8 checkpoint and MTP read 82.8 tok/s C1 at the default temperature on the same harness | [#348](https://github.com/syv-ai/HyperQwen/issues/348) |
| A800 80 GB PCIe (sm80) | 300 W (the card's default limit) | **194.9 tok/s** | setup B as shipped (`SPEC=dflash2 PREFIX_CACHE=1`, `CTX=fast`, 8 slots), greedy (183.8 at the default temperature), `tok/step` 3.22 / 3.08, GSM8K 0.975 over 200. Docker on BigCloud Enterprise Linux 21.10 (openEuler-based), driver 595.84, image `ghcr.io/syv-ai/hyperqwen:latest` at digest `f85eaf4d52b7` (vLLM 0.31.0; host checkout 63f7581). Decode aggregate, greedy: C2 366.3, C4 613.5, C8 688.5; mean TTFT 130 ms at C1, 1.76 s at C8 (queue time at the 8-seat pool). The KV pool stays at the pinned 24 GiB-card constant (5.58 GiB), so at setup B the extra memory buys nothing, only the compute and bandwidth show. An sm80 card with healthy DFlash2 acceptance and no speculation fault in this run | [#367](https://github.com/syv-ai/HyperQwen/issues/367) |
| 2x RTX 3070M 16 GB (Dicasver, GA104M laptop chip on a desktop board, sm86, TP=2), no P2P, PCIe 3.0 x8 | 115 W (fixed by the vBIOS; 105-109 W average under load) | 103.3 tok/s | setup B (`SPEC=dflash2 PREFIX_CACHE=1`, `CTX=fast`), greedy (96.7 at the default temperature), `tok/step` 3.31 / 3.17, GSM8K 0.965 over 200, image `ce9615c` (vLLM 0.31.0), driver 580.142, Docker on a Proxmox VE host. `NCCL_P2P_DISABLE=1` and `--disable-custom-all-reduce` (`CNS` between the cards). C 104.6, D 98.8 (KV pool 382,914), E 93.9 (565,472) greedy at C1; decode aggregate on B, greedy: C2 182.6, C4 241.8, C8 306.9. Full ladders: [3070m-16gb-tp2.md](3070m-16gb-tp2.md) | [#388](https://github.com/syv-ai/HyperQwen/issues/388) |
| 4x RTX 3070M 16 GB (Dicasver, GA104M laptop chip on a desktop board, sm86, TP=4), no P2P, PCIe 3.0 x8 | 115 W (fixed by the vBIOS; 77-81 W average under load) | 127.2 tok/s | setup B (`SPEC=dflash2 PREFIX_CACHE=1`, `CTX=fast`), greedy (128.5 at the default temperature), `tok/step` 3.12 / 3.25, GSM8K 0.960 over 200, image `ce9615c` (vLLM 0.31.0), driver 580.142, Docker on a Proxmox VE host. `NCCL_P2P_DISABLE=1` and `--disable-custom-all-reduce` (`CNS` between every pair). C 129.7, **D 138.9** (KV pool 1,164,572, GSM8K 0.951 over all 1,319), E 128.0 (1,993,718) greedy at C1; decode aggregate on B, greedy: C2 211.4, C4 285.1, C8 343.6. 1.23x (B) to 1.41x (D) the same cards at TP=2. Full ladders: [3070m-16gb-tp4.md](3070m-16gb-tp4.md) | [#389](https://github.com/syv-ai/HyperQwen/issues/389) |
| RTX 3090, setup D, driver 610.57 / CUDA 13.3, with gpu-unlock | 250 W | 89.6 tok/s | `SPEC=mtp CTX=long`, greedy (85.5 at the default temperature), `tok/step` 2.64 / 2.54, GSM8K 0.960 over 200, main at 95ac251, Ubuntu 26.04, default container. C8 541.3 greedy. The reporter's follow-up in the thread ran the same profile with gpu-unlock off: greedy C1 88.7, C2 173.6, C4 317.0, C8 452.2, so the unlocked rows above are +1.0%, +0.3%, +5.2% and +19.7% (one run each; C1 and C2 are inside the run-to-run spread). On `SPEC=dflash2 DFLASH_TOKENS=15` the same follow-up read greedy C1 126.6 unlocked against 132.3 locked (-4.3%) and C8 642.6 against 598.4 (+7.4%). gpu-unlock is a third-party out-of-tree driver module and this repo neither ships nor tests it | [#402](https://github.com/syv-ai/HyperQwen/issues/402) |
| 2x RTX 3090 (TP=2), setup D, aikitoria P2P driver, with and without gpu-unlock | 250 W | 152.0 tok/s | `SPEC=mtp CTX=long`, `--disable-custom-all-reduce`, greedy (156.2 at the default temperature), `tok/step` 2.61 / 2.61, main at ce9615c, driver 595.104 / CUDA 13.2, podman on openSUSE Tumbleweed, blower cards that run hot. C8 792.1 greedy. No GSM8K row (the reporter could not find the `<tag>` argument, now documented). A commenter's box (2x 3090 + 1x 3090 Ti, two cards serving) read C1 65.8 greedy / 90.3 default before gpu-unlock and 163.4 / 157.2 after, with C8 423.7 -> 733.3 greedy | [#380](https://github.com/syv-ai/HyperQwen/issues/380) |
| RTX 3090, setup B, driver 610.57 | 250 W | 131.6 tok/s | `SPEC=dflash2 PREFIX_CACHE=1`, greedy (119.9 at the default temperature), `tok/step` 3.31 / 3.03, main at 95ac251, CUDA 13.3. C8 390.8 greedy with a 2.25 s mean TTFT (queue time at the 8-seat pool). No GSM8K row | [#383](https://github.com/syv-ai/HyperQwen/issues/383) |
| RTX 4500 Ada 24 GB (sm89) | 210 W | 77.0 tok/s | setup B (`SPEC=dflash2 PREFIX_CACHE=1`), greedy (71.0 at the default temperature), `tok/step` 3.29 / 3.06, main at ce9615c, Docker on Ubuntu 24.04, driver 615.71. C8 428.3 greedy. A 210 W workstation board, so this is a power-capped number (see the note above) | [#393](https://github.com/syv-ai/HyperQwen/issues/393) |
| RTX 5090 32 GB (sm120) | 600 W (the default and maximum) | **260.4 tok/s** | setup B (`SPEC=dflash2 PREFIX_CACHE=1`, `CTX=fast`), greedy (237.0 at the default temperature), `tok/step` 3.32 / 3.07, vLLM 0.31.0 image at ce9615c, Docker on CachyOS, driver 615.78. 68,605-token bf16 pool. C8 1,117 greedy / 991 default, mean TTFT about 1.06 s at C8. 64/64 requests completed. The setup A follow-up is in the same thread | [#403](https://github.com/syv-ai/HyperQwen/issues/403) |
| H200 141 GB SXM (sm90) | 700 W (the default, no cap) | **263.2 tok/s** | setup B, greedy (258.4 at the default temperature), `tok/step` 3.19 / 3.24, GSM8K 0.955 over 200 (the 3090 reference's number), main at ce9615c, driver 580.105 / CUDA 13.0, Ubuntu 22.04 native venv. About 2x the 3090 at the default power. C8 1,307 greedy. Long context on this card is a separate finding: with `VLLM_SPEC_DECODE_ATTN=1` decode fell 36% at 100K and 68% at 600K against stock attention (vLLM 0.32 with the series ported), neutral below that; see [#405](https://github.com/syv-ai/HyperQwen/issues/405) | [#406](https://github.com/syv-ai/HyperQwen/issues/406) |
| RTX 3090, setup B on vLLM 0.32, with and without gpu-unlock | 250 W (300 and 350 W ladders in the notes) | 136.2 tok/s locked, 138.3 unlocked | `SPEC=dflash2 PREFIX_CACHE=1`, greedy (129.4 / 124.7 at the default temperature), `tok/step` 3.36 in both arms, GSM8K 0.965 locked / 0.970 unlocked over 200, main at f382342, driver 615.71 / CUDA 13.1, Ubuntu 26.04, Docker. One box, one commit, one variable. Unlocked over locked, greedy, at 250 W: C1 +1.5%, C2 +4.5%, C4 +16.3%, C8 +21.1% (387.8 to 469.8), and C8 mean TTFT 2.4 s to 1.8 s. At 300 W: +1.3 / -0.7 / +28.5 / +20.3%. At 350 W: +1.2 / +8.0 / +27.4 / +35.4%. Locked C1 goes from 136.2 at 250 W to 145.3 at 350 W, the burst effect in the power note above. The shape #402 found: nothing at C1, the gain at concurrency. gpu-unlock is a third-party out-of-tree driver module and this repo neither ships nor tests it | [#428](https://github.com/syv-ai/HyperQwen/issues/428) (locked), [#427](https://github.com/syv-ai/HyperQwen/issues/427) (unlocked) |
| RTX 5090 32 GB (sm120), setup B on vLLM 0.32 | 600 W (the default and maximum) | **261.1 tok/s** | `SPEC=dflash2 PREFIX_CACHE=1`, `CTX=fast`, `GPU_UTIL=0.92` (three idle services held ~1.9 GB, and the pinned `KV_MEM` keeps the pool the same), greedy (255.1 at the default temperature), `tok/step` 3.32 / 3.26, GSM8K 0.960 over 200, main at 6ab9bd0, native venv on Python 3.14, driver 595.99, Ubuntu 26.04. The 0.32 counterpart to #403 on the same card model: C1 greedy 260.4 to 261.1, C8 greedy 1,117 to 1,044 and default 991 to 1,075. The pool is 67,312 tokens against 68,605 from the same `KV_MEM`, because 0.32's async admission reserves 60 recurrent pages per request at k=7 where 0.31 reserved 54 (the launcher's seat note now says so, #443). On 24 identical T=0 prompts, 0.32 took 1,441 verify steps against 0.31's 1,443, at 13.13 against 13.04 ms per step | [#436](https://github.com/syv-ai/HyperQwen/issues/436) |
| RTX 3090, setup B, 350 W, native Linux and WSL2 | 350 W | 141.0 tok/s | `SPEC=dflash2 PREFIX_CACHE=1`, greedy (129.7 at the default temperature), `tok/step` 3.35 / 3.12, main at f382342, Docker on native Ubuntu. C8 610.7 greedy, with C8 mean TTFT about 8 s: eight seats on a pool that holds about six short requests, so the rest queue. No quality check was posted. The same card on Windows 11 / WSL2 + Docker Desktop (`VLLM_WSL2_ENABLE_PIN_MEMORY=1`, `GPU_UTIL=0.93`) was faster at concurrency: C4/C8 e2e 325/330 against 265/274 natively, with C1 TTFT 169 against 159 ms. That is one run on each OS, so this is not a general claim that WSL2 is faster | [#441](https://github.com/syv-ai/HyperQwen/issues/441) |
| 4x RTX 3090 (TP=4), two NVLink pairs (`NV4`) across four CPU sockets, PCIe 3.0 x16 | 225 W/card | **218.3 tok/s** | setup B (`SPEC=dflash2 PREFIX_CACHE=1`) plus `--tensor-parallel-size 4`, greedy (200.0 at the default temperature), `tok/step` 3.32 / 3.11, GSM8K 0.960 over 200, image at 3d6c954 (vLLM 0.33.0), driver 580.178, Ubuntu 26.04, Docker. C8 778.2 greedy / 708.0 default, C8 mean TTFT 576 ms. 867,064-token bf16 pool at 64k. vLLM picked PyNCCL by itself (P2P within each pair, SHM across them). Not stock: `gpu-unlock` was loaded on all four cards, which lifts concurrency and prefill rather than C1 (#427/#428). The batch row below is the same box | [#488](https://github.com/syv-ai/HyperQwen/issues/488) |
| 2x RTX 4060 Ti 16 GB (sm89, TP=2), no P2P, PCIe 3.0 x8 + x4, GPU0 also driving a desktop | 165 W/card (stock) | 58.3 tok/s | setup D (`SPEC=mtp CTX=long`) adapted for TP=2: `--tensor-parallel-size 2 --disable-custom-all-reduce`, `NCCL_P2P_DISABLE=1`, int8 per-token-head KV on `TRITON_ATTN`, `MAX_SEQS=8`, `GPU_UTIL=0.75`, `VISION=0`. Greedy (57.0 at the default temperature), `tok/step` 2.62 / 2.55, GSM8K 0.955 over 200, image at 3d6c954 (vLLM 0.33.0), driver 620.70, CachyOS, Docker. C8 259.7 greedy. 233,910-token pool at 150k. Measured while the desktop ran a livestream, Discord and two browsers, which is the point of the report. Its ~32k ladder shows uneven prefill sharing at N=2 (4 and 45 tok/s per stream), reproduced twice | [#477](https://github.com/syv-ai/HyperQwen/issues/477) |

Batch profile (setup A), `bench/run_benchmarks.sh batch`, 64 concurrent on
128 in / 512 out, aggregate decode:

| cards | power | C64 decode | notes | source |
|---|---|---|---|---|
| 1x RTX 3090 (reference) | 250 W | ~1,035 tok/s | 948 e2e; ~1,222 with every layer int8 | [main README](../../README.md) |
| 2x RTX 3090 NVLink (TP=2) | 250 W/card | **1,439 tok/s** | 1,344 e2e, median of three measured runs within 1%; documented batch defaults plus TP=2, KV pool 872,938 tokens, GSM8K 0.965 over 200; NCCL arm, so not the +6.4% custom-all-reduce path above | [#164](https://github.com/syv-ai/HyperQwen/issues/164) |
| 1x A5000 24 GB (sm86) | 230 W | **958.6 tok/s** | 64 conc, 128 in / 512 out, second run; ~0.92x the 250 W 3090 reference — the power-cap ratio, not an A5000 anomaly. Cohorts 39.7/75.2/142/278 tok/s (C1/C2/C4/C8), 0.84–0.92x the 3090 throughout; 149k prefill 1.68k tok/s; PPL 8.44, GSM8K 94.0% | [#228](https://github.com/syv-ai/HyperQwen/issues/228) |
| 3x RTX 3090 + 1x RTX 3090 Ti (TP=4), mixed cards, two NUMA domains, PCIe 3.0, no NVLink | 250 W/card (matched cap for the Ti) | 942 tok/s (689 at 256 in / 256 out) | 64 conc, 128 in / 512 out, the second of two passes, median TPOT 68.0 ms; e2e 863.4 tok/s. No speculation. Not the untouched setup A: `GPU_UTIL=0.90` against 0.95, `MAX_LEN=150000`, FP8 KV, a pinned KV of 17,146,314,752 bytes (pool 2,022,680 tokens), vision off. Image digest `sha256:65f399a1...` (vLLM 0.30.0 in the worker log). Cohorts (default temperature, greedy not run): C1 84.7, C2 142.7, C4 253.5, C8 370.7 decode. **Slower than one 3090 on this profile** (942 against ~1,035 decode, 863 against 948 e2e), which fits the dual-4090 report below (TP=2 slower than one card without peer-to-peer); the follow-up gives a TP=2 pair from the same box (the same-NUMA 3090s at PCIe 3.0 x8 and x16, PHB, no NVLink, 250 W, custom all-reduce disabled for failed peer access, so PYNCCL): C64 128 in / 512 out **961.1 e2e / 1,036 decode** (789 decode at 256 in / 256 out), C1 real prompts 64.6 e2e / 65.1 decode, against 863 / 942 at TP=4. So two cards beat four here, and match a single 3090. The two arms differ in `GPU_UTIL`, KV pin and topology together, and the retained logs do not show whether NCCL used P2P or SHM, so this is not a causal scaling or P2P result; the reporter plans matched P2P off/on runs at TP2 and TP4 and will post them. Prefix caching was on and saw zero hits in 106,920 queries (random prompts, as intended). No quality check was run, so no quality claim | [#135](https://github.com/syv-ai/HyperQwen/issues/135) |
| 2x RTX 3070M 16 GB (Dicasver, TP=2), no P2P, PCIe 3.0 x8 | 115 W (vBIOS) | 740 tok/s | 64 conc, 128 in / 512 out, second run, e2e 683.9, median TPOT 86.5 ms; KV pool 385,824, GSM8K 0.960 over 200. Not the untouched setup A: as shipped it runs out of memory in CUDA-graph capture on these cards at TP=2, so `GPU_UTIL=0.90` against the launcher's 0.94 (capture at 64 kept). Prefill 1,147 tok/s at 1k, 810 at 100k; 1x100k TTFT 122 s | [#388](https://github.com/syv-ai/HyperQwen/issues/388) |
| 4x RTX 3070M 16 GB (Dicasver, TP=4), no P2P, PCIe 3.0 x8 | 115 W (vBIOS) | 833 tok/s | 64 conc, 128 in / 512 out, second run, e2e 771.0, median TPOT 76.8 ms; KV pool 1,200,000, GSM8K 0.955 over 200. Not the untouched setup A: as shipped it runs out of memory in the JIT kernel warmup after the KV allocation, so `GPU_UTIL=0.90` against the launcher's 0.94. 1.13x the same cards at TP=2. Prefill 1,312 tok/s at 1k, 1,078 at 100k; 1x100k TTFT 92 s, TPOT 16.2 ms | [#389](https://github.com/syv-ai/HyperQwen/issues/389) |
| 4x RTX 3090 (TP=4), two NVLink pairs (`NV4`) across four CPU sockets, PCIe 3.0 x16 | 225 W/card | **1,688 tok/s** | 64 conc, 128 in / 512 out, second run, e2e 1,601.5, median TPOT 37.9 ms; 1,408 decode at 256 in / 256 out. KV pool 2,042,893 tokens at 150k, GSM8K 0.960 over 200. Not the untouched setup A: at the shipped `GPU_UTIL=0.94` every rank ran out of memory on the first batch (16 MiB free per card), so `GPU_UTIL=0.88`. That makes three TP=4 boxes that needed 0.88-0.90, so the batch launcher now defaults an unset `GPU_UTIL` to 0.90 at TP>=4. Prefill 3,917 tok/s at 1k C16, 2,834 tok/s (36.1 s) at 100k. `gpu-unlock` on, as in the single-user row | [#488](https://github.com/syv-ai/HyperQwen/issues/488) |

Measured with their own clients rather than the harness — comparable to each
other only loosely, and not rows for either table above:

- **CMP 170HX 40 GB (GA100, sm80)**: 133.7 tok/s median (3x900 tok, greedy) on
  the shipped fast target — the first sm80 datapoint, level with the 3090 —
  and 97.8 tok/s on their own w8a16 int8 target after the sm80 repack
  workaround in [#27](https://github.com/syv-ai/HyperQwen/issues/27)
  (gotcha 41).
- **4x A5000 24 GB (sm86, 230 W/card), 1M context, TP=4**: the first 4× TP4 1M
  the repo has. 0.29 vs 0.28, identical command line except the image, both
  pods 230 W: prefill −22 % (16k/32k) → −14 % (512k) → −10.5 % / −10.2 % (1M,
  30:55/539 vs 27:41–28:21/602 tok/s), C8 decode −35 % raw (232 vs 356-385) and
  −12…−19 % with `max_cudagraph_capture_size:16` + `silu`-only (312-313 tok/s);
  reproduced over two independent days. No config lever closes the prefill gap
  (KV layout, mamba-cache-mode, GDN backend, int8 prefill attention, 8192
  chunks, custom-all-reduce — all negative or no-ops); quality is untouched
  (PPL 8.41, GSM8K 95.5%). The 1M usable budget is ≈ 999.8k (the chat template
  is counted on top). Full A/B and levers:
  [#229](https://github.com/syv-ai/HyperQwen/issues/229), write-up in
  [a5000-230w.md](a5000-230w.md).
- **RTX 5090 32 GB (sm120)**: ~410-449 tok/s on code and ~198 on prose at
  `CTX=fast`, 500 W cap, roughly flat out to `CTX=huge` at 240k — different
  prompts, output length and rate definition, so deliberately not in the table
  (their own insistence, and correct). Setup gotchas and the full ladder:
  [#35](https://github.com/syv-ai/HyperQwen/issues/35).
- **RTX 4090, Windows 11 / WSL2 (Docker path)**: reproduces with zero repo
  changes; CTX ladder incl. huge's pool byte-identical to the 3090 reference
  (268,169), concurrency ladder to N=8, and a measured both-ways case for
  leaving the `KV_MEM` pin alone — [wsl2-4090.md](../wsl2-4090.md).
- **RTX 4090, Windows 11 / WSL2, second box**: all three single-user profiles
  plus the experimental int4 one (230,830-token pool at 160k), and 135k
  real-task numbers on the MTP + FP8 daily-driver profile — 62 tok/s decode on
  QA over the document, TTFT 5.4 s → 0.33 s on a repeat turn. Also the
  `nvidia-smi dmon` detector for WSL2 host-backed memory now in gotcha 43 —
  [#61](https://github.com/syv-ai/HyperQwen/issues/61).
- **RTX 3090, Windows 11 / WSL2**: independent confirmation of the int8 prefill
  stack on Ampere — `INT8_ACT=int8` +59%/+57%/+37% at 5k/21k/66k, the int8-QK
  attention adding +1.8% at 21k and +6.3% at 66k on top, against this repo's
  +2.7% at 16k and +5.3% at 51k. Plus the power-limit ladder quoted above —
  [#62](https://github.com/syv-ai/HyperQwen/issues/62).
- **4x RTX 5060 Ti 16 GB (sm120, TP4)**: the canonical harness at TP4, and the
  cleanest multi-arm A/B this project has received --- four arms on one box,
  `PREFIX_CACHE=1` throughout, one variable apart. C1 greedy decode 72.8
  (`SPEC=mtp` k=3, fp8/FlashInfer) -> 137.6 (`SPEC=mtp`, int8 KV on
  `TRITON_ATTN`) -> 154.3 (`SPEC=dflash2` k=7, same KV). So the headline 2.37x
  from the first round is **1.89x KV dtype and attention backend, 1.12x
  drafter**, and the drafter's advantage is gone by C4. `DFLASH_TOKENS=15` at
  TP4 is a clear loss (154.3 -> 89.4 at C1, TTFT 3.3x at C8), which is the TP4
  half the launcher's keep-it-at-7 warning was missing. Also the source of the
  `curand` headers gotcha and the `NCCL_P2P_LEVEL=SYS` note. A TP2 follow-up
  on two of the same cards (one variable moved, TP 4 -> 2) puts the KV-path
  gap at **1.43x** at C1 greedy (71.4 -> 102.0) against TP4's 1.89x, and shows
  where it comes from: the fp8/FlashInfer arm does not care about TP at all
  (72.8 at TP4, 71.4 at TP2), while the int8/`TRITON_ATTN` arm gains 35% going
  from two cards to four, at ~2.7 tok/step in all four cells ---
  [#105](https://github.com/syv-ai/HyperQwen/issues/105).
- **2x RTX 3060 12 GB (TP=2), a power ladder from 100 W to 170 W**: one
  boot per step, the harness at each, greedy decode aggregate. C1 63.9 / 64.1 /
  64.4 / 64.5 / 64.5 / 64.5 / 64.5 / 64.5 tok/s at 100 / 110 / 120 / 130 / 140
  / 150 / 160 / 170 W (+0.9% across the whole range), `tok/step` 2.64 at every
  step; C8 357-366 tok/s with no trend, and a C8 mean TTFT of 12.6-13.2 s
  throughout. So on this pair the cap is not the lever: single-stream decode
  is bandwidth- and all-reduce-bound, and the reporter's cooling throttled the
  top card to about 115 W above a 120 W cap in any case, so the steps from
  120 W up are not independent readings of the watt setting. What the data
  supports is 100 W costing about 1% against 170 W on this setup; it does not
  say that every 12 GB pair is cap-insensitive. The reporter did not log
  per-card draw, so the 3060 row's "(draws ~135)" in the table above is still
  the only measured draw for this card
  ([#255](https://github.com/syv-ai/HyperQwen/issues/255)).
- **4x RTX 5060 Ti 16 GB (TP4), `NCCL_P2P_LEVEL`**: the cause behind the
  `NCCL_P2P_LEVEL=SYS` note, with the A/B and a micro-benchmark. NCCL's default
  allows P2P only up to `PXB` (cards behind a PCIe switch), so cards on CPU
  root ports used host shared memory (`via SHM`) even with peer access on all
  12 pairs; `NCCL_P2P_LEVEL=PHB` is the lowest setting that turned P2P on.
  Same container, only the NCCL line changed, two harness runs per arm: C1
  greedy decode 137.3 -> 145.7 (+6.1%), C2 +10.1%, C4 +13.3%, C8 within noise;
  prefill unchanged at ~1,080-1,090 tok/s on a 28k prompt. The mechanism is
  latency on the small allreduces of a decode step (an 8-token allreduce is
  13% faster, a 2048-token one 3%). One box, one boot without P2P, arms run in
  sequence and not interleaved, so quote the ranges, not the means. The point
  to take away is the pitfall: an A/B of "P2P on" that does not check the NCCL
  log for `via P2P` can have both arms on SHM. Probe scripts are in the
  report; the practical note is in [multi-gpu.md](../multi-gpu.md)
  ([#254](https://github.com/syv-ai/HyperQwen/issues/254)).
- **2x RTX 3060 12 GB, a second box**: `SPEC=mtp CTX=long` at a 130 W per-card
  cap, ~50 tok/s at 49k context and ~35 at 80k by its own client, so not
  comparable to the table. The harness row above is the other dual-3060 box in
  the same thread ([#68](https://github.com/syv-ai/HyperQwen/issues/68)).
- **2x RTX 3060 12 GB, a third box, 0.27.1 against 0.29**: x4 slots, no
  peer-to-peer (NCCL over host shared memory), `SPEC=mtp CTX=long` at 128k,
  its own streaming client. Short-context decode 62.9 against 50 tok/s
  (1.26x), a tie at 48k, and 96k decode ~16% lower on 0.29 (the 0.27.1 side is
  a six-day-old single run). The finding that matters for 12 GB cards: at
  `GPU_UTIL=0.915` with no pin, 0.29 sized the fp8 pool at 3.01 GiB per card
  against 0.27.1's 2.41, and the MTP/FlashInfer workspaces then ran out of
  memory in warmup. The fix was the pin vLLM's own error suggests,
  `--kv-cache-memory=2975129437` (155,316 tokens, still enough for 128k).
  See the pin section of [multi-gpu.md](../multi-gpu.md)
  ([#68](https://github.com/syv-ai/HyperQwen/issues/68)).
- **2x RTX 3090 NVLink (TP=2), KVarN k4v2 + DFlash2 at 262k**: its own client
  and its own launch (DFlash2 k=3, 32 sequences, an OffloadingConnector tier
  over 32 GiB of RAM and NVMe), on a Swift-Qwen3.8 AutoRound build. A
  1,593,093-token pool (6.08 requests at 262k), C1 greedy 140.9 tok/s at depth
  0, 78.6 at 131k and 61.2 at 200k (39.3 with no drafter), 648 tok/s aggregate
  at 16 streams. GSM8K 0.970 over 200, verbatim reproduction from 200-227k cold
  prompts 40/40, needles at 131k and 240k 8/8, 24 conversations restored from
  the tier 24/24. It also carries eight patches: four KVarN fixes, including
  one for the "!!!!" output (a late KVarN flush into a block that now holds
  another request's mamba state), and four vLLM backports for evicted DFlash2
  conversations ([#208](https://github.com/syv-ai/HyperQwen/issues/208)). The
  "!!!!" fix is reworked in #222; the other seven are not in the series yet.
  The reporter then tested #222 on 0.29 and on the 0.30 series: 0 NaN requests
  with it on DFlash2 k=3 (320 replies, `bench/concurrent_collapse.py` 0 of 30,
  544 pages dropped) and on the no-drafter config (480 replies, 262 pages
  dropped). Without it, the no-drafter config still gave 1 NaN request in 480
  on 0.29's V2 runner, much rarer than the ~0.8% of replies on 0.28's V1 runner,
  and DFlash2 did not reproduce at all; why is not explained yet.
- **2x RTX 3090, PCIe x8 without NVLink (TP=2)**: peer access through a
  community-patched driver lets vLLM's custom all-reduce run with the
  launcher's `expandable_segments:False` default. C1 greedy 207.5-211.9 tok/s
  against 194.9-197.6 with NCCL (+6.5 to +7.2%, `bench/real_rep.sh`, not the
  harness, so not a table row), `tok/step` 4.09 in both arms, GSM8K 0.970. A
  fragmentation soak with 200k prefills plus concurrent 60k prompts held 10/10
  up to `GPU_UTIL=0.96`, and both allocator settings failed identically at
  0.97 ([#163](https://github.com/syv-ai/HyperQwen/issues/163)).
- **2x RTX 3080 20 GB (TP=2), on a box that also holds an RTX 5080**: the
  table row above, plus three setup notes. On a mixed box CUDA orders devices
  fastest first, so `CUDA_VISIBLE_DEVICES=0,1` paired the 5080 with a 3080;
  `CUDA_DEVICE_ORDER=PCI_BUS_ID` makes the indices match `nvidia-smi`. The
  AutoRound export loads through vLLM 0.29's GPTQ path after two `config.json`
  edits (`quant_method` to `gptq`, and `desc_act: false` added), because 0.29
  has no `auto-round` entry. The harness client's SSE reader gave up on
  prompts of 48k and more while the server completed them, so those prefill
  rows come from the engine log
  ([#216](https://github.com/syv-ai/HyperQwen/issues/216)).
- **2x RTX 3090 (TP=2) with peer-to-peer from aikitoria's patched driver, no
  NVLink**: setup D's fp8/FlashInfer path is the slow part at TP=2. Moving the
  same profile to int8 KV on `TRITON_ATTN` took C1 from 80.5 to 146.2 tok/s at
  the default temperature with acceptance unchanged, which is what #105 found
  at TP4 and #156 found under WSL2. `SPEC=dflash2` stayed ahead at 166.9, and
  it was also the reporter's best result in real coding traffic (over 100
  tok/s, against 40-50 for the MTP arms)
  ([#217](https://github.com/syv-ai/HyperQwen/issues/217)).
- **2x RTX 4090 without peer-to-peer (x8 + x4, Docker on WSL2)**: TP=2 is
  slower than one card, single-user and batch, and two independent engines
  (`--data-parallel-size 2`) give 1.92x one card on a batch burst. The numbers
  and the NCCL knob that recovers part of TP=2's loss are in
  [multi-gpu.md](../multi-gpu.md)
  ([#190](https://github.com/syv-ai/HyperQwen/issues/190)).
- **3x RTX 3090**: confirms TP=3 is refused by the checkpoint rather than by this
  repo (4 KV heads, 64 layers: neither TP=3 nor an even PP=3 split exists), so
  the third card idles under `--tensor-parallel-size 2` by construction. The
  thread's workaround --- a second independent engine on the spare card, with
  `VLLM_OFFLOAD_KEEP_SHM=1` on both containers --- is the shape a triple-card
  owner wants: [#104](https://github.com/syv-ai/HyperQwen/issues/104).
- **2x RTX 3090 (TP=2), native Ubuntu**: batch harness at 917 decode / 861 e2e
  at 64 concurrent against the single card's ~1,035 / 948, and 60.1 tok/s at C1
  against 46 --- two cards giving less aggregate throughput and ~30% more
  single-stream, the same shape as [#40](https://github.com/syv-ai/HyperQwen/issues/40).
  Run with `KV=kvarn VISION=1` rather than the reference batch profile, so
  indicative rather than a controlled row:
  [#135](https://github.com/syv-ai/HyperQwen/issues/135).
- **RTX 3090, Windows 11 / WSL2 + Docker Desktop, single user, `SPEC=mtp CTX=long`
  at a 180,222-token window (main at ce9615c, vLLM 0.31)**: on sm86 the launcher
  puts int8 KV on the PTH_FA (`CUSTOM`) backend, and that profile does not pay the
  Triton long-context tax in the batch table: 80.9 tok/s short-prompt decode
  (bf16 read 80.6), a 210,004-token pool (1.17x the window), and cold/warm
  decode of 102.5/104.6 at 8k, 72.1/75.5 at 64k and 56.8/66.3 at 170k, with cold
  prefill 1,275 / 1,019 / 720 tok/s at 8k / 64k / 170k (236 s to first token at
  170k). Two needle codes were retrieved at 64k and 170k. The int4 `TRITON_ATTN`
  rows on the same box read 48-52 tok/s on the non-fast weights (the `-fast`
  variant mattered more at short context than the KV dtype, inferred, not a clean
  A/B). WSL2 notes from the thread: vLLM saw 22.75 GiB free of 24, so
  `alternative.sh` at its old 0.95 default would not start (it now defaults to
  0.93 there, [#419](https://github.com/syv-ai/HyperQwen/pull/419)); and
  raising WSL2 `processors` from 16 to 24 in `.wslconfig` improved prefill on
  this card in the reporter's earlier comparisons
  ([#401](https://github.com/syv-ai/HyperQwen/issues/401)).
- **RTX 3090, Windows 11 / WSL2 + Docker Desktop, `SPEC=mtp CTX=long MAX_LEN=180222`
  at 350 W (main at f382342, vLLM 0.32)**: a long-context fidelity battery at
  temperature 0 with thinking off. A needle at ~90% depth came back verbatim at
  33k, 56k, 84k, 112k, 123k, 171k and 178k prompt tokens; 178k is 98.8% of the
  window. A prompt one token over the window (180,223) gets an HTTP 400 that
  names the limit, not a silent truncation. 20 values planted at 5-95% depth of
  a 117,694-token document came back 20/20 exact. A 16,384-token generated table
  (`ROW n = (n×7) mod 1000`) had 0 errors in 1,457 complete lines, at 167.9
  tok/s. Cold prefill ran at 1,089 tok/s at 33k, 838 at 112k and ~707 at
  171-178k (251.9 s to first token at 178k). The 474 tok/s at 123k and ~234 on
  the multi-fact document are single runs, which the reporter reads as outliers
  under sustained draw at the power cap (~345 W at 69 °C). MTP accepted 0.83 of
  its drafted tokens over the window
  ([#429](https://github.com/syv-ai/HyperQwen/issues/429)).
- **RTX 3090, gpu-unlock on the MTP arm (`SPEC=mtp`, k=3, thinking off)**: decode
  one request at a time went from 111.1 to 113.4 tok/s (+2.1%, `tok/step` 3.01 in
  both arms). Chunked-prefill TTFT went from 0.87 to 0.65 s at ~1k, 3.53 to
  2.80 s at ~4k and 12.78 to 10.13 s at ~16k, 20-25% less time to first token.
  This is not the harness, so it is not a table row. It agrees with #402 and
  #427/#428 on decode, and adds that prefill is where a single stream sees the
  module. That is what the module does: it lifts GeForce's half-rate cap on
  FP16/BF16 tensor math with FP32 accumulation, so compute-bound work (prefill,
  and decode at C4-C8) gains, while batch-1 decode is bandwidth-bound and does
  not. It is a Linux host kernel module that loads at boot, before the NVIDIA
  driver. The stack needs no change to benefit from it and a container image
  cannot install it, so this repo neither ships nor tests it
  ([#430](https://github.com/syv-ai/HyperQwen/issues/430)).
- **RTX 4090 (sm89, 450 W), an independent 150k-context, cache and reasoning
  study (main at 6ab9bd0, vLLM 0.32, native venv)**: 149 serial requests with its
  own streaming client, not the harness, on `SPEC=mtp CTX=long MAX_LEN=150000`
  with fp8 KV, plus a DFlash2 baseline and a no-MTP diagnostic. Cold prefill took
  about 51.5 s at 100k input, 66.2 s at 120k and 72.5 s at 128k. An exact repeat
  of the same prompt took 0.71-0.73 s at 100k and 1.30-1.31 s at 128k. In six-turn
  conversations, 22 of 40 follow-ups reused the cache and 18 reported zero cached
  tokens despite long shared prefixes; the allocator was not traced, so that is an
  observation, not an established bug. At 128k, `reasoning_effort` low took 17-45%
  less total time than xhigh, with no consistent quality advantage for xhigh. One
  answer stopped at 16,282 tokens on an EOS the model emitted, which replay
  reproduced. The no-MTP diagnostic first failed to boot because `REQ_METRICS=1`
  passed spec-decode metrics with speculation off, fixed in #444. No GSM8K. The
  [results repository](https://github.com/piotrmasior/hyperqwen-results) has the
  method and per-request data
  ([#439](https://github.com/syv-ai/HyperQwen/issues/439)).
- **4x RTX 3090 (TP=4, no NVLink, P2P through the root complex), `SPEC=dflash2
  CTX=huge` at 262,136 tokens, 350 W**: decode with its own streaming client
  against a 2x 3090 TP=2 box running the same image and profile was 83 tok/s
  against ~68 on short chat, 126 against 39 on dense ~400-token prose and 276
  against 75 on repetitive code. Prefill did not move (~1.6k tok/s at a 102k
  prompt), so the whole TP=4 gain is decode. The pool was 3,536,222 tokens,
  13.5 concurrent requests at full length, and a 102k needle near the front
  was recalled exactly. The TP=2 baseline is a different machine, so read
  these as decode-only and indicative. The image was vLLM 0.33.0 at feaffb6
  ([#476](https://github.com/syv-ai/HyperQwen/issues/476)).
- **2x RTX 3090 (TP=2, no NVLink), `SPEC=dflash2 CTX=long PTH_FA=1`, native
  Debian 13**: the dense prefix retention that `CTX=long` uses evicts long
  documents cycled in turn. Seven different ~88K-token documents, then the
  first again: 0 cached tokens and 81.04 s TTFT with the default `None`,
  against 88,128 cached and 0.44 s with `PREFIX_RETENTION=0` (220 W). An
  immediate re-read hits in both. `single-user/start_qwen.sh` now prints a
  hint for this case (#483), gotcha 60 has the numbers, and
  [debian-13-native.md](../debian-13-native.md) is the install from the same
  box. Throughput at 290 W was 180 tok/s for one request (MTP: 134) and 521
  for eight ([#482](https://github.com/syv-ai/HyperQwen/issues/482)).
- **RTX 3090 + RTX 3090 Ti (PCIe 4.0 x16 + x4, no NVLink), Qwen3.8-27B FP8
  and a Q8_0 GGUF as a coding-agent backend**: not this repo's checkpoint or
  launchers (vLLM 0.31.0 with a local GGUF overlay, on the ce9615c venv). FP8
  at TP=2 with MTP=3 was the fastest on short answers (0.71 s median for four
  short functions, ~111 tok/s after the first token). PP=2 without MTP was the
  fastest on long input: 245,821 tokens in 176 s (FP8) and 180 s (Q8_0), with
  a 303,741-token shared KV pool on the GGUF profile. Routing Q8_0 matmuls of
  at least 64 rows through dequantize plus cuBLAS took a 4k lookup from 40.2 to
  3.0 s. In a five-turn tool fixture the desktop configurations hit the turn
  limit where a GX10 finished, so tool-workflow completion and short-answer
  speed are separate questions
  ([#471](https://github.com/syv-ai/HyperQwen/issues/471)).
- **RTX 5090 32 GB (sm120, 600 W), a vLLM 0.34 port of its own (not #478) and
  a LoRA finetune**: four findings, all as A/B on one card with its own client.
  (1) Both launchers pass `--mamba-ssm-cache-dtype float16`, and vLLM's fused
  CUDA GDN spec-decode kernel takes only bf16 or fp32 state, so every
  DFlash2/MTP boot falls back to the Triton GDN path. bf16 state was -3 to -4%
  per decode step on the 5090. cpuchip repeated it on a 4090 with the #478
  series: -0.7 to -1.2% per step, and no quality cost in needles at
  32k/64k/100k (9/9 both), GSM8K (0.960 against 0.954 over 500) or long-document
  NLL at 90k. A 3090 (sm86) gave -1.2 to -1.8% per step, and the single-user
  launchers now default to bf16 state; batch mode runs no drafter and keeps
  float16. (2) An opt-in sm_120
  prefill launch for head-256 Triton attention, `(64, 32, 4, 2)`, is about 2x
  faster per kernel and bit-identical; a 50k prompt on the fp8 pool went from
  16.8 to 14.2 s. It belongs upstream (vllm-project/vllm#59466). (3) NVFP4 (W4A4)
  through FlashInfer's sm_120 CUTLASS GEMM gave 3-4x prefill and +7% per decode
  step, with quality held (GSM8K 0.944-0.970). vLLM's own CUTLASS FP4 kernel
  was 54% slower per step. (4) FlashInfer's FP4 JIT module does not link
  against the pip `nvidia/cu13` tree (flashinfer-ai/flashinfer#5064), and an
  unbounded first-boot JIT exhausted 61 GB of RAM, so set `MAX_JOBS`
  ([#487](https://github.com/syv-ai/HyperQwen/issues/487)).
- **Dual-GPU reports**: the controlled 1-vs-2×3090 A/B in
  [#40](https://github.com/syv-ai/HyperQwen/issues/40) (+16–35%,
  161.6 C1 greedy at 275 W, PCIe x8 without NVLink; independently reproduced
  in-thread at 153.6/250 W by a second dual-3090 box), the NVLink dual 3090 in
  [#7](https://github.com/syv-ai/HyperQwen/issues/7), dual 5060 Ti in
  [#22](https://github.com/syv-ai/HyperQwen/issues/22).
  [multi-gpu.md](../multi-gpu.md) has what transfers.
