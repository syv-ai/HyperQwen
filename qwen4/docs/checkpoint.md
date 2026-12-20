# Checkpoint

[← Qwen4-35B-A3B: setup](../README.md) · [Results](results.md) · [Long contexts](long-contexts.md) ·
[Serving](serving.md) · [Copies and edits](spec-lookup.md) · [Docker](docker.md) · [Other cards](other-cards.md) ·
**Checkpoint** · [Stack](stack.md) · [Benchmarks](benchmarks.md) · [Tried and rejected](tried-and-rejected.md)

[syvai/Qwen4-35B-A3B-HyperQwen](https://huggingface.co/syvai/Qwen4-35B-A3B-HyperQwen) is what the quick start downloads:
the `-v2m` conversion below of the NVFP4 release at revision `b5e5f103`, with the int4 sidecar of this page in
it. It serves all three modes. Only `MODE=mtp` reads the MTP layer, and every other tensor has the bytes it has in `-v2`: on the 3090, `MODE=conc` and `MODE=dflash` answer from it with the tokens and logprobs they give from `-v2` (`repeat_check.py` with `COMPARE=`), with the same KV cache and at the same speed (96 streams 2838 tok/s against 2844 in the same session).

The rest of this page is how to make it yourself, which takes 110 GB of disk on the way: 44 GB for the
download, 21 GB for each of the two converted checkpoints and 20 GB for the n-gram table they share. The commands
make both conversions, as we did. `-v2m` alone serves every mode; `-v2` is the same without the MTP layer, 0.5 GB
smaller, and serves `conc` and `dflash`.

From [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) (NVFP4 routed experts, bf16
everything else, about 40 GB with the 19 GB PLE n-gram table), on the CPU, a few minutes per checkpoint:

    python qwen4/scripts/convert_q4.py SRC /models/q4-sm86-v2  --mtp drop  --lm-head int8 --embed nvfp4 --dense int8
    python qwen4/scripts/convert_q4.py SRC /models/q4-sm86-v2m --mtp quant --lm-head int8 --embed nvfp4 --dense int8

Dense linears and the LM head become int8 weight-only (ModelOpt `INT8_PB_WO`, group 128), the embedding NVFP4, and
the routed experts stay NVFP4. `-v2m` keeps the MTP layer, quantized the same way. The vision tower is dropped;
`--vision keep` writes it, bf16 as in the release, to `vision.safetensors` (0.9 GB) for a server that takes images
([Serving](serving.md)); `qwen4/scripts/add_vision.py` adds the same file to a converted checkpoint, from one byte
range of the release's shard 6. The PLE n-gram table is written
once to `_shared/` next to the outputs and hard-linked into each. NVFP4 for the dense layers was rejected
(NLL 2.10 to 2.39), and so was int4 (1.67 to 1.94-2.03 on prose).

**Convert `-v2m` again if it was made before 2026-12-08** (the `--mtp quant` line; `-v2` has no MTP layer and
stays). The converter gave the gate half and the up half of each MTP expert its own NVFP4 `scale_2`. vLLM fuses
the two halves into one tensor and keeps one `scale_2`, gate's, so the up half of every MTP expert was read at
0.36 to 3.06 times its scale, and the server logged `w1_weight_scale_2 must match w3_weight_scale_2` at boot. The
halves now share one scale, from their common maximum. Only the drafts were affected, since the target verifies
every token, and they were hardly worse for it: on two RTX A4000, medians of six measurements, prose / math / code
decoded at 177 / 248 / 247 tok/s before and 177 / 248 / 252 after, 254 of the 256 pairs had two scales before and
none after, and the warning was gone (PR #499; the 3090 Ti report found it).

**MTP weights of 2026-12-07.** Qwen replaced the MTP layer's weights on 2026-12-07, and the NVFP4 release follows
from revision `b5e5f103`: shards `model-00010-of-00011.safetensors` and `model-00011-of-00011.safetensors`
changed, and in them only `mtp.*` tensors. A `-v2m` checkpoint converted from an earlier download works, with the
old head. With two drafts in every step the new weights decode math at 332 tok/s against 305-306, code at 344-346
against 323-324 and the essay of [Single stream by workload](results.md#single-stream-by-workload) at 302 against 270 (same
session, same target weights), and their later drafts hold up, which is what lets a step draft up to eight. To
update, download the release again (`hf download` fetches the two shards) and rerun the `--mtp quant` line; `-v2`
has no MTP layer and stays as it is.

**The drafter of `MODE=dflash`** is [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
(Apache-2.0, 0.8 GB in bf16), served as downloaded: five layers that read five of the target's hidden states and
its last 2,048 tokens, and write eight positions at once.

Routed experts in int4 instead (4.125 bits per weight at group 128, 4.25 at 64, against NVFP4's 4.5: 15.5 or 16.0
GiB instead of 16.9) come from a GPTQ checkpoint of the same model, 4-bit, symmetric, without act-order (e.g.
GPTQModel). Its experts replace those of a converted checkpoint; every other tensor (MTP experts included) is kept,
and the files without routed experts are hard-linked:

    python qwen4/scripts/int4_experts.py /models/q4-sm86-v2m GPTQ_DIR /models/q4-sm86-v2m-int4

The same command takes a compressed-tensors checkpoint (llm-compressor, `W4A16` or `W4A16_ASYM`) in place of
`GPTQ_DIR`. An asymmetric one, such as most AWQ exports, keeps its zero points: 4 bits per group, 4.156 bits per weight
at group 128. AWQ can move a scale out of the experts into the norm before them, and the checkpoint the experts go into
has no such norm, so the script compares every bf16 tensor of the layers (router, norms, hyper-connections) between
the two and refuses experts whose surroundings differ.

On the 3090 with g128 experts, the card holds 1.45 GB less at the same `KVM` and QA gives 64/65 (NVFP4: 65/65).
Speed is NVFP4's within the box's noise: `MODE=conc` 2,825 to 2,947 tok/s at 96 streams, `MODE=mtp` prose 231,
math 401 and code 392 tok/s. Given to the KV cache (`KVM=3900000000` in `MODE=conc`), the saved memory holds 182,044
tokens instead of 121,344.

Asymmetric g128 experts of an AWQ checkpoint, next to NVFP4 in one session on a 3090: the card holds 1.4 GB less and QA
gives 65/65 for both. `MODE=conc` (`KVM=2300000000`) gives 3,421 to 3,435 tok/s at 96 streams (NVFP4 3,298 to 3,312)
and 190 tok/s for one (197): `moe-fp4-decode` computes NVFP4 experts only. `MODE=mtp` gives prose 250, math 467
and code 440 tok/s (249, 441, 453), `MODE=dflash` 233, 529 and 493 (228, 505, 479). `KVM=3600000000` fits too and holds
168,049 tokens instead of 107,349. The NLL of `docs/*.md`, `qwen4/docs/*.md` and `qwen4/bench/*.py`
(`eval_nll_mix.py 16`) is 2.492 (2.475): these experts are a little further from the original than the NVFP4 ones.

The GDN in/out projections then go to int4 at load time (w4-gdn), from a GPTQ sidecar made once per checkpoint:

    HQ_HCOLLECT=/tmp/hess KVM=1000000000 MODE=conc MODEL=/models/q4-sm86-v2 bash qwen4/serve.sh --enforce-eager &
    python qwen4/scripts/w4_calibrate.py /tmp/hess CORPUS_DIR       # **/*.txt, see below
    python qwen4/scripts/gptq_w4.py /tmp/hess SRC /models/q4-sm86-v2/w4_gptq.safetensors
    ln /models/q4-sm86-v2/w4_gptq.safetensors /models/q4-sm86-v2m/   # same layer names in the MTP checkpoint

Start each calibration with a fresh collector and output directory. The client tokenizes each nonempty UTF-8
file, packs the corpus into prefills that fit the server, and reports the number of corpus tokens submitted.
The separate 64-token request that triggers the write is excluded from that count. To calibrate again when a
sidecar is already in the checkpoint directory, add `HQ_W4=` to the server's environment: the collector hooks the
int8 projections, and with the sidecar found they would already be int4.

Our corpus is 182 text files, 311,366 tokens, of the same mix as the eval set but different texts: chunks of 14
Project Gutenberg books, random Wikipedia articles in eight languages, Python sources and Markdown docs. The mix
is not critical: a sidecar calibrated on agentic and Italian text measured no better than a generic one on a
3090 Ti (PR #499). The sidecar behind the published numbers is the one in the published checkpoint. The two
text sets are not published, so the NLL numbers reproduce in kind, not to the digit: compare variants on your own
files, with the same `WIN`.

The sidecar is 1 GB (int8 holding -7..7, plus scales). GPTQ uses act-order and static per-32 scales chosen by an
MSE-optimal clip, from the bf16 weights; it cuts the activation-weighted output error of round-to-nearest 2-4x on
in_proj and 4-10x on out_proj, whose inputs have strong outlier channels.
