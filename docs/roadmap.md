# Roadmap: more Qwen models, more cards

[← back to the main README](../README.md)

What this repo really is, under the serving setup, is a patch series against a pinned vLLM plus a
model-preparation pipeline: requantized heads, a calibrated draft vocabulary, speculation that drafts out of
the prompt. Most of that is not specific to one checkpoint or one card; it is just that one checkpoint and one
card are what has been measured to death.

The name changed because the scope did. This started as "Qwen3.8-27B on one RTX
3090" and most of the documentation still reflects that, because that is the pair which has been
measured properly. The plan is to widen both axes. Being specific about what
transfers, since "supports N models" is easy to claim and expensive to be wrong
about:

**Portable already — nothing model- or card-specific in it.** The vLLM patch
series (`patches/`, one line each in [PATCHES.md](../qwen3.8/PATCHES.md)), the
KVarN long-context backend, int8 Marlin GEMM layer selection, the SSE keep-alive,
the engine stall sentinel. These are vLLM fixes that happen to have been written
here.

**Model-specific, and this is the real work.** The int8-QK prefill attention
kernel is gated on this checkpoint's exact geometry — `num_heads == 24`,
`num_kv_heads == 4`, `head_size == 256` — and falls back to FA2 for anything
else, so a new model gets correctness for free and none of the prefill win until
the gate is generalized. The 40k-token draft vocabulary is calibrated on this
model's own output distribution. The DFlash2 drafter is a per-model checkpoint.
`prepare/` assumes a head layout that only just learned to handle heads in
different shards ([#120](https://github.com/syv-ai/HyperQwen/issues/120)).

**Card-specific.** The Marlin tune tables are measured on sm86. sm120 (RTX 5090)
reproduces ([#35](https://github.com/syv-ai/HyperQwen/issues/35)); sm80 runs but
has an open speculation fault at any k
([#98](https://github.com/syv-ai/HyperQwen/issues/98),
[#72](https://github.com/syv-ai/HyperQwen/issues/72)). Multi-GPU works at TP=2
and TP=4; TP=3 and PP=3 are invalid for this model's head count, which is a
property of the checkpoint rather than a missing feature.

**Qwen4-35B-A3B on one 3090** has its own track in [qwen4/](../qwen4/README.md), on a
newer vLLM than this pin: about 2,820 tok/s at 96 concurrent streams, and single-stream 230 tok/s on prose and 589 on HumanEval problems with MTP, from int8 dense and NVFP4 expert
weights and SM86 kernels for the MoE, hyper-connections and small GEMVs. Start at its
[quick start](../qwen4/README.md#quick-start).

**What we want next.** Smaller Qwen checkpoints so 16 GB and 12 GB cards get the
same treatment rather than a shrug; a larger one for 48 GB; the EXL3 route in
[#103](https://github.com/syv-ai/HyperQwen/issues/103) as a second quantization
path. If you want a specific model or card prioritized, say so in an issue — the
order is mostly driven by who turns up with a reproduction.
