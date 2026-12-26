"""dflash2-draft-fast on the installed Qwen4 track (CUDA, no server): the DFlash2 drafter's candidates and its
int8 projections.

    python qwen4/bench/test_dflash2_draft_fast.py        # exit 0 = pass; needs about 1 GB on an idle card

    python qwen4/bench/test_dflash2_draft_fast.py --rope-only   # CPU, no checkpoint

1. Candidates from the LM-head screen are the head's top-k: the same tokens in the same order as a float64 product
   with the int8 head, at 7 rows, at 14 and at more rows than one screen call takes, with and without a logit
   scale and soft cap. Without a screen, above the screen's largest k and with a non-positive scale the caller's
   own path is taken.
2. A projection rounded to int8 answers within the rounding error of the bf16 one at 8, 16 and 40 rows, its bf16
   weight is gone, and HQ_DFLASH_W8 decides whether a drafter's projections are converted at all.
"""
import os
import sys
import types
from unittest.mock import patch

import torch
import torch.nn.functional as F


def check_rope():
    from types import SimpleNamespace as NS

    from vllm.model_executor.models.qwen3_dflash import DFlashQwen3DecoderLayer
    from vllm.model_executor.models.qwen3_dflash2 import DFlash2Qwen3DecoderLayer

    target = NS(hf_config=NS(model_type="qwen4_exp"), max_model_len=4096)
    cfg = NS(speculative_config=NS(target_model_config=target), num_speculative_tokens=3)
    draft = NS(max_position_embeddings=1048576, rope_parameters={"rope_type": "default"})
    # Stop before building the attention weights, after the DFlash2 layer
    # has chosen the config that sets the parent layer's RoPE table size.
    def layer_config():
        with patch.object(DFlashQwen3DecoderLayer, "__init__", side_effect=StopIteration) as init:
            try:
                DFlash2Qwen3DecoderLayer(cfg, config=draft, layer_idx=0)
            except StopIteration:
                return init.call_args.kwargs["config"]
            raise AssertionError("DFlash2 did not initialize the decoder layer")

    local = layer_config()
    assert local.max_position_embeddings == 4352
    assert local.rope_parameters == draft.rope_parameters
    assert draft.max_position_embeddings == 1048576

    for length in (8192, 16384, 32768):
        target.max_model_len = length
        assert layer_config().max_position_embeddings == length + 256
    target.max_model_len = 4093  # the anchor needs one extra row
    assert layer_config().max_position_embeddings == 4352
    target.max_model_len = 4092
    assert layer_config().max_position_embeddings == 4096
    target.max_model_len = 1048576
    assert layer_config() is draft
    target.max_model_len = 4096
    target.hf_config.model_type = "qwen3"
    assert layer_config() is draft
    target.hf_config.model_type = "qwen4_moe"
    assert layer_config().max_position_embeddings == 4352
    for rope in (None, {}, {"rope_type": "dynamic"}, {"rope_type": "default", "use_fope": True},
                 {"rope_type": "default", "partial_rotary_factor": 0.5}):
        draft.rope_parameters = rope
        assert layer_config() is draft
    print("ok  DFlash2 RoPE window, shared config and fallback paths")


def main() -> int:
    if sys.argv[1:] == ["--rope-only"]:
        check_rope()
        return 0
    if not torch.cuda.is_available():
        print("SKIP: CUDA is unavailable")
        return 0

    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.quantization import hq_w8a16_op  # noqa: F401  registers the op
    from vllm.model_executor.layers.quantization.hq_lm_screen import MAXK, LMScreen
    from vllm.model_executor.models import hq_dflash2

    dev = torch.device("cuda")
    torch.manual_seed(0)
    V, K, TOPK = 30000, 2048, 16
    fails = []

    def check(name, ok, detail=""):
        print(f"{'ok  ' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}")
        if not ok:
            fails.append(name)

    # an int8 head with one scale per row and 128 inputs, as the converted checkpoint stores it
    q = torch.randint(-127, 128, (V, K), dtype=torch.int8, device=dev)
    s = (torch.rand(V, K // 128, device=dev) * 2e-4 + 1e-4).to(torch.bfloat16)
    wf = (q.view(V, K // 128, 128).double() * s.double().unsqueeze(-1)).view(V, K)
    screen = LMScreen(q, s)

    def drafter(head_screen, scale=1.0, soft_cap=None):
        lp = types.SimpleNamespace(scale=scale, soft_cap=soft_cap, _mask_outside_vocab=lambda logits, head: None)
        head = types.SimpleNamespace(_hq_screen=head_screen)
        return types.SimpleNamespace(candidate_logits_processor=lp, lm_head=head)

    def rows(m):
        return torch.randn(m, K, device=dev).to(torch.bfloat16)

    for m in (7, 14, 20, 33):
        for scale, cap in ((1.0, None), (0.5, 30.0)):
            x = rows(m)
            ids, vals = hq_dflash2.candidates(drafter(screen, scale, cap), x, TOPK)
            ref = x.double() @ wf.t()
            rv, ri = ref.topk(TOPK, dim=-1)
            want = rv * scale
            if cap is not None:
                want = torch.tanh(want / cap) * cap
            # two logits closer than the screen's fp32 rescore resolves may swap places: compare the values the
            # returned tokens have in the reference, in the returned order, with the reference's sorted top-k
            order = (ref.gather(1, ids) - rv).abs().max().item()
            err = (vals.double() - want).abs().max().item()
            same = (ids == ri).float().mean().item()
            ok = (order < 1e-4 and err < 2e-3 and ids.dtype == torch.int64 and vals.dtype == torch.float32
                  and tuple(ids.shape) == (m, TOPK) and tuple(vals.shape) == (m, TOPK))
            check(f"candidates, {m} rows, scale {scale}, soft cap {cap}", ok,
                  f"{same:.4f} of the ids at the reference's place, value error {err:.1e}")
    x = rows(7)
    check("no screen on the head: the caller's path", hq_dflash2.candidates(drafter(None), x, TOPK) is None)
    check("k above the screen's: the caller's path", hq_dflash2.candidates(drafter(screen), x, MAXK + 1) is None)
    check("a non-positive scale: the caller's path", hq_dflash2.candidates(drafter(screen, 0.0), x, TOPK) is None)
    del screen, wf, q, s
    torch.cuda.empty_cache()

    # the drafter's four projection shapes: qkv, o, gate/up, down
    shapes = ((2560, 2048), (2048, 2048), (12288, 2048), (2048, 6144))
    for n, k in shapes:
        w = (torch.randn(n, k, device=dev) * 0.02).to(torch.bfloat16)
        layer = types.SimpleNamespace(weight=torch.nn.Parameter(w.clone(), requires_grad=False), quant_method=None)
        hq_dflash2._to_w8(layer)
        for m in (8, 16, 40):
            x = torch.randn(m, k, device=dev).to(torch.bfloat16)
            y = layer.quant_method.apply(layer, x)
            ref = F.linear(x.float(), w.float())
            rel = ((y.float() - ref).norm() / ref.norm()).item()
            check(f"int8 {n}x{k} at {m} rows", rel < 0.02 and layer.weight.numel() == 0 and tuple(y.shape) == (m, n),
                  f"relative error {rel:.4f}")
        y3 = layer.quant_method.apply(layer, torch.randn(2, 4, k, device=dev).to(torch.bfloat16))
        b = torch.randn(n, device=dev).to(torch.bfloat16)
        x1 = torch.randn(8, k, device=dev).to(torch.bfloat16)
        with_bias = layer.quant_method.apply(layer, x1, b) - layer.quant_method.apply(layer, x1)
        bias_err = (with_bias.float() - b.float()).abs().max().item()   # y + b is rounded to bf16
        check(f"int8 {n}x{k}: leading dims and bias", tuple(y3.shape) == (2, 4, n) and bias_err < 0.13)

    def fake_drafter():
        def lin(n, k):
            w = (torch.randn(n, k, device=dev) * 0.02).to(torch.bfloat16)
            return types.SimpleNamespace(weight=torch.nn.Parameter(w, requires_grad=False),
                                         quant_method=UnquantizedLinearMethod())
        def layer():
            attn = types.SimpleNamespace(qkv_proj=lin(2560, 2048), o_proj=lin(2048, 2048))
            mlp = types.SimpleNamespace(gate_up_proj=lin(12288, 2048), down_proj=lin(2048, 6144))
            return types.SimpleNamespace(self_attn=attn, mlp=mlp)
        return types.SimpleNamespace(model=types.SimpleNamespace(layers=[layer(), layer()]))

    def converted(model):
        return sum(hasattr(lin, "_hq_wq") for layer in model.model.layers for lin in (
            layer.self_attn.qkv_proj, layer.self_attn.o_proj, layer.mlp.gate_up_proj, layer.mlp.down_proj))

    sm86 = torch.cuda.get_device_capability() == (8, 6)
    for value, want in ((None, 0), ("0", 0), ("1", 8 if sm86 else 0)):
        env = {} if value is None else {"HQ_DFLASH_W8": value}
        with patch.dict(os.environ, env):
            if value is None:
                os.environ.pop("HQ_DFLASH_W8", None)
            model = fake_drafter()
            hq_dflash2.setup(model)
        check(f"HQ_DFLASH_W8={value}: {want} of 8 projections as int8", converted(model) == want, f"{converted(model)}")

    print("FAILED: " + ", ".join(fails) if fails else "all passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
