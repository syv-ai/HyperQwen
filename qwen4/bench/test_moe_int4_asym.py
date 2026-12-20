"""Check moe-int4-experts-asym on CPU: python qwen4/bench/test_moe_int4_asym.py

Needs the installed Qwen4 track, no GPU and no model. INT4_PB_WO routed experts declared `"symmetric": false` must
load a zero point per group, split it between TP ranks with the weights, hand it to Marlin in Marlin's layout (written
out here) and run as uint4; experts without the key must take the symmetric path as before. The weight repack is a
CUDA op and is replaced by a stand-in; the choice of the backend needs a card, so it is recorded instead.
"""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm.model_executor.layers.fused_moe.experts.marlin_moe import MarlinExperts
from vllm.model_executor.layers.fused_moe.oracle import int_wna16
from vllm.model_executor.layers.fused_moe.oracle.int_wna16 import WNA16MoEBackend, WNA16WeightFormat
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.quantization import modelopt
from vllm.scalar_type import scalar_types

E, H, N, G = 2, 512, 256, 128                                     # experts, hidden and intermediate size, group
EXPERTS = "model.layers.0.mlp.experts"
PERM = [i + 8 * j for i in range(8) for j in range(8)]            # Marlin's per-group permutation of scales
INTERLEAVE = [0, 2, 4, 6, 1, 3, 5, 7]                             # and what it adds for 4-bit zero points


def pack(q):
    """[..., 8n] values 0..15 -> [..., n] int32, the first of eight in the low bits."""
    q = q.long().unflatten(-1, (-1, 8))
    p = sum(q[..., i] << (4 * i) for i in range(8))
    return torch.where(p >= 2 ** 31, p - 2 ** 32, p).to(torch.int32)


def marlin_zero_points(zero):
    """[n, groups] -> Marlin's [groups, n/8]."""
    z = zero.T.reshape(-1, 64)[:, PERM].reshape(-1, 8)[:, INTERLEAVE]
    return pack(z.reshape(zero.shape[1], -1))


class Asymmetric(unittest.TestCase):
    def build(self, rank=0, tp=1, **entry):
        """The experts of one TP rank, loaded and processed: (layer, the method, what the backend was chosen by)."""
        torch.manual_seed(0)
        config = object.__new__(modelopt.ModelOptMixedPrecisionConfig)
        config.packed_modules_mapping = {}
        config.quantized_layers = {EXPERTS: {"quant_algo": "INT4_PB_WO", "group_size": G, **entry}}
        bits, group, symmetric = config._int_pb_wo_experts_format(EXPERTS, "INT4_PB_WO")
        self.assertEqual((bits, group), (4, G))
        n = N // tp
        moe = SimpleNamespace(has_bias=False, is_act_and_mul=True, tp_shard_with_padding=False,
                              moe_parallel_config=SimpleNamespace(tp_size=tp))
        layer = torch.nn.Module()
        layer.moe_config, layer.intermediate_size_per_partition = moe, n
        layer._expert_routing_tables = lambda: None
        for helper in ("_load_w13", "_load_w2", "_get_hidden_dim", "_narrow_expert_data_for_padding"):
            f = RoutedExperts.__dict__[helper]
            setattr(layer, helper, f.__func__ if isinstance(f, staticmethod) else f.__get__(layer))
        chosen = {}

        def select(**kw):
            chosen.update(kw)
            return WNA16MoEBackend.MARLIN, MarlinExperts
        repack = patch.object(int_wna16.ops, "gptq_marlin_moe_repack", lambda q, *a: q)
        kernel = patch.object(modelopt, "make_wna16_moe_kernel")
        with (patch.object(modelopt, "current_platform", SimpleNamespace(is_cuda=lambda: True)),
              patch.object(modelopt, "select_wna16_moe_backend", select), repack, kernel):
            method = modelopt.ModelOptIntPbWoMoEMethod(bits, group, moe, symmetric)
            method.create_weights(layer, E, H, n, torch.bfloat16, weight_loader=lambda *a, **k: None)
            self.zero = {}
            for name, shard, o, i in (("w13", "w1", N, H), ("w13", "w3", N, H), ("w2", "w2", H, N)):
                z = self.zero[shard] = torch.randint(0, 16, (E, o, i // G))
                tensors = {"weight": torch.zeros(E, o, i // 8, dtype=torch.int32),
                           "weight_scale": torch.ones(E, o, i // G).bfloat16()}
                if not symmetric:
                    tensors["weight_zero_point"] = pack(z.transpose(1, 2)).transpose(1, 2)
                for t, value in tensors.items():
                    for e in range(E):
                        RoutedExperts._load_model_weight_or_group_weight_scale(
                            layer, shard_dim=0 if name == "w13" else 1, expert_data=getattr(layer, f"{name}_{t}")[e],
                            shard_id=shard, loaded_weight=value[e], tp_rank=rank)
            method.process_weights_after_loading(layer)
        return layer, method, chosen

    def quant_type(self, config):
        return MarlinExperts.quant_type_id.fget(
            SimpleNamespace(quant_config=config, w1_zp=config.w1_zp, w2_zp=config.w2_zp))

    def test_zero_points_reach_marlin(self):
        for tp in (1, 2):
            for rank in range(tp):
                with self.subTest(tp=tp, rank=rank):
                    layer, method, chosen = self.build(rank, tp, symmetric=False)
                    self.assertTrue(chosen["may_have_zp"])
                    self.assertFalse(chosen["weight_key"].symmetric)
                    self.assertTrue(MarlinExperts._supports_quant_scheme(chosen["weight_key"], None))
                    n = slice(rank * N // tp, (rank + 1) * N // tp)
                    k = slice(n.start // G, n.stop // G)
                    for e in range(E):
                        w13 = torch.cat([self.zero["w1"][e][n], self.zero["w3"][e][n]])
                        self.assertTrue(torch.equal(layer.w13_weight_zero_point[e], marlin_zero_points(w13)))
                        self.assertTrue(torch.equal(layer.w2_weight_zero_point[e],
                                                    marlin_zero_points(self.zero["w2"][e][:, k])))
                    config = method.moe_quant_config
                    self.assertIs(config.w1_zp, layer.w13_weight_zero_point)
                    self.assertIs(config.w2_zp, layer.w2_weight_zero_point)
                    self.assertEqual(self.quant_type(config), scalar_types.uint4.id)

    def test_symmetric_as_before(self):
        for entry in ({}, {"symmetric": True}):
            with self.subTest(entry):
                layer, method, chosen = self.build(**entry)
                self.assertFalse(chosen["may_have_zp"])
                self.assertTrue(chosen["weight_key"].symmetric)
                self.assertEqual({name for name, _ in layer.named_parameters()},
                                 {"w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"})
                config = method.moe_quant_config
                self.assertIsNone(config.w1_zp)
                self.assertIsNone(config.w2_zp)
                self.assertEqual(self.quant_type(config), scalar_types.uint4b8.id)

    def test_one_declaration_for_a_layer(self):
        config = object.__new__(modelopt.ModelOptMixedPrecisionConfig)
        config.packed_modules_mapping = {}
        entry = {"quant_algo": "INT4_PB_WO", "group_size": G}
        config.quantized_layers = {f"{EXPERTS}.0.gate_proj": entry, f"{EXPERTS}.0.up_proj": entry | {"symmetric": True}}
        self.assertEqual(config._int_pb_wo_experts_format(EXPERTS, "INT4_PB_WO"), (4, G, True))
        for other in (entry | {"symmetric": False}, entry | {"symmetric": "false"}):
            config.quantized_layers[f"{EXPERTS}.0.down_proj"] = other
            with self.assertRaises(ValueError):
                config._int_pb_wo_experts_format(EXPERTS, "INT4_PB_WO")
        with self.assertRaises(ValueError):                       # int8 experts have no zero points here
            modelopt.ModelOptIntPbWoMoEMethod(8, G, SimpleNamespace(), symmetric=False)

    def test_humming_is_not_chosen(self):
        # its schema for this weight format takes the weight and the scales only
        def reason(may_have_zp):
            return int_wna16._backend_incompatibility_reason(
                WNA16MoEBackend.HUMMING, None, WNA16WeightFormat(4, G), may_have_zp, False, True)
        self.assertIsNotNone(reason(True))
        self.assertIsNone(reason(False))


if __name__ == "__main__":
    unittest.main()
