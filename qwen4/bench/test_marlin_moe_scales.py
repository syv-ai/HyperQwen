"""Check marlin-moe-w13-scales on CPU: python qwen4/bench/test_marlin_moe_scales.py

Needs the installed Qwen4 track, no GPU and no model. The WNA16 MoE oracle's Marlin paths (GPTQ layout and AWQ
layout) must permute each projection's group scales by its own K: w13's is the hidden size, w2's the intermediate
size. The weight repacks are CUDA ops and are replaced by stand-ins; the scales are what is checked, against the
Marlin permutations written out here.
"""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm.model_executor.layers.fused_moe.oracle import int_wna16

# Marlin's scale permutations (marlin_utils.get_scale_perms): per group, and for a single group
PERM = [i + 8 * j for i in range(8) for j in range(8)]
PERM_SINGLE = [2 * i + j for i in range(4) for j in (0, 1, 8, 9, 16, 17, 24, 25)]


def permuted(s, grouped):
    """s: [E, K/g, N] -> what Marlin wants, with the per-group or the single-group permutation."""
    perm = PERM if grouped else PERM_SINGLE
    return torch.stack([e.reshape(-1, len(perm))[:, perm].reshape(e.shape) for e in s])


def repack_stand_in(q, *args, **kwargs):
    return q


class MarlinScales(unittest.TestCase):
    E, H, G = 2, 512, 128

    def scales(self, rows, cols):
        return torch.arange(self.E * rows * cols, dtype=torch.float32).reshape(self.E, rows, cols)

    def gptq(self, n):
        """_process_weights_marlin on canonical [E, N, K/x] inputs, symmetric int4: (w13 scales, w2 scales, inputs)."""
        h, g, pack = self.H, self.G, 8
        w13_s, w2_s = self.scales(2 * n, h // g), self.scales(h, n // g)
        w13_q = torch.zeros(self.E, 2 * n, h // pack, dtype=torch.int32)
        w2_q = torch.zeros(self.E, h, n // pack, dtype=torch.int32)
        layer = SimpleNamespace(intermediate_size_per_partition=n)
        with patch.object(int_wna16.ops, "gptq_marlin_moe_repack", repack_stand_in):
            out = int_wna16._process_weights_marlin(layer, 4, pack, g, w13_q, w2_q, w13_s, w2_s)
        return out[2], out[3], w13_s.transpose(1, 2), w2_s.transpose(1, 2)

    def awq(self, n):
        """_process_awq_weights_marlin on K-first [E, K/x, N] inputs: (w13 scales, w2 scales, inputs)."""
        h, g, pack = self.H, self.G, 8
        w13_s, w2_s = self.scales(h // g, 2 * n), self.scales(n // g, h)
        w13_q = torch.zeros(self.E, h, 2 * n // pack, dtype=torch.int32)
        w2_q = torch.zeros(self.E, n, h // pack, dtype=torch.int32)
        w13_z = torch.zeros(self.E, h // g, 2 * n // pack, dtype=torch.int32)
        w2_z = torch.zeros(self.E, n // g, h // pack, dtype=torch.int32)
        layer = SimpleNamespace(intermediate_size_per_partition=n)
        with patch.object(int_wna16.ops, "awq_marlin_moe_repack", repack_stand_in):
            out = int_wna16._process_awq_weights_marlin(
                layer, 4, pack, g, w13_q, w2_q, w13_s, w2_s, w13_z, w2_z)
        return out[2], out[3], w13_s, w2_s

    def test_partition_as_large_as_the_group(self):
        # TP=4 on Qwen4 at group 128: 512 / 4 = 128 intermediate columns, w2 has one group, w13 four
        for name, run in (("gptq", self.gptq), ("awq", self.awq)):
            with self.subTest(name):
                w13, w2, w13_in, w2_in = run(128)
                self.assertTrue(torch.equal(w13, permuted(w13_in, grouped=True)))
                self.assertTrue(torch.equal(w2, permuted(w2_in, grouped=False)))
                self.assertFalse(torch.equal(w13, permuted(w13_in, grouped=False)))

    def test_partition_larger_than_the_group(self):
        for name, run in (("gptq", self.gptq), ("awq", self.awq)):
            with self.subTest(name):
                w13, w2, w13_in, w2_in = run(256)
                self.assertTrue(torch.equal(w13, permuted(w13_in, grouped=True)))
                self.assertTrue(torch.equal(w2, permuted(w2_in, grouped=True)))


if __name__ == "__main__":
    unittest.main()
