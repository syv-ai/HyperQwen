"""Check Marlin MoE scales on CPU with python qwen4/bench/test_marlin_moe_scales.py

Needs the installed Qwen4 track, no GPU and no model. The WNA16 MoE oracle's Marlin paths (GPTQ layout and AWQ
layout) must permute each projection's group scales by its own K: w13's is the hidden size, w2's the intermediate
size. The weight repacks are CUDA ops and are replaced by stand-ins; the scales are what is checked, against the
Marlin permutations written out here. For NVFP4, check the scale factor and bound the intermediate tensors.
Check CUDA sleep-mode head ordering and temporary allocation lifetime with CPU stand-ins.
"""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from vllm.model_executor.layers.fused_moe.oracle import int_wna16
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
    _nvfp4_compute_scale_factor,
)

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


class NVFP4ScaleFactor(unittest.TestCase):
    def test_positive_maximum(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for values, expected in (
                ([], 1.0),
                ([0.0, -1.0, float("nan")], 1.0),
                ([float("nan"), 14, -5, 28], 16.0),
                ([1, float("inf")], 1.0),
                ([0, 7, 14, 28], 16.0),
                ([28.25, 0], 8.0),
                ([224, 56], 2.0),
                ([448, 1], 1.0),
                ([896], 1.0),
            ):
                with self.subTest(dtype=dtype, values=values):
                    scales = torch.tensor(values, dtype=dtype)
                    self.assertEqual(_nvfp4_compute_scale_factor(scales, torch.bfloat16), expected)
                    self.assertEqual(_nvfp4_compute_scale_factor(scales, torch.half), 1.0)

    def test_no_full_size_intermediates(self):
        # A dense boolean gather also needs an int64 index per dimension
        # per selected scale. Check the common BF16 path without a large allocation.
        sizes = []

        class TrackSizes(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                result = func(*args, **(kwargs or {}))
                if isinstance(result, torch.Tensor):
                    sizes.append(result.numel())
                return result

        scales = torch.ones((8, 64, 32), dtype=torch.bfloat16).transpose(1, 2)
        scales[-1, -1, -1] = 56
        with TrackSizes():
            factor = _nvfp4_compute_scale_factor(scales, torch.bfloat16)
        self.assertEqual(factor, 8.0)
        self.assertLess(max(sizes), scales.numel())


class SleepMarlinHead(unittest.TestCase):
    def test_only_qwen4_cuda_sleep_moves_the_head(self):
        from unittest.mock import Mock

        from vllm.model_executor.model_loader import utils

        order = ["before", "language_model.lm_head", "after"]
        reordered = [order[1], order[0], order[2]]
        qwen = "Qwen4ExpForConditionalGeneration"
        for name, sleep, device, cached, expected in (
            (qwen, True, "cuda", False, reordered),
            (qwen, True, "cuda", True, reordered),
            (qwen, False, "cuda", False, order),
            (qwen, True, "cpu", False, order),
            ("OtherModel", True, "cuda", False, order),
        ):
            with self.subTest(model=name, sleep=sleep, device=device, cached=cached):
                seen = []
                method = Mock(spec=utils.QuantizeMethodBase)
                method.requires_device_loading = False
                method.process_weights_after_loading.side_effect = lambda layer: seen.append(layer.name)
                pairs = [(key, SimpleNamespace(name=key, quant_method=method)) for key in order]
                model = type(name, (), {})()
                model.named_modules = lambda: iter(pairs)
                if cached:
                    model._ckpt_modules = pairs
                with (
                    patch.object(utils, "maybe_retie_word_embeddings"),
                    patch.object(utils, "is_weights_pre_processed", return_value=False),
                    patch.object(utils, "finalize_model_weights"),
                    patch.object(utils, "release_device_memory_under_pressure"),
                    patch("vllm.model_executor.model_loader.reload.direct.direct_reload_enabled", return_value=False),
                ):
                    utils.process_weights_after_loading(
                        model, SimpleNamespace(enable_sleep_mode=sleep), torch.device(device)
                    )
                self.assertEqual(seen, expected)
                self.assertEqual([key for key, _ in pairs], order)


class SleepHeadWorkspace(unittest.TestCase):
    def test_pool_selection(self):
        from vllm.model_executor.kernels.linear.mixed_precision import marlin

        head = "language_model.lm_head"
        arch = "Qwen4MoeForConditionalGeneration"
        for enabled, cuda, name, model, sleep, expected in (
            (True, True, head, arch, True, True),
            (False, True, head, arch, True, False),
            (True, False, head, arch, True, False),
            (True, True, "other.lm_head", arch, True, False),
            (True, True, head, "OtherModel", True, False),
            (True, True, head, arch, False, False),
            (True, True, head, None, True, False),
        ):
            cfg = SimpleNamespace(model_config=SimpleNamespace(architecture=model, enable_sleep_mode=sleep))
            with (
                self.subTest(enabled=enabled, cuda=cuda, name=name, model=model, sleep=sleep),
                patch.object(marlin, "envs", SimpleNamespace(VLLM_HQ_MARLIN_TEMP_POOL=enabled)),
                patch.object(marlin.current_platform, "is_cuda", return_value=cuda),
                patch.object(marlin, "get_current_vllm_config_or_none", return_value=cfg if model else None),
            ):
                self.assertEqual(marlin._use_sleep_head_pool(SimpleNamespace(prefix=name)), expected)

    def test_only_transpose_uses_temporary_pool(self):
        from contextlib import contextmanager

        from vllm.model_executor.kernels.linear.mixed_precision import marlin

        calls = []

        @contextmanager
        def use_pool(pool, device):
            self.assertEqual(device, weight.device)
            calls.append("enter")
            try:
                yield
            finally:
                calls.append("exit")

        class Weight:
            device = torch.device("cuda:1")
            shape = (128, 8192)

            def stride(self):
                return (8192, 1) if contiguous else (1, 128)

            def __init__(self):
                self.data = self

            def is_contiguous(self):
                return contiguous

            def contiguous(self):
                calls.append("copy")
                return "scratch"

        def repack(source, **kwargs):
            self.assertEqual(source, "scratch")
            calls.append("repack")
            if fail:
                raise RuntimeError("repack failed")
            return "packed"

        def transform(layer, name, fn):
            if name == "weight":
                fn(weight)

        kernel = SimpleNamespace(
            w_q_name="weight", w_zp_name="zp", w_s_name="scales", _transform_param=transform,
            config=SimpleNamespace(partition_weight_shape=(2048, 8192), group_size=128,
                                   zero_points=True, weight_type=SimpleNamespace(size_bits=4)),
        )
        stream = SimpleNamespace(synchronize=lambda: calls.append("sync"))
        for active, contiguous, fail in ((True, False, False), (False, False, False),
                                         (True, True, False), (True, False, True)):
            weight = Weight()
            layer = SimpleNamespace(weight=weight)
            calls.clear()
            with (
                self.subTest(active=active, contiguous=contiguous, fail=fail),
                patch.object(marlin, "_use_sleep_head_pool", return_value=active),
                patch.object(marlin, "BasevLLMParameter", Weight),
                patch.object(marlin, "permute_param_layout_"),
                patch.object(marlin, "marlin_pad_qweight", side_effect=lambda q, *args: q),
                patch.object(marlin.ops, "gptq_marlin_repack", side_effect=repack),
                patch.object(torch.cuda, "MemPool", return_value=object()) as pool,
                patch.object(torch.cuda, "use_mem_pool", use_pool),
                patch.object(torch.cuda, "current_stream", return_value=stream) as current,
            ):
                run = marlin.MarlinLinearKernel.process_weights_after_loading
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "repack failed"):
                        run(kernel, layer)
                    self.assertIs(weight.data, weight)
                else:
                    run(kernel, layer)
                    self.assertEqual(weight.data, "packed")
                if active and not contiguous:
                    current.assert_called_once_with(weight.device)
                    self.assertEqual(calls, ["enter", "copy", "exit", "repack", "sync"])
                else:
                    pool.assert_not_called()
                    current.assert_not_called()
                    self.assertEqual(calls, ["copy", "repack"])


if __name__ == "__main__":
    unittest.main()
