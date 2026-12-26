"""Check the GDN GPTQ packing order, scale permutation and temporary allocation."""

import unittest
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from vllm.model_executor.layers.quantization import hq_w4_marlin as w4


def original_words(q):
    n, k = q.shape
    qt = (q.to(torch.int32) + 8).t().contiguous()
    words = torch.zeros(k // 8, n, dtype=torch.int32, device=q.device)
    for i in range(8):
        words |= qt[i::8] << (4 * i)
    return words


class Int32Sizes(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.largest = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if isinstance(out, torch.Tensor) and out.dtype == torch.int32:
            self.largest = max(self.largest, out.numel())
        return out


class PackTest(unittest.TestCase):
    def test_cpu(self):
        for n, k in ((64, 128), (192, 256), (256, 384)):
            for strided in (False, True):
                with self.subTest(n=n, k=k, strided=strided):
                    step = 2 if strided else 1
                    vals = torch.arange(n * k * step).reshape(n, k * step)
                    q = ((vals % 15) - 7).to(torch.int8)[:, ::step]
                    s = torch.arange(n * k // 32).float().reshape(n, -1) / 17
                    expected = original_words(q)
                    scales = w4.marlin_permute_scales(
                        s.bfloat16().t().contiguous(), size_k=k, size_n=n, group_size=32
                    )
                    with (
                        patch.object(
                            w4.ops, "gptq_marlin_repack", side_effect=lambda w, **kw: w
                        ) as op,
                        Int32Sizes() as sizes,
                    ):
                        packed, actual = w4.pack(q, s)
                    op.assert_called_once_with(packed, size_k=k, size_n=n, num_bits=4)
                    self.assertTrue(packed.is_contiguous())
                    self.assertTrue(torch.equal(packed, expected))
                    self.assertTrue(torch.equal(actual, scales))
                    self.assertLessEqual(sizes.largest, n * k // 8)

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 6),
        "requires SM86",
    )
    def test_cuda(self):
        n, k = 6144, 2048
        torch.manual_seed(418)
        q = torch.randint(-7, 8, (n, k), dtype=torch.int8, device="cuda")
        s = torch.rand(n, k // 32, device="cuda")
        words = original_words(q)
        expected = w4.ops.gptq_marlin_repack(words, size_k=k, size_n=n, num_bits=4)
        scales = w4.marlin_permute_scales(
            s.bfloat16().t().contiguous(), size_k=k, size_n=n, group_size=32
        )
        w4.pack(q, s)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.memory_allocated()
        actual, actual_scales = w4.pack(q, s)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - start
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(actual_scales, scales))
        self.assertLess(peak, n * k * 4)


if __name__ == "__main__":
    unittest.main()
