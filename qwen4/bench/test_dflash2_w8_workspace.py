"""Compare packed W8 tensors and scales with the original full conversion."""

import unittest
from types import SimpleNamespace

import torch

from vllm.model_executor.models.hq_dflash2 import _to_w8


class W8Test(unittest.TestCase):
    def compare(self, device):
        torch.manual_seed(1397)
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            for n, k in ((1, 128), (129, 2048), (513, 1024), (3073, 4096)):
                with self.subTest(dtype=dtype, n=n, k=k):
                    w = torch.randn((n, k), dtype=dtype, device=device)
                    w[0].zero_()
                    if n > 1:
                        w[-1, 0] = 127
                    old = w.clone()
                    layer = SimpleNamespace(weight=torch.nn.Parameter(w))
                    wf = w.float().view(n, k // 128, 128)
                    s = (wf.abs().amax(-1).clamp_min_(1e-12) / 127.0).to(torch.bfloat16)
                    q = torch.round(wf / s.float().unsqueeze(-1)).clamp_(-127, 127)
                    _to_w8(layer)
                    self.assertTrue(torch.equal(old, w))
                    self.assertEqual(layer.weight.numel(), 0)
                    self.assertTrue(torch.equal(layer._hq_wq, q.to(torch.int8).view(n, k)))
                    self.assertTrue(torch.equal(layer._hq_ws, s))
                    self.assertTrue(layer._hq_wq.is_contiguous())
                    self.assertTrue(layer._hq_ws.is_contiguous())

    def test_cpu(self):
        self.compare("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "no CUDA device")
    def test_cuda(self):
        self.compare("cuda")


if __name__ == "__main__":
    unittest.main()
