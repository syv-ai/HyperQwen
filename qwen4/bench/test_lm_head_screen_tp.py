"""Check target LM-head dispatch in the installed Qwen4 runtime on CPU."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from vllm.model_executor.layers.quantization import hq_head_block, hq_lm_screen, modelopt
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead


class TargetScreenTest(unittest.TestCase):
    def check_screen(self, tp_size, enabled, expected):
        head = ParallelLMHead.__new__(ParallelLMHead)
        torch.nn.Module.__init__(head)
        head.tp_size = tp_size
        head.weight = torch.nn.Parameter(torch.zeros(2, 128, dtype=torch.uint8), requires_grad=False)
        head.weight_scale = torch.ones(2, 1)
        method = SimpleNamespace(
            spec=SimpleNamespace(weight=modelopt.kInt8Static, activation=None),
            akey=None, wkey=Mock(), fmt=Mock(), kernel=Mock(),
        )
        with (
            patch.dict(os.environ, {"HQ_LM_SCREEN": str(int(enabled))}),
            patch.object(torch.cuda, "get_device_capability", return_value=(8, 6)),
            patch.object(modelopt, "is_weights_pre_processed", return_value=False),
            patch.object(modelopt, "maybe_fuse_global_scales"),
            patch.object(hq_head_block, "PATH", None),
            patch.object(hq_lm_screen, "LMScreen") as screen,
        ):
            modelopt.ModelOptLinearMethod.process_weights_after_loading(method, head)
        self.assertEqual(screen.call_count, int(expected))
        self.assertIs(getattr(head, "_hq_screen", None), screen.return_value if expected else None)
        method.kernel.process_weights_after_loading.assert_called_once_with(head)
        if expected:
            self.assertTrue(screen.call_args.kwargs["uint8b128"])
            self.assertEqual(screen.call_args.args[0].data_ptr(), head.weight.data_ptr())

    def test_biased_screen_matches_signed_planes(self):
        # All 256 byte values, full tiles, a partial tile and non-adjacent rows.
        rows = 8201
        data = torch.arange(rows * 256, dtype=torch.int32).reshape(rows, 256)
        raw = (data + torch.arange(rows)[:, None]).to(torch.uint8)
        original = raw.clone()
        scales = torch.arange(rows * 2, dtype=torch.float32).reshape(rows, 2)
        signed = (raw.to(torch.int16) - 128).to(torch.int8)
        props = SimpleNamespace(multi_processor_count=1)
        for keep in (None, torch.arange(rows - 1, 3, -1), torch.tensor([2, 8, 8200])):
            with self.subTest(filtered=keep is not None), patch.object(
                torch.cuda, "get_device_properties", return_value=props
            ):
                old_q = signed if keep is None else signed[keep]
                s = scales if keep is None else scales[keep]
                expected = hq_lm_screen.LMScreen(old_q, s, keep, rows)
                actual = hq_lm_screen.LMScreen(raw, s, keep, rows, uint8b128=True)
                for name in ("h", "l", "s", "col"):
                    torch.testing.assert_close(getattr(actual, name), getattr(expected, name), rtol=0, atol=0)
                self.assertTrue(torch.equal(raw, original))

    def test_unsharded_target_keeps_screen(self):
        self.check_screen(1, True, True)

    def test_sharded_target_uses_normal_head(self):
        self.check_screen(2, True, False)

    def test_disabled_screen(self):
        for size in (1, 2):
            with self.subTest(tp_size=size):
                self.check_screen(size, False, False)


if __name__ == "__main__":
    unittest.main()
