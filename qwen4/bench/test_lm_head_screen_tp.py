"""Check target LM-head dispatch in the installed Qwen4 runtime on CPU."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from vllm.model_executor.layers.quantization import hq_lm_screen, modelopt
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
            patch.object(hq_lm_screen, "LMScreen") as screen,
        ):
            modelopt.ModelOptLinearMethod.process_weights_after_loading(method, head)
        self.assertEqual(screen.call_count, int(expected))
        self.assertIs(getattr(head, "_hq_screen", None), screen.return_value if expected else None)
        method.kernel.process_weights_after_loading.assert_called_once_with(head)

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
