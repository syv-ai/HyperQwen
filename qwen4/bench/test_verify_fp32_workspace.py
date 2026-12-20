# SPDX-License-Identifier: Apache-2.0
"""Run with python qwen4/bench/test_verify_fp32_workspace.py on the patched wheel.

CPU checks for storage reuse, whole-request chunk boundaries and exclusions.
Only the device and allocator are simulated. No model or server is needed.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
    RejectionSampler,
    _iter_request_chunks,
    get_max_chunk_logits,
)

VOCAB = 248320
ROW = VOCAB * 4
LIMIT = get_max_chunk_logits(VOCAB)


class WorkspaceTest(unittest.TestCase):
    def setUp(self):
        native = (object(), object(), object())
        self.sampler = SimpleNamespace(
            _hq_native=native,
            logits_processors=list(native),
            trace_replay_state=None,
            return_sampling_mask=False,
            needs_logits_processing=np.array([True] * 42),
        )
        self.worker = SimpleNamespace(
            _hq_buffer=None,
            _hq_stream=None,
            sampler=self.sampler,
            num_speculative_steps=2,
            enable_adaptive_verification=False,
            use_block_verification=False,
            synthetic_conditional_rates=None,
            fly_window_size=0,
            watermark_key=None,
        )
        self.batch = SimpleNamespace(
            num_reqs=42,
            req_ids=[str(i) for i in range(42)],
            idx_mapping_np=np.arange(42),
            cu_num_logits_np=np.arange(43) * 3,
        )
        self.logits = SimpleNamespace(
            device=torch.device("cpu"), is_cuda=True, shape=(126, VOCAB)
        )
        self.stream = self.enterContext(patch.object(torch.cuda, "current_stream"))
        self.mem = self.enterContext(
            patch.object(torch.cuda, "mem_get_info", return_value=(200 * ROW, 0))
        )
        self.capture = self.enterContext(
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False)
        )

    def choose(self, probs=None):
        return RejectionSampler._hq_workspace(
            self.worker, self.logits, self.batch, probs, LIMIT
        )

    def test_limit_reuse_and_stream(self):
        cap, area = self.choose()
        self.assertEqual(cap, 63)
        self.assertEqual(area.dtype, torch.float32)
        self.assertEqual(area.shape, (63, VOCAB))
        self.assertIs(self.choose()[1], area)
        self.mem.assert_called_once()
        self.stream.return_value = object()
        self.assertEqual(self.choose(), (LIMIT, None))

    def test_low_memory_and_whole_requests(self):
        for k in (2, 3, 7):
            step = k + 1
            self.worker._hq_buffer = None
            self.worker.num_speculative_steps = k
            self.logits.shape = (42 * step, VOCAB)
            self.batch.cu_num_logits_np = np.arange(43) * step
            self.mem.return_value = (2 * step * ROW - 1, 0)
            self.assertEqual(self.choose(), (step, None))
            self.mem.return_value = (6 * step * ROW - 1, 0)
            cap, area = self.choose()
            self.assertEqual(area.shape[0], cap)
            self.assertEqual(cap, 2 * step)
            spans = list(_iter_request_chunks(self.batch.cu_num_logits_np, cap))
            self.assertEqual(spans, [(i, i + 2) for i in range(0, 42, 2)])

    def test_custom_before_and_after_first_use(self):
        with patch.object(self.sampler, "_hq_native", None):
            self.assertEqual(self.choose(), (LIMIT, None))
        self.mem.assert_not_called()
        _, area = self.choose()
        current = self.sampler.logits_processors
        for other in (current + [object()], current[::-1], [object()] + current[1:]):
            with patch.object(self.sampler, "logits_processors", other):
                self.assertEqual(self.choose(), (LIMIT, None))
        self.assertIs(self.choose()[1], area)

    def test_exclusions_do_not_allocate(self):
        self.assertEqual(self.choose((1, 1)), (LIMIT, None))
        for obj, attr, value in (
            (self.worker, "enable_adaptive_verification", True),
            (self.worker, "use_block_verification", True),
            (self.worker, "num_speculative_steps", 4),
            (self.worker, "fly_window_size", 4),
            (self.worker, "watermark_key", 2),
            (self.worker, "synthetic_conditional_rates", [0.2]),
            (self.sampler, "return_sampling_mask", True),
            (self.sampler, "trace_replay_state", object()),
            (self.sampler, "needs_logits_processing", np.zeros(42, dtype=bool)),
            (self.logits, "is_cuda", False),
            (self.logits, "shape", (125, VOCAB)),
            (self.logits, "shape", (126, VOCAB // 2)),
            (self.batch, "req_ids", ["_warmup_"] * 42),
        ):
            with self.subTest(attr=attr), patch.object(obj, attr, value):
                self.assertEqual(self.choose(), (LIMIT, None))
        self.capture.return_value = True
        self.assertEqual(self.choose(), (LIMIT, None))
        self.mem.assert_not_called()


if __name__ == "__main__":
    unittest.main()
