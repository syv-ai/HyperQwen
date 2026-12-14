"""Exercise the overlay's CPU paths without a model or a CUDA device."""

import ctypes
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

root = Path(sys.argv.pop(1))
for source in root.rglob("*.py"):
    compile(source.read_bytes(), str(source), "exec")
spec = importlib.util.spec_from_file_location(
    "wsl_stage", root / "v1/hisparse/wsl_stage.py"
)
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)


class TestStage(unittest.TestCase):
    def test_private_pool_only(self):
        parallel = SimpleNamespace(world_size=1, data_parallel_size=1)
        config = SimpleNamespace(parallel_config=parallel)
        kv = SimpleNamespace(hisparse_shared_host_pool=False)
        with patch.object(stage.alloc, "needed", return_value=True):
            stage.check_config(config, kv)
            kv.hisparse_shared_host_pool = True
            with self.assertRaises(RuntimeError):
                stage.check_config(config, kv)
            kv.hisparse_shared_host_pool = False
            parallel.world_size = 2
            with self.assertRaises(RuntimeError):
                stage.check_config(config, kv)

    def test_pageable_pool(self):
        with patch.object(stage, "backing", None):
            pool = stage.newpool(8193)
            self.assertEqual(pool.data_ptr() % 4096, 0)
            self.assertEqual(pool.numel(), 8193)
            self.assertIs(pool, stage.newpool(8193))
            with self.assertRaises(RuntimeError):
                stage.newpool(8194)
            with self.assertRaises(ValueError):
                stage.dma(torch.zeros(1), torch.zeros(1), torch.ones(1))

    def test_bounds_and_reuse(self):
        with patch.object(stage, "windows", {}), patch.object(
            stage.alloc,
            "allocate",
            side_effect=lambda n: torch.empty(n, dtype=torch.int8),
        ), patch.object(stage, "MAX_MAPPED_BYTES", stage.WINDOW_ROWS * 32):
            window = stage.window(1, 8)
            self.assertIs(window, stage.window(1, 8))
            self.assertIsNot(window, stage.window(2, 8))
            with self.assertRaises(RuntimeError):
                stage.window(1, 9)

    def test_callback_layout(self):
        self.assertEqual(ctypes.sizeof(stage.Job), 56)
        self.assertEqual(stage.Job.plan.offset, 52)

    def test_graph_selection(self):
        full, fast = Mock(), Mock()
        with patch.object(stage, "resident", False):
            stage.replay("a", {"a": full}, {"a": fast})
            stage.resident = True
            stage.replay("a", {"a": full}, {"a": fast})
            stage.replay("b", {"b": full}, {"a": fast})
        self.assertEqual(full.replay.call_count, 2)
        fast.replay.assert_called_once()

    def test_only_compact_can_skip(self):
        ops = stage.StageOps()
        with patch.object(stage, "capturing_resident", True), patch.object(
            ops, "_move"
        ) as move:
            ops.hisparse_gather_compact()
            move.assert_not_called()
            ops.hisparse_gather_plan()
            move.assert_called_once_with(True)


if __name__ == "__main__":
    unittest.main()
