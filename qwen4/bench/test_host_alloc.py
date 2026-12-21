"""Check hisparse-host-alloc and sleep-release-host on CPU: python qwen4/bench/test_host_alloc.py

Needs the installed Qwen4 track, no GPU: when the HiSparse host pool (HOST_KV) comes from cudaHostAlloc instead
of a registered torch buffer (a device that cannot read registered host memory through its host address, which
is WSL2, issue #531; or HQ_HOST_ALLOC), and that the pool it then gets is the runtime's memory, in the size
asked for, with no registration left to undo. The CUDA runtime is a stand-in that hands out ordinary memory.
The sleep tests simulate transfers and failures without creating a GPU context.
"""
import ctypes
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from vllm.v1.hisparse import hq_host_alloc as ha
from vllm.v1.hisparse import runtime

# Image builds have no CUDA driver. Exercise the Python allocator's existing
# fallback for an absent extension and replace its device hooks in the tests.
with patch.dict(sys.modules, {"vllm.cumem_allocator": None}):
    from vllm.device_allocator import AllocationData, cumem


class Runtime:
    """What hq_host_alloc calls of libcudart, on ordinary memory."""

    def __init__(self, attribute=1, attribute_error=0, alloc_error=0, device_offset=0):
        self.attribute, self.attribute_error = attribute, attribute_error
        self.alloc_error, self.device_offset = alloc_error, device_offset
        self.blocks, self.flags, self.freed, self.asked = [], [], [], []
        self.cudaDeviceGetAttribute = self._attribute
        self.cudaHostAlloc = lambda p, size, flags: self._alloc(p, size, flags)
        self.cudaHostGetDevicePointer = lambda p, host, flags: self._device(p, host)
        self.cudaFreeHost = lambda host: self.freed.append(host.value) or 0

    def _attribute(self, value, attribute, device):
        self.asked.append((attribute, device))
        if self.attribute_error:
            return self.attribute_error
        value._obj.value = self.attribute
        return 0

    def _alloc(self, p, size, flags):
        if self.alloc_error:
            return self.alloc_error
        block = (ctypes.c_char * size)()
        self.blocks.append(block)
        self.flags.append(flags)
        p._obj.value = ctypes.addressof(block)
        return 0

    def _device(self, p, host):
        p._obj.value = host.value + self.device_offset
        return 0


class Decision(unittest.TestCase):
    def needed(self, rt=None, env=None, cudart=None):
        environ = {k: v for k, v in os.environ.items() if k != "HQ_HOST_ALLOC"}
        environ.update(env or {})
        cudart = cudart or (lambda: rt)
        with (
            patch.dict(os.environ, environ, clear=True),
            patch.object(ha, "_needed", None),
            patch.object(ha, "_cudart", cudart),
            patch.object(torch.cuda, "current_device", return_value=0),
        ):
            return ha.needed(), ha.needed()

    def test_device_that_reads_registered_memory(self):
        rt = Runtime(attribute=1)
        self.assertEqual(self.needed(rt), (False, False))
        self.assertEqual(rt.asked, [(91, 0)])   # asked once, cudaDevAttrCanUseHostPointerForRegisteredMem

    def test_device_that_does_not(self):
        self.assertEqual(self.needed(Runtime(attribute=0)), (True, True))

    def test_forced(self):
        rt = Runtime(attribute=1)
        self.assertEqual(self.needed(rt, {"HQ_HOST_ALLOC": "1"}), (True, True))
        self.assertEqual(self.needed(Runtime(attribute=0), {"HQ_HOST_ALLOC": "0"}), (False, False))
        self.assertEqual(rt.asked, [])
        self.assertEqual(self.needed(Runtime(attribute=0), {"HQ_HOST_ALLOC": ""}), (True, True))

    def test_a_device_that_cannot_be_asked_keeps_the_registered_pool(self):
        self.assertEqual(self.needed(Runtime(attribute_error=1)), (False, False))

        def no_runtime():
            raise RuntimeError("no CUDA runtime library (libcudart) to call")
        self.assertEqual(self.needed(cudart=no_runtime), (False, False))


class Allocation(unittest.TestCase):
    def test_the_pool_is_the_runtimes_memory(self):
        rt = Runtime()
        with patch.object(ha, "_cudart", lambda: rt):
            t = ha.allocate(8192)
        self.assertEqual((t.dtype, t.shape, t.device.type), (torch.int8, (8192,), "cpu"))
        self.assertEqual(t.data_ptr(), ctypes.addressof(rt.blocks[0]))
        self.assertEqual(rt.flags, [0x01 | 0x02])
        t[:] = 7
        t[4097] = -3
        self.assertEqual((rt.blocks[0][0], rt.blocks[0][4097], rt.blocks[0][8191]), (b"\x07", b"\xfd", b"\x07"))

    def test_failures(self):
        with patch.object(ha, "_cudart", lambda: Runtime(alloc_error=2)), self.assertRaises(RuntimeError):
            ha.allocate(4096)
        rt = Runtime(device_offset=4096)   # the device would read it at another address
        with patch.object(ha, "_cudart", lambda: rt), self.assertRaises(RuntimeError):
            ha.allocate(4096)
        self.assertEqual(rt.freed, [ctypes.addressof(rt.blocks[0])])


class Pool(unittest.TestCase):
    def pool(self, needed):
        rt = Runtime()
        pinned = []
        config = SimpleNamespace(hisparse_shared_host_pool=False)
        with (
            patch.object(ha, "_needed", needed),
            patch.object(ha, "_cudart", lambda: rt),
            patch.object(runtime, "pin_tensor", pinned.append),
            patch.object(runtime, "check_hisparse_host_memory"),
        ):
            pool = runtime.HiSparseHostPool(SimpleNamespace(), config)
            backing = pool.allocate(10000)
            self.assertIs(pool.allocate(10000), backing)
        return pool, backing, rt, pinned

    def test_from_the_runtime(self):
        pool, backing, rt, pinned = self.pool(True)
        self.assertEqual((backing.numel(), pool.registered.numel(), len(rt.blocks)), (10000, 12288, 1))
        self.assertEqual(backing.data_ptr(), ctypes.addressof(rt.blocks[0]))
        self.assertEqual(backing.untyped_storage().data_ptr(), pool.registered.untyped_storage().data_ptr())
        self.assertEqual((pinned, pool.pinned), ([], []))   # nothing registered, nothing to unregister

    def test_registered_as_before(self):
        pool, backing, rt, pinned = self.pool(False)
        self.assertEqual((backing.numel(), pool.registered.numel(), rt.blocks), (10000, 12288, []))
        self.assertEqual(pool.registered.data_ptr() % 4096, 0)
        self.assertEqual(len(pinned), 1)
        self.assertIs(pinned[0], pool.registered)
        self.assertEqual(len(pool.pinned), 1)
        self.assertIs(pool.pinned[0], pool.registered)


class SleepBackups(unittest.TestCase):
    def setUp(self):
        self.allocator = a = cumem.CuMemAllocator()
        self.blocks = a.pointer_to_data
        for ptr, tag in enumerate(("weights", "kv_cache", "other"), 1):
            backup = Mock()
            backup.data_ptr.return_value = 100 + ptr
            backup.is_pinned.return_value = True
            self.blocks[ptr] = AllocationData((0, 64, ptr, ptr), tag, backup, True)

        self.calls = []
        a._copy = Mock(side_effect=lambda src, dst, size: self.calls.append(("copy", dst)))
        a._create_and_map = Mock()
        a._unmap_and_release = Mock()

        def release(backup):
            self.calls.append(("release", backup.data_ptr()))
            backup.is_pinned.return_value = False

        a._release_cpu_backup = Mock(side_effect=release)
        self.runtime = Mock()
        self.runtime.cudaGetLastError.return_value = 0
        self.enterContext(patch.object(cumem, "libcudart", self.runtime))
        self.platform = Mock()
        self.platform.is_cuda.return_value = True
        self.platform.is_rocm.return_value = False
        self.enterContext(patch.object(cumem, "current_platform", self.platform))
        self.config = SimpleNamespace(VLLM_HQ_SLEEP_RELEASE_CPU=True)
        self.enterContext(patch.object(cumem, "envs", self.config, create=True))
        self.enterContext(patch.object(torch.accelerator, "empty_cache"))
        self.sync = self.enterContext(patch.object(
            torch.accelerator, "synchronize", side_effect=lambda d: self.calls.append(("sync", d))
        ))

    def saved(self):
        return [ptr for ptr, data in self.blocks.items() if data.cpu_backup_tensor is not None]

    def test_selective_wake(self):
        self.allocator.wake_up(["weights"])
        self.assertEqual(self.saved(), [2])
        self.assertTrue(self.blocks[2].is_asleep)
        self.assertEqual(self.calls, [
            ("copy", 1), ("sync", 0), ("release", 101),
            ("copy", 3), ("sync", 0), ("release", 103),
        ])
        self.allocator.wake_up(["kv_cache"])
        self.allocator.wake_up()
        self.assertEqual(self.saved(), [])
        self.assertEqual(self.allocator._copy.call_count, 3)

    def test_disabled(self):
        self.config.VLLM_HQ_SLEEP_RELEASE_CPU = False
        self.allocator.wake_up()
        self.assertEqual(self.saved(), [1, 2, 3])
        self.sync.assert_not_called()

    def test_non_cuda(self):
        self.platform.is_cuda.return_value = False
        self.allocator.wake_up()
        self.assertEqual(self.saved(), [1, 2, 3])
        self.sync.assert_not_called()

    def test_discarded(self):
        for data in self.blocks.values():
            data.cpu_backup_tensor = None
        self.allocator.wake_up()
        self.sync.assert_not_called()
        self.allocator._copy.assert_not_called()

    def test_retry_after_middle_copy_fails(self):
        a = self.allocator
        a._copy.side_effect = [None, RuntimeError("transfer"), None, None]
        with self.assertRaisesRegex(RuntimeError, "transfer"):
            a.wake_up()
        self.assertEqual(self.saved(), [2, 3])
        self.assertEqual([d.is_asleep for d in self.blocks.values()], [False, True, True])
        a._unmap_and_release.assert_called_once_with(self.blocks[2].handle)
        a.wake_up()
        self.assertEqual([c.args[1] for c in a._copy.call_args_list], [1, 2, 2, 3])
        self.assertEqual(self.saved(), [])

    def test_retry_after_sync_fails(self):
        self.sync.side_effect = [RuntimeError("sync"), None, None, None, None]
        with self.assertRaisesRegex(RuntimeError, "sync"):
            self.allocator.wake_up()
        self.assertEqual(self.saved(), [1, 2, 3])
        self.assertTrue(self.blocks[1].is_asleep)
        self.allocator.wake_up()
        self.assertEqual(self.saved(), [])

    def test_failed_rollback_requires_restart(self):
        a = self.allocator
        a._copy.side_effect = RuntimeError("transfer")
        a._unmap_and_release.side_effect = RuntimeError("unmap")
        with patch.object(cumem.logger, "exception"), self.assertRaisesRegex(RuntimeError, "transfer"):
            a.wake_up()
        self.assertEqual(self.saved(), [1, 2, 3])
        self.assertFalse(self.blocks[1].is_asleep)
        for action in (a.wake_up, a.sleep, lambda: a.discard("weights")):
            with self.assertRaisesRegex(RuntimeError, "Restart"):
                action()

    def test_sticky_device_error_keeps_mapping(self):
        a = self.allocator
        a._copy.side_effect = RuntimeError("transfer")
        self.runtime.CUDART_CHECK.side_effect = RuntimeError("device")
        with patch.object(cumem.logger, "exception"), self.assertRaisesRegex(RuntimeError, "transfer"):
            a.wake_up()
        a._unmap_and_release.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "Restart"):
            a.wake_up()

    def test_registered_storage_kept_on_unregister_failure(self):
        self.allocator._release_cpu_backup.side_effect = None
        self.allocator.wake_up()
        self.assertEqual(self.saved(), [1, 2, 3])

    def test_next_sleep_allocates_again(self):
        a = self.allocator
        self.blocks[1].cpu_backup_tensor.is_pinned.return_value = False
        a.wake_up()
        a._create_cpu_backup = Mock(return_value=Mock())
        a._create_cpu_backup.return_value.data_ptr.return_value = 400
        a._put_to_sleep(1, self.blocks[1], True)
        a._create_cpu_backup.assert_called_once_with(64)
        a._copy.assert_called_with(1, 400, 64)
        a.wake_up()
        self.assertEqual(self.saved(), [])


if __name__ == "__main__":
    unittest.main()
