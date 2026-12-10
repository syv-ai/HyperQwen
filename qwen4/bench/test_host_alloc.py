"""Check hisparse-host-alloc on CPU: python qwen4/bench/test_host_alloc.py

Needs the installed Qwen4 track, no GPU: when the HiSparse host pool (HOST_KV) comes from cudaHostAlloc instead
of a registered torch buffer (a device that cannot read registered host memory through its host address, which
is WSL2, issue #531; or HQ_HOST_ALLOC), and that the pool it then gets is the runtime's memory, in the size
asked for, with no registration left to undo. The CUDA runtime is a stand-in that hands out ordinary memory.
"""
import ctypes
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm.v1.hisparse import hq_host_alloc as ha
from vllm.v1.hisparse import runtime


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


if __name__ == "__main__":
    unittest.main()
