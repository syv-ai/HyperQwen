"""Single-GPU HiSparse with a normal CPU cache and a bounded CUDA-mapped row window per stream."""

import ctypes as C
import os
from pathlib import Path

import torch
from vllm.logger import init_logger
from vllm.v1.hisparse import hq_host_alloc as alloc

log = init_logger(__name__)
native = C.CDLL(str(Path(__file__).with_name("stage.so")))
P = C.c_void_p


class Job(C.Structure):
    _fields_ = [
        ("source", P),
        ("stage", P),
        ("indices", P),
        ("limits", P),
        ("rows", C.c_int64),
        ("row_bytes", C.c_int),
        ("n", C.c_int),
        ("k", C.c_int),
        ("plan", C.c_int),
    ]


native.stage_async.argtypes = [P, C.POINTER(Job), P, P]
native.dma.argtypes = [P, P, P, P, C.c_int, P, P]
# One worker, one pool. Graph callbacks retain pointers into these dictionaries.
# Dropping them before outstanding replays finish would leave dangling pointers.
enable_resident_graph = os.getenv("HQ_WSL_RESIDENT_GRAPH") == "1"
resident = capturing_resident = False
WINDOW_ROWS = 16384
MAX_MAPPED_BYTES = 680 * 1024**2
staged_calls = 0
windows = {}
jobs = {}
backing = None


def check_config(vllm_config, kv):
    parallel = vllm_config.parallel_config
    if (
        parallel.world_size != 1
        or parallel.data_parallel_size != 1
        or kv.hisparse_shared_host_pool
        or torch.version.hip is not None
        or not alloc.needed()
    ):
        raise RuntimeError(
            "WSL staging needs a single CUDA worker and a private HiSparse pool using HQ_HOST_ALLOC"
        )


def replay(desc, full, fast):
    if resident and desc in fast:
        fast[desc].replay()
    else:
        full[desc].replay()


def newpool(size):
    global backing
    if backing is None:
        backing = torch.empty((size + 4096,), dtype=torch.int8, device="cpu")
        off = (-backing.data_ptr()) % 4096
        backing = backing[off : off + size]
        log.info("HiSparse allocated %d bytes of pageable host KV", size)
    if backing.numel() != size:
        raise RuntimeError("Host pool size changed")
    return backing


def dma(src, dst, sizes):
    if not sizes.numel():
        return
    if backing is None:
        raise RuntimeError("Host pool has not been allocated")
    if not all(
        t.device.type == "cpu"
        and t.is_contiguous()
        and t.dtype == torch.int64
        and t.numel() == sizes.numel()
        for t in [src, dst, sizes]
    ):
        raise ValueError("expected contiguous host int64 DMA descriptors")
    base = backing.data_ptr()
    stream = torch.cuda.current_stream()
    err = native.dma(
        stream.cuda_stream,
        src.data_ptr(),
        dst.data_ptr(),
        sizes.data_ptr(),
        sizes.numel(),
        base,
        base + backing.numel(),
    )
    if err:
        raise RuntimeError(f"HiSparse pageable DMA failed {err}")


def window(stream, width):
    key = stream, width
    if key not in windows:
        nr = WINDOW_ROWS
        size = nr * (width + 8)
        if sum(s.numel() for s in windows.values()) + size > MAX_MAPPED_BYTES:
            raise RuntimeError("pinned window budget exceeded")
        windows[key] = alloc.allocate(size)
        log.info("HiSparse staging %d bytes, %d windows", size, len(windows))
    return windows[key]


class StageOps:
    def __getattr__(self, name):
        return getattr(torch.ops._C_cache_ops, name)

    def _move(self, host, hot, index, dest, control, plan):
        nr = WINDOW_ROWS
        # Prefill supplies one mask per row. Decode supplies one count per query.
        if host.device.type != "cpu" or not host.is_contiguous() or host.ndim != 2:
            raise ValueError("expected a contiguous host row matrix")
        if not index.numel():
            return
        if not all(
            t.is_cuda and t.dtype == torch.int32 and t.is_contiguous()
            for t in (index, dest, control)
        ):
            raise ValueError("expected contiguous CUDA int32 descriptors")
        if index.shape != dest.shape or index.ndim != 2:
            raise ValueError("expected matching index and destination matrices")
        if (plan and control.numel() != index.numel()) or (
            not plan and control.numel() < index.shape[0]
        ):
            raise ValueError("expected one mask per row or one count per query")
        if not hot.is_cuda or any(
            t.device != hot.device for t in (index, dest, control)
        ):
            raise ValueError("all device buffers must be on the same GPU")
        if plan:
            index, dest, control = [a.view(-1, 1) for a in (index, dest, control)]
        else:
            control = control.view(-1)[: index.shape[0]]
        n, k = index.shape
        if not 0 < k <= nr:
            raise ValueError("row count exceeds the staging window")
        width = host.element_size() * host.shape[1]
        if width <= 0 or width != hot.shape[-1] * hot.element_size():
            raise ValueError("incompatible hot and host rows")
        stream = torch.cuda.current_stream().cuda_stream
        # Reuse a window only within the same stream. CUDA orders the host
        # callback between the ID copies and the original gather kernel.
        buf = window(stream, width)
        data = buf[: nr * width].view(host.dtype).view(nr, host.shape[1])
        step = nr // k
        for off in range(0, n, step):
            sub = slice(off, off + step)
            ids, to, limits = index[sub], dest[sub], control[sub]
            if plan:
                ids, to, limits = [a.view(1, -1) for a in (ids, to, limits)]
            rows, cols = ids.shape
            key = (
                host.data_ptr(),
                buf.data_ptr(),
                host.shape[0],
                width,
                rows,
                cols,
                plan,
            )
            if key not in jobs:
                addr = buf.data_ptr() + nr * width
                jobs[key] = Job(
                    host.data_ptr(),
                    buf.data_ptr(),
                    addr,
                    addr + nr * 4,
                    host.shape[0],
                    width,
                    rows,
                    cols,
                    int(plan),
                )
            err = native.stage_async(
                stream, C.byref(jobs[key]), ids.data_ptr(), limits.data_ptr()
            )
            if err:
                raise RuntimeError(f"HiSparse mapped staging failed {err}")
            mapped = torch.arange(
                ids.numel(), device=ids.device, dtype=torch.int32
            ).view_as(ids)
            mapped.masked_fill_((ids < 0) | (ids >= host.shape[0]), -1)
            fn = (
                torch.ops._C_cache_ops.hisparse_gather_plan
                if plan
                else torch.ops._C_cache_ops.hisparse_gather_compact
            )
            fn(data, hot, mapped, to, limits)

    def hisparse_gather_plan(self, *args):
        return self._move(*args, True)

    def hisparse_gather_compact(self, *args):
        global staged_calls
        if capturing_resident:
            return
        staged_calls += 1
        return self._move(*args, False)
