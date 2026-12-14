"""GPU smoke test for the WSL overlay. No model weights needed."""

import torch
from vllm import _custom_ops  # noqa: F401 -- load compiled cache ops
from vllm.v1.hisparse import wsl_stage as x
from vllm.v1.hisparse.backend import CUDAHiSparseBackend

torch.cuda.init()
CUDAHiSparseBackend().check_available()
print("stage loaded", flush=True)
cuda = torch.device("cuda")
op = x.StageOps()
nr = 60000
width = 1024
base = x.newpool(6 * 2**30)
host = base[-nr * width :].view(nr, width)
host.random_(-120, 120)
dev = torch.zeros((120, 160, width), device=cuda, dtype=host.dtype)
f = dev.view(-1, width)


def it(a):
    return torch.tensor(a, device=cuda, dtype=torch.int32)


src = it([[43001, 30002, 59001, 7000], [55942, 34009, 19002, 934]])
dest = it([[0, 1, 2, 3], [4, 5, 6, 7]])
cnt = it([3, 4])


def step():
    op.hisparse_gather_compact(host, dev, src, dest, cnt)


s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for i in range(3):
        step()
s.synchronize()
assert torch.equal(f[:3].cpu(), host[src[0, :3].cpu().long()])
print("eager OK", flush=True)
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g, stream=s):
    step()
for i in range(5):
    src.add_(1)
    g.replay()
    assert torch.equal(f[4:8].cpu(), host[src[1].cpu().long()])
print("graph OK", flush=True)
ids = torch.arange(18000, device=cuda, dtype=torch.int32).view(1, -1)
op.hisparse_gather_plan(host, dev, ids + 31000, ids, torch.ones_like(ids))
assert torch.equal(f[:18000].cpu(), host[31000:49000])
print("plan OK", flush=True)


def arg(n):
    return torch.tensor([n], dtype=torch.int64)


x.dma(arg(host.data_ptr()), arg(dev.data_ptr()), arg(width * 12))
x.dma(arg(dev.data_ptr()), arg(host.data_ptr() + width * 14), arg(width * 12))
torch.cuda.synchronize()
assert torch.equal(host[:12], host[14:26])
print("DMA OK", flush=True)
