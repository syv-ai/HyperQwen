"""Check gdn-prefill-serial (HQ_GDN_PREFILL_SERIAL) on CPU: python qwen4/bench/test_gdn_prefill_serial.py

Needs the installed Qwen4 track, no GPU and no model: the knob's values, which steps take the kernel, and what the
wrapper hands the kernel. The Triton kernel is replaced by a stand-in that runs the same recurrence in torch from
the tensors, strides and constants it is given, as the kernel's pointers would read them, so a wrong stride, view
or flag shows: outputs and final states against the recurrence written out per sequence, for the cache form (with
the null block, an empty sequence and a request without a state), the pool form, the rows of a larger buffer as
the output and inputs that are slices. The kernel itself is checked on a GPU by the module's self-test:
python -m vllm.model_executor.layers.mamba.gdn.hq_gdn_serial
"""
import os
import unittest
from unittest.mock import patch

import torch

from vllm.model_executor.layers.mamba.gdn import hq_gdn_serial as gs

H, HV, K, V, NB = 2, 4, 8, 6, 7


def flat(t):
    """A tensor's memory from its first element on: what a kernel's pointer to it sees."""
    n = t.untyped_storage().nbytes() // t.element_size() - t.storage_offset()
    return torch.as_strided(t, (n,), (1,), t.storage_offset())


class FakeKernel:
    def __init__(self):
        self.grids, self.pool = [], []

    def __getitem__(self, grid):
        self.grids.append(grid)
        return self.run

    def run(self, q, k, v, g, beta, o, h, cu, idx, has, scale, s_idx, s_has, s_h, sq_t, sq_h, sk_t, sk_h, sv_t,
            sv_h, sg_t, sb_t, *, H, HV, K, V, BK, BV, POOL, num_warps, num_stages):
        assert BK >= K and BK & (BK - 1) == 0
        self.pool.append(POOL)
        fq, fk, fv, fg, fb, fo, fh = (flat(t) for t in (q, k, v, g, beta, o, h))
        fi, fs = flat(idx), flat(has)
        ak, av = torch.arange(K), torch.arange(V)
        for n in range(cu.numel() - 1):
            bos, eos = int(cu[n]), int(cu[n + 1])
            if eos <= bos:
                continue
            if POOL:
                slot, load, store = n, True, True
            else:
                slot = int(fi[n * s_idx])
                store = slot > 0
                load = store and bool(fs[n * s_has])
                slot = max(slot, 0)
            for hv in range(HV):
                hh = hv // (HV // H)
                at = slot * s_h + hv * V * K + av[:, None] * K + ak[None, :]
                st = fh[at].float() if load else torch.zeros(V, K)
                for t in range(bos, eos):
                    qq = fq[t * sq_t + hh * sq_h + ak].float() * scale
                    kk = fk[t * sk_t + hh * sk_h + ak].float()
                    vv = fv[t * sv_t + hv * sv_h + av].float()
                    st = st * torch.exp(fg[t * sg_t + hv].float())
                    vv = (vv - st @ kk) * fb[t * sb_t + hv].float()
                    st = st + vv[:, None] * kk[None, :]
                    fo[(t * HV + hv) * V + av] = (st @ qq).to(fo.dtype)
                if store:
                    fh[at] = st.to(fh.dtype)


def inputs(lens, seed=0):
    gen = torch.Generator().manual_seed(seed)
    T = sum(lens)
    q = torch.nn.functional.normalize(torch.randn(1, T, H, K, generator=gen), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(1, T, H, K, generator=gen), dim=-1)
    v = torch.randn(1, T, HV, V, generator=gen)
    g = -torch.nn.functional.softplus(torch.randn(1, T, HV, generator=gen)) * 0.2
    beta = torch.sigmoid(torch.randn(1, T, HV, generator=gen))
    cu = torch.tensor([0] + torch.tensor(lens).cumsum(0).tolist(), dtype=torch.int32)
    cache = torch.randn(NB, HV, V, K, generator=gen) * 0.3
    return q, k, v, g, beta, cu, cache


def close(a, b):
    return torch.allclose(a.double(), b.double(), rtol=1e-4, atol=1e-5)


class Knob(unittest.TestCase):
    def limit(self, value):
        env = {} if value is None else {"HQ_GDN_PREFILL_SERIAL": value}
        with patch.dict(os.environ, env):
            if value is None:
                os.environ.pop("HQ_GDN_PREFILL_SERIAL", None)
            return gs._limit()

    def test_values(self):
        self.assertEqual(self.limit(None), 0)
        self.assertEqual(self.limit(""), 0)
        self.assertEqual(self.limit("0"), 0)
        self.assertEqual(self.limit("512"), 512)
        self.assertEqual(self.limit(" 2048 "), 2048)
        for bad in ("on", "-1", "1.5", "512 tokens"):
            with self.assertRaises(ValueError, msg=bad):
                self.limit(bad)

    def test_which_steps(self):
        with patch.object(gs, "LIMIT", 512):
            self.assertTrue(gs.takes(1, "triton", False, 4))
            self.assertTrue(gs.takes(512, "triton", False, 4))
            self.assertFalse(gs.takes(513, "triton", False, 4))
            self.assertFalse(gs.takes(0, "triton", False, 4))
            self.assertFalse(gs.takes(40, "flashinfer", False, 4))
            self.assertFalse(gs.takes(40, "cutedsl", False, 4))
            self.assertFalse(gs.takes(40, "triton", True, 4))    # a step that stores prefix-cache checkpoints
            self.assertFalse(gs.takes(40, "triton", False, 5))
        with patch.object(gs, "LIMIT", 0):
            self.assertFalse(gs.takes(40, "triton", False, 4))


class Wrapper(unittest.TestCase):
    def setUp(self):
        self.fake = FakeKernel()
        p = patch.object(gs, "_hq_gdn_prefill_serial_kernel", self.fake)
        p.start()
        self.addCleanup(p.stop)

    def test_cache_form(self):
        lens = (5, 0, 7, 3)
        q, k, v, g, beta, cu, cache = inputs(lens)
        before = cache.clone()
        idx = torch.tensor([3, 5, 0, 2], dtype=torch.int32)      # the third request sits on the null block
        has = torch.tensor([True, True, True, False])
        o = gs.hq_gdn_prefill_serial(q, k, v, g, beta, cache, cu, idx, has)
        ref_o, ref_h = gs._reference(q, k, v, g, beta, before, cu, idx, torch.tensor([True, True, False, False]),
                                     K ** -0.5)
        self.assertEqual(tuple(o.shape), (1, sum(lens), HV, V))
        self.assertTrue(close(o, ref_o))
        self.assertTrue(close(cache[3], ref_h[0]))
        self.assertTrue(close(cache[2], ref_h[3]))               # began at zero: no state to go on from
        for b in (0, 1, 4, 5, 6):                                # the null block, an empty sequence, the others
            self.assertTrue(torch.equal(cache[b], before[b]), b)
        self.assertEqual(self.fake.grids, [(1, len(lens) * HV)])
        self.assertEqual(self.fake.pool, [False])

    def test_pool_form_and_block_size(self):
        lens = (4, 9, 2)
        q, k, v, g, beta, cu, cache = inputs(lens, seed=1)
        idx = torch.tensor([6, 1, 4], dtype=torch.int32)
        has = torch.tensor([True, False, True])
        pool = torch.stack([cache[int(i)] if bool(h) else torch.zeros(HV, V, K) for i, h in zip(idx, has)])
        ref_o, ref_h = gs._reference(q, k, v, g, beta, cache, cu, idx, has, K ** -0.5)
        o = gs.hq_gdn_prefill_serial(q, k, v, g, beta, pool, cu, bv=2)
        self.assertTrue(close(o, ref_o))
        for n in range(len(lens)):
            self.assertTrue(close(pool[n], ref_h[n]), n)
        self.assertEqual(self.fake.grids, [(3, len(lens) * HV)])  # V = 6 in blocks of 2
        self.assertEqual(self.fake.pool, [True])
        with self.assertRaises(AssertionError):                   # a pool holds one state per sequence
            gs.hq_gdn_prefill_serial(q, k, v, g, beta, pool[:2], cu)
        with self.assertRaises(AssertionError):                   # indices and the mask come together
            gs.hq_gdn_prefill_serial(q, k, v, g, beta, cache, cu, idx)

    def test_rows_of_a_larger_buffer(self):
        lens = (6, 5)
        q, k, v, g, beta, cu, cache = inputs(lens, seed=2)
        T = sum(lens)
        idx = torch.tensor([2, 3], dtype=torch.int32)
        has = torch.tensor([True, True])
        ref_o, _ = gs._reference(q, k, v, g, beta, cache, cu, idx, has, K ** -0.5)
        buf = torch.zeros(T + 4, HV, V)
        o = gs.hq_gdn_prefill_serial(q, k, v, g, beta, cache.clone(), cu, idx, has, out=buf[3:3 + T])
        self.assertEqual(o.data_ptr(), buf[3:].data_ptr())
        self.assertTrue(close(buf[3:3 + T], ref_o[0]))
        self.assertFalse(bool(buf[:3].any()) or bool(buf[3 + T:].any()))
        with self.assertRaises(AssertionError):
            gs.hq_gdn_prefill_serial(q, k, v, g, beta, cache.clone(), cu, idx, has, out=buf[3:2 + T])

    def test_slices_as_inputs(self):
        lens = (3, 8)
        q, k, v, g, beta, cu, cache = inputs(lens, seed=3)
        T = sum(lens)
        before = cache.clone()
        ref_o, ref_h = gs._reference(q, k, v, g, beta, before, cu, torch.tensor([5, 1]),
                                     torch.tensor([False, True]), K ** -0.5)
        # the prompt rows behind three decode rows; the indices and the mask behind three decodes' entries; the
        # gates as every second column of a wider tensor (not dense in the last dimension)
        pad = lambda t: torch.cat([torch.full_like(t[:, :3], 7.0), t], 1)[:, 3:]   # noqa: E731
        idx = torch.tensor([9, 9, 9, 5, 1], dtype=torch.int32)[3:]
        has = torch.tensor([True, True, True, False, True])[3:]
        wide = lambda t: torch.stack([t, torch.full_like(t, 7.0)], -1).flatten(-2)[..., ::2]   # noqa: E731
        self.assertEqual(wide(g).stride(-1), 2)
        o = gs.hq_gdn_prefill_serial(pad(q), pad(k), pad(v), wide(g), wide(beta), cache, cu, idx, has)
        self.assertTrue(close(o, ref_o))
        self.assertTrue(close(cache[5], ref_h[0]))
        self.assertTrue(close(cache[1], ref_h[1]))

    def test_nothing_to_do(self):
        q, k, v, g, beta, cu, cache = inputs((0,))
        before = cache.clone()
        o = gs.hq_gdn_prefill_serial(q, k, v, g, beta, cache, cu, torch.tensor([2], dtype=torch.int32),
                                     torch.tensor([True]))
        self.assertEqual(tuple(o.shape), (1, 0, HV, V))
        self.assertTrue(torch.equal(cache, before))
        self.assertEqual(self.fake.grids, [])


if __name__ == "__main__":
    unittest.main(verbosity=1)
