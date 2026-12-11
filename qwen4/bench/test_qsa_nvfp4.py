"""qsa-nvfp4-sm86 on the installed Qwen4 track (CUDA below sm_89, no server): the NVFP4 K/V cache of `KV=nvfp4`.

    python qwen4/bench/test_qsa_nvfp4.py        # exit 0 = pass; needs about 1 GB on an idle card

NVFP4 keeps a K or V row as one 4-bit E2M1 code per value and one E4M3 scale per 16 values. Below sm_89 there is
no fp8 hardware, so the patch writes the scale with integer arithmetic and reads both with bit moves, as fp16
times 2^-14. Checked here, at the model's shapes (head_dim 256, 2 K/V heads, 16 query heads, compress ratio 4):

1. The writer (`qsa_store_nvfp4_cache`): the bytes it stores against the format's definition worked out in
   float64 on the CPU: the scale is the E4M3 value nearest to a group's largest magnitude / 6, every value the
   E2M1 magnitude nearest to value / scale, ties to the even code. Random rows over 20 binades, rows of zeros,
   negative zeros, values on the rounding midpoints, magnitudes at both ends of the scale's range.
2. The reader (`qsa_sparse_paged_attention(..., nvfp4=True)`) against attention worked out in float64 over the
   values those bytes stand for, in both ways the kernel takes its selection (block ids with a position, and
   resolved rows with a count) and both kernel configurations (decode and prefill), over rows of the size K and
   V have (queries from flat to peaked). The kernel rounds to bf16 twice (the attention output, then the gated
   output), so a result is not the reference's to the last digit: the yardstick is the stock kernel over a bf16
   cache that holds the same decoded values. The NVFP4 reader passes when no more of its outputs are over one
   bf16 step from float64 than twice the stock kernel's share (or 0.5%), and none farther than the stock
   kernel's farthest (or three steps).
"""
import math
import sys

import torch

D, HKV, HQ, CR = 256, 2, 16, 4
ROW = D // 2 + D // 16
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def e4m3_values() -> torch.Tensor:
    """The values of the codes 0 .. 0x7E (1 sign, 4 exponent bits with bias 7, 3 mantissa bits; 0x7F is NaN)."""
    v = []
    for c in range(0x7F):
        e, m = c >> 3, c & 7
        v.append(2.0 ** -6 * m / 8 if e == 0 else 2.0 ** (e - 7) * (1 + m / 8))
    return torch.tensor(v, dtype=torch.float64)


def ref_encode(rows: torch.Tensor) -> torch.Tensor:
    """[T, H, D] bf16 -> [T, H, ROW] uint8 by the definition, in float64 on the CPU."""
    vals = e4m3_values()
    x = rows.to(torch.float32).cpu()
    t, h, _ = x.shape
    g = x.view(t, h, D // 16, 16)
    a = g.abs().double()
    # the kernel's own input to the scale: fp32 (largest magnitude * fp32(1/6)), clamped to the scale's range
    sc = torch.clamp(g.abs().amax(-1) * torch.tensor(1.0 / 6.0, dtype=torch.float32), 2.0 ** -9, 448.0).double()
    hi = torch.searchsorted(vals, sc).clamp(1, 0x7E)
    lo = hi - 1
    dlo, dhi = (sc - vals[lo]).abs(), (vals[hi] - sc).abs()
    code = torch.where((dlo < dhi) | ((dlo == dhi) & (lo % 2 == 0)), lo, hi)
    s = vals[code][..., None]
    mags = torch.tensor(E2M1, dtype=torch.float64) * s[..., None]             # [T, H, G, 1, 8]
    d = (a[..., None] - mags).abs()                                            # [T, H, G, 16, 8]
    best = d == d.amin(-1, keepdim=True)
    k = torch.arange(8)
    nib = (best * (2 - (k & 1))).argmax(-1)                                    # a tie goes to the even code
    nib = nib | (torch.signbit(g).long() << 3)
    pair = nib.view(t, h, D // 2, 2)
    return torch.cat([(pair[..., 0] | (pair[..., 1] << 4)).to(torch.uint8), code.to(torch.uint8)], -1)


def ref_decode(cache_rows: torch.Tensor) -> torch.Tensor:
    """[..., ROW] uint8 -> [..., D] float64: the values the bytes stand for."""
    b = cache_rows.long()
    packed, code = b[..., : D // 2], b[..., D // 2:]
    nib = torch.stack([packed & 15, packed >> 4], -1).flatten(-2)             # dims 2i, 2i+1
    mag = torch.tensor(E2M1, dtype=torch.float64, device=b.device)[nib & 7]
    mag = torch.where((nib & 8) != 0, -mag, mag)
    s = e4m3_values().to(b.device)[code.clamp(max=0x7E)]
    return mag * s.repeat_interleave(16, -1)


def ref_attention(q, k, v, gate, tokens, valid):
    """float64 attention of each row over its tokens: q [R, HQ, D], k/v [T, HKV, D] (float64, by physical row),
    tokens [R, W] physical rows, valid [R, W]. The kernel's last two steps as they are: the attention output
    rounded to bf16, times sigmoid(gate) in fp32, stored as bf16."""
    out = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
    grp = HQ // HKV
    for r0 in range(0, q.shape[0], 32):
        sl = slice(r0, r0 + 32)
        tk = tokens[sl].clamp(min=0)
        for kvh in range(HKV):
            qq = q[sl, kvh * grp:(kvh + 1) * grp].double()                     # [r, grp, D]
            kk, vv = k[tk, kvh], v[tk, kvh]                                    # [r, W, D]
            sc = torch.einsum("rgd,rwd->rgw", qq, kk) / math.sqrt(D)
            sc = sc.masked_fill(~valid[sl][:, None, :], float("-inf"))
            p = torch.softmax(sc, -1)
            p = torch.where(valid[sl][:, None, :], p, torch.zeros_like(p))    # a row without tokens: zeros
            p = torch.nan_to_num(p)
            out[sl, kvh * grp:(kvh + 1) * grp] = torch.einsum("rgw,rwd->rgd", p, vv).float()
    out = out.to(torch.bfloat16).float() * torch.sigmoid(gate.float())
    return out.to(torch.bfloat16)


def steps_apart(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """How many bf16 steps (2^-7 of the larger magnitude's binade) two bf16 tensors are apart."""
    a, b = a.float(), b.float()
    scale = torch.maximum(a.abs(), b.abs()).clamp(min=1e-30)
    step = torch.exp2(torch.floor(torch.log2(scale)) - 7)
    return (a - b).abs() / step


def main() -> int:
    if not torch.cuda.is_available():
        print("SKIP: CUDA is unavailable")
        return 0
    from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention
    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import qsa_selection_width
    from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4 import qsa_store_nvfp4_cache
    from vllm.platforms import current_platform

    if current_platform.has_device_capability(89):
        print("SKIP: this card has fp8 hardware (sm_89+): the patch's integer path is for sm_80 and sm_86")
        return 0
    dev = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(20261211)
    fails: list[str] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        print(f"{'ok  ' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}")
        if not ok:
            fails.append(name)

    # ---- the cache: NREQ requests of up to WIDTH pages of PAGE tokens, pages handed out in a shuffled order
    PAGE, WIDTH, NREQ = 64, 64, 4
    nb = NREQ * WIDTH + 3
    perm = torch.randperm(nb, generator=gen)[: NREQ * WIDTH].view(NREQ, WIDTH)
    block_table = perm.to(torch.int32).to(dev)
    seq_len = [PAGE * WIDTH, PAGE * WIDTH - 37, 1500, 9]
    slots, req_of, pos_of = [], [], []
    for r, n in enumerate(seq_len):
        p = torch.arange(n)
        slots.append(perm[r, p // PAGE] * PAGE + p % PAGE)
        req_of.append(torch.full((n,), r)); pos_of.append(p)
    slots = torch.cat(slots); t = slots.numel()

    def store(k_rows: torch.Tensor, v_rows: torch.Tensor):
        kv = torch.zeros(nb, HKV, PAGE, 2 * ROW, dtype=torch.uint8, device=dev)   # the layer's layout
        k_cache, v_cache = kv.transpose(1, 2).split(ROW, dim=-1)
        qsa_store_nvfp4_cache(k_cache, slot_map, k_rows)
        qsa_store_nvfp4_cache(v_cache, slot_map, v_rows)
        torch.cuda.synchronize()
        return k_cache, v_cache

    def wide_rows() -> torch.Tensor:
        x = torch.randn(t, HKV, D, generator=gen)
        x = x * torch.exp2(torch.randint(-12, 9, (t, HKV, D // 16, 1), generator=gen).float()).expand(t, HKV, D // 16, 16).reshape(t, HKV, D)
        x[5] = 0.0                                             # a row of zeros
        x[6, :, ::3] = -0.0                                    # negative zeros among values
        x[7] = torch.where(torch.rand(HKV, D, generator=gen) < 0.5, torch.zeros(HKV, D), x[7])
        # values on the midpoints between two E2M1 magnitudes of a group whose scale is exact (largest value 6)
        mid = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, -6.0])
        x[8] = mid.repeat(HKV, D // 16)
        x[9] = mid.repeat(HKV, D // 16) * 2.0 ** -4
        x[10] = 448.0 * 6.0 * 1.5                              # past the largest scale
        x[11] = 2.0 ** -9 * 6.0 * 0.25                         # under the smallest
        g = torch.arange(D // 16).float()                      # scales among the subnormal codes and just past them
        x[12] = (6.0 * (1.0 + 0.25 * g) * 2.0 ** -9).repeat_interleave(16).repeat(HKV, 1)
        x[13] = (6.0 * (5.0 + 0.25 * g) * 2.0 ** -9).repeat_interleave(16).repeat(HKV, 1)
        return x.to(torch.bfloat16).to(dev)

    slot_map = slots.to(dev)
    untouched = torch.ones(nb * PAGE, dtype=torch.bool); untouched[slots] = False

    # ---- 1. the writer
    k_rows, v_rows = wide_rows(), wide_rows()
    k_cache, v_cache = store(k_rows, v_rows)
    for name, cache, rows in (("K", k_cache, k_rows), ("V", v_cache, v_rows)):
        got = cache.reshape(nb * PAGE, HKV, ROW)[slot_map].cpu()
        want = ref_encode(rows)
        bad_scale = int((got[..., D // 2:] != want[..., D // 2:]).sum())
        bad_code = int((got[..., : D // 2] != want[..., : D // 2]).sum())
        check(f"writer, {name}: {t} rows x {HKV} heads", bad_scale == 0 and bad_code == 0,
              f"{bad_scale} of {got[..., D // 2:].numel()} scale bytes and {bad_code} of {got[..., : D // 2].numel()} "
              f"code bytes differ from the definition")
    check("writer: slots that got no row stay zero", int(k_cache.reshape(nb * PAGE, HKV, ROW)[untouched.to(dev)].any()) == 0)
    codes = k_cache.reshape(nb * PAGE, HKV, ROW)[slot_map][..., D // 2:]
    print(f"     scale codes written: {int(codes.min())} .. {int(codes.max())} ({codes.unique().numel()} different)")

    # ---- 2. the reader: rows of the size K and V have, the values their bytes stand for, a bf16 cache of those
    def model_rows() -> torch.Tensor:
        x = torch.randn(t, HKV, D, generator=gen)
        x = x * torch.exp2(torch.rand(t, HKV, D // 16, 1, generator=gen) * 3 - 2).expand(t, HKV, D // 16, 16).reshape(t, HKV, D)
        return x.to(torch.bfloat16).to(dev)

    k_cache, v_cache = store(model_rows(), model_rows())
    k_val = ref_decode(k_cache.reshape(nb * PAGE, HKV, ROW))
    v_val = ref_decode(v_cache.reshape(nb * PAGE, HKV, ROW))
    exact = bool((k_val.to(torch.bfloat16).double() == k_val).all() and (v_val.to(torch.bfloat16).double() == v_val).all())
    check("every decoded value is a bf16 value", exact)
    kv16 = torch.zeros(nb, HKV, PAGE, 2 * D, dtype=torch.bfloat16, device=dev)
    k16, v16 = kv16.transpose(1, 2).split(D, dim=-1)
    k16.copy_(k_val.to(torch.bfloat16).view(nb, PAGE, HKV, D))
    v16.copy_(v_val.to(torch.bfloat16).view(nb, PAGE, HKV, D))

    def judge(name, out, ref, stock):
        sa = steps_apart(out, ref); n = out.numel()
        over = int((sa > 1).sum()); far = float(sa.max())
        detail = f"against float64 {int((sa == 0).sum()) * 100.0 / n:.1f}% the same, {over} of {n} over one bf16 step, the farthest {far:.2f}"
        if stock is None:
            ok = over <= 0.005 * n and far <= 3.0
        else:
            sb = steps_apart(stock, ref); over_b = int((sb > 1).sum()); far_b = float(sb.max())
            detail += (f"; the stock kernel over the decoded values {int((sb == 0).sum()) * 100.0 / n:.1f}%, {over_b}, {far_b:.2f}; "
                       f"NVFP4 against stock: the farthest {float(steps_apart(out, stock).max()):.2f}")
            ok = over <= max(2 * over_b, 0.005 * n) and far <= max(far_b, 3.0)
        check(name, ok and bool(torch.isfinite(out.float()).all()), detail)

    def stock_call(*args, **kw):
        try:
            return qsa_sparse_paged_attention(*args, **kw)
        except Exception as e:  # the bf16 cache is not a path the track serves from: judged against float64 alone then
            print(f"     (no stock kernel over a bf16 cache here: {type(e).__name__}: {str(e)[:120]})")
            return None

    req_all = torch.cat(req_of); pos_all = torch.cat(pos_of)
    for label, nrows, prefill, topk in (("decode, 48 rows, 16 blocks", 48, False, 16), ("decode, 96 rows, 512 blocks", 96, False, 512),
                                        ("prefill, 1,024 rows, 512 blocks", 1024, True, 512), ("prefill, 200 rows, 16 blocks", 200, True, 16)):
        width = qsa_selection_width(topk, CR)
        pick = torch.randint(0, t, (nrows,), generator=gen)
        pick[0] = 0; pick[1] = sum(seq_len[:1]) - 1; pick[2] = t - 1           # a first token, a full request, a short one
        req, pos = req_all[pick], pos_all[pick]
        peak = torch.exp2(torch.rand(nrows, 1, 1, generator=gen) * 5 - 2)      # scores from flat to one token
        q = (torch.randn(nrows, HQ, D, generator=gen) * peak).to(torch.bfloat16).to(dev)
        gate = torch.randn(nrows, HQ, D, generator=gen).to(torch.bfloat16).to(dev)
        token_to_req = req.to(torch.int32).to(dev)
        positions = pos.to(torch.int64).to(dev)
        # block ids: up to topk distinct complete blocks below the position, valid entries first, -1 behind them
        blocks = torch.full((nrows, topk), -1, dtype=torch.int32)
        tokens = torch.full((nrows, width), -1, dtype=torch.long)
        for i in range(nrows):
            visible = (int(pos[i]) + 1) // CR
            n = min(visible, topk)
            ids = torch.randperm(visible, generator=gen)[:n]
            blocks[i, :n] = ids.to(torch.int32)
            logical = (ids[:, None] * CR + torch.arange(CR)).flatten()
            tail = torch.arange(visible * CR, int(pos[i]) + 1)
            logical = torch.cat([logical, tail])
            tokens[i, : logical.numel()] = perm[int(req[i]), logical // PAGE] * PAGE + logical % PAGE
        blocks = blocks.to(dev); tokens = tokens.to(dev); valid = tokens >= 0
        ref = ref_attention(q, k_val, v_val, gate, tokens, valid)
        out = qsa_sparse_paged_attention(q, k_cache, v_cache, blocks, block_table, token_to_req, prefill,
                                         output_gate=gate, positions=positions, compress_ratio=CR, nvfp4=True)
        stock = stock_call(q, k16, v16, blocks, block_table, token_to_req, prefill,
                           output_gate=gate, positions=positions, compress_ratio=CR)
        torch.cuda.synchronize()
        judge(f"reader, block ids: {label}", out, ref, stock)
        # the same selection as resolved rows with a count (the cache view's own row numbering)
        stride = k_cache.stride(0) // k_cache.stride(1)
        phys = torch.where(valid, (tokens // PAGE) * stride + tokens % PAGE, torch.full_like(tokens, -1)).to(torch.int32)
        counts = valid.sum(1).to(torch.int32)
        stride16 = k16.stride(0) // k16.stride(1)
        phys16 = torch.where(valid, (tokens // PAGE) * stride16 + tokens % PAGE, torch.full_like(tokens, -1)).to(torch.int32)
        out = qsa_sparse_paged_attention(q, k_cache, v_cache, phys, block_table, token_to_req, prefill,
                                         output_gate=gate, valid_counts=counts, nvfp4=True)
        stock = stock_call(q, k16, v16, phys16, block_table, token_to_req, prefill,
                           output_gate=gate, valid_counts=counts)
        torch.cuda.synchronize()
        judge(f"reader, resolved rows: {label}", out, ref, stock)

    print("PASS" if not fails else f"FAIL: {len(fails)} check(s): {'; '.join(fails)}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
