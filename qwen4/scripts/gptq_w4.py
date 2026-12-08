"""GPTQ int4 for the GDN projections (w4-gdn): symmetric -7..7, one bf16 scale per 32 input columns chosen by an
MSE-optimal clip of the bf16 weights (static groups), columns processed in act-order. Inputs: the Hessians written by
w4_calibrate.py and the bf16 RadixArk release; output: the sidecar that serve.sh passes as HQ_W4_SIDECAR, with
<vllm prefix>.q (int8 -7..7, [N, K]) and <vllm prefix>.s (bf16, [N, K/32]) per layer.

    python qwen4/scripts/gptq_w4.py HESS_DIR SRC_CHECKPOINT /models/q4-sm86-v2/w4_gptq.safetensors

Prints, per layer, the relative output error tr(D H D^T) / tr(W H W^T) of round-to-nearest and of GPTQ."""
import glob, json, os, re, sys, time
import torch
from safetensors import safe_open
from safetensors.torch import save_file

GS = int(os.environ.get("GS", "32"))
DAMP = float(os.environ.get("DAMP", "0.01"))
hdir, src, out = sys.argv[1], sys.argv[2], sys.argv[3]
pat = re.compile(sys.argv[4] if len(sys.argv) > 4 else r"linear_attn\.(in_proj|out_proj)")
wmap = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]


def load(name):
    with safe_open(os.path.join(src, wmap[name]), "pt", device="cuda") as f:
        return f.get_tensor(name)


def scales(W):
    N, K = W.shape
    g = W.view(N, K // GS, GS)
    amax = g.abs().amax(-1).clamp(min=1e-8)
    best_s, best_e = None, None
    for c in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75):
        sc = (amax * c / 7.0).to(torch.bfloat16).float()
        e = ((torch.round(g / sc[..., None]).clamp(-7, 7) * sc[..., None] - g) ** 2).sum(-1)
        if best_e is None:
            best_e, best_s = e, sc
        else:
            m = e < best_e
            best_e = torch.where(m, e, best_e)
            best_s = torch.where(m, sc, best_s)
    return best_s


def gptq(W, H, S, bs=128):
    W = W.float().clone()
    N, K = W.shape
    H = H.clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    perm = torch.argsort(torch.diag(H), descending=True)
    W = W[:, perm]
    H = H[perm][:, perm]
    cs = S.repeat_interleave(GS, dim=1)[:, perm]
    H += DAMP * torch.mean(torch.diag(H)) * torch.eye(K, device=H.device)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    Q = torch.zeros_like(W)
    for i1 in range(0, K, bs):
        i2 = min(i1 + bs, K)
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        E1 = torch.zeros_like(W1)
        Hi = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            w = W1[:, i]
            sc = cs[:, i1 + i]
            q = torch.clamp(torch.round(w / sc), -7, 7) * sc
            Q1[:, i] = q
            err = (w - q) / Hi[i, i]
            W1[:, i:] -= err[:, None] @ Hi[i, i:][None, :]
            E1[:, i] = err
        Q[:, i1:i2] = Q1
        W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    return Q[:, torch.argsort(perm)]


def proxy(W, Wq, H):
    D = (W - Wq).float()
    return (torch.einsum("nk,kl,nl->", D, H, D) / torch.einsum("nk,kl,nl->", W.float(), H, W.float())).item()


res = {}
t0 = time.time()
for hf in sorted(glob.glob(os.path.join(hdir, "*.pt"))):
    prefix = os.path.basename(hf)[:-3]
    if not pat.search(prefix):
        continue
    m = re.search(r"layers\.(\d+)\.linear_attn\.(in_proj\w*|out_proj)", prefix)
    i, kind = int(m.group(1)), m.group(2)
    base = f"model.language_model.layers.{i}.linear_attn."
    if kind == "out_proj":
        W = load(base + "out_proj.weight").float()
    else:
        W = torch.cat([load(base + "in_proj_qkv.weight"), load(base + "in_proj_z.weight")], 0).float()
    d = torch.load(hf)
    H = (d["H"] / d["n"]).cuda().float()
    S = scales(W)
    Wr = (torch.round(W.view(W.shape[0], -1, GS) / S[..., None]).clamp(-7, 7) * S[..., None]).view_as(W)
    Wg = gptq(W, H, S)
    pr, pg = proxy(W, Wr, H), proxy(W, Wg, H)
    q = torch.round(Wg.view(W.shape[0], -1, GS) / S[..., None]).clamp(-7, 7).to(torch.int8).view_as(W)
    res[prefix + ".q"] = q.cpu()
    res[prefix + ".s"] = S.to(torch.bfloat16).cpu()
    print(f"{prefix}: {tuple(W.shape)} n={d['n']} rel. output error RTN {pr:.5f} GPTQ {pg:.5f}  ({time.time() - t0:.0f}s)",
          flush=True)
save_file(res, out)
print("wrote", out, len(res) // 2, "layers")
