"""Rewrite RadixArk Qwen4-35B-A3B-NVFP4 for a 24 GB SM86 card.
Dense bf16 linears -> ModelOpt INT8_PB_WO (int8 weight, bf16 scale per GS input columns), served on SM86 by the
w8a16-triton patch (Marlin W8A16 elsewhere). Routed experts stay NVFP4.
Options: --lm-head int8|bf16, --mtp keep|drop|quant (quant: MTP experts NVFP4, MTP dense int8),
--vision drop|keep (keep: the vision tower as it is in SRC, bf16, in vision.safetensors; serve.sh VISION=1)."""
import argparse, json, os, re, shutil, glob
import torch
from safetensors import safe_open
from safetensors.torch import save_file
ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("dst")
ap.add_argument("--gs", type=int, default=128)
ap.add_argument("--lm-head", default="int8")
ap.add_argument("--mtp", default="quant")
ap.add_argument("--embed", default="nvfp4")
ap.add_argument("--dense", default="int8")
ap.add_argument("--vision", default="drop", choices=("drop", "keep"))
a = ap.parse_args()
GS = a.gs
DENSE = re.compile(r"(linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|self_attn\.(q_proj|k_proj|v_proj|o_proj|indexer\.index_qk_proj)"
                   r"|mlp\.shared_expert\.(gate_proj|up_proj|down_proj)|ple\.(key_proj|value_proj)|fc_embedding|fc_hidden)\.weight$")
def q_int8(w):
    w = w.float(); o, i = w.shape
    g = w.view(o, i // GS, GS)
    s = g.abs().amax(-1).clamp(min=1e-8) / 127.0
    q = torch.round(g / s[..., None]).clamp(-127, 127).to(torch.int8).view(o, i)
    return q, s.to(torch.bfloat16)
E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6])
def _nvfp4_rows(w, s2):
    w = w.float(); o, i = w.shape
    g = w.view(o, i // 16, 16)
    bs = (g.abs().amax(-1) / 6.0 / s2).clamp(max=448.0).to(torch.float8_e4m3fn)
    scale = bs.float() * s2
    x = g / scale.clamp(min=1e-12)[..., None]
    mag = x.abs().clamp(max=6.0)
    idx = (mag[..., None] - E2M1).abs().argmin(-1)
    code = (idx | ((x < 0).to(torch.long) << 3)).to(torch.uint8).view(o, i)
    return code[:, 0::2] | (code[:, 1::2] << 4), bs
def q_nvfp4(w, amax=None):
    """ModelOpt NVFP4: per-16 e4m3 block scale times global fp32 scale_2; two e2m1 per byte, even col low nibble.
    amax: the maximum that sets scale_2 (default: w's own). The gate and up halves of an expert pass their common
    maximum: vLLM fuses them into w13 and keeps one scale_2, gate's.
    Rows go in chunks of ~1M elements: the nearest-level search makes float32 temporaries 8x the weight, which for
    the 248k x 2048 embedding was ~38 GB (OOM in a 34 GB container, #499 review). Same bytes as one pass."""
    o, i = w.shape
    s2 = (w.abs().max() if amax is None else amax).float().clamp(min=1e-8) / (6.0 * 448.0)
    step = max(1, (1 << 20) // i)
    packed = torch.empty(o, i // 2, dtype=torch.uint8)
    bs = torch.empty(o, i // 16, dtype=torch.float8_e4m3fn)
    for r in range(0, o, step):
        packed[r:r + step], bs[r:r + step] = _nvfp4_rows(w[r:r + step], s2)
    return packed, bs, s2.reshape(()).float(), torch.tensor(1.0)  # input_scale unused by W4A16
os.makedirs(a.dst, exist_ok=True)
idx = json.load(open(f"{a.src}/model.safetensors.index.json"))
files = sorted(set(idx["weight_map"].values()))
if a.vision == "keep" and not any(k.startswith("model.visual.") for k in idx["weight_map"]):
    raise SystemExit(f"--vision keep: {a.src} has no model.visual.* tensors")
qlayers = {}; newmap = {}
SHARED = os.path.join(os.path.dirname(os.path.abspath(a.dst)), "_shared")
os.makedirs(SHARED, exist_ok=True)
NGRAM_FILE = "ple-ngram.safetensors"
ngram_shared = os.path.join(SHARED, NGRAM_FILE)
ngram = {}  # the 19 GB PLE table: written once, hardlinked into every variant
VISION_FILE = "vision.safetensors"
vision = {}
for f in files:
    out = {}
    with safe_open(f"{a.src}/{f}", "pt") as sf:
        for k in sf.keys():
            if k.startswith("model.visual"):
                if a.vision == "keep": vision[k] = sf.get_tensor(k); newmap[k] = VISION_FILE
                continue
            if k.startswith("mtp") and a.mtp == "drop": continue
            if ".ple.ple_embedding.ngram_embedding.shard_" in k:
                if not os.path.exists(ngram_shared): ngram[k] = sf.get_tensor(k)
                newmap[k] = NGRAM_FILE
                continue
            t = sf.get_tensor(k)
            base = k[:-len(".weight")] if k.endswith(".weight") else None
            if DENSE.search(k) and (not k.startswith("mtp") or a.mtp == "quant") and t.dtype == torch.bfloat16:
                if a.dense == "nvfp4":
                    pk, bs, s2, _ = q_nvfp4(t)
                    out[k] = pk; out[base + ".weight_scale"] = bs; out[base + ".weight_scale_2"] = s2
                    qlayers[base] = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
                else:
                    q, s = q_int8(t); out[k] = q; out[base + ".weight_scale"] = s
                    qlayers[base] = {"quant_algo": "INT8_PB_WO", "group_size": GS}
            elif k == "model.language_model.embed_tokens.weight" and a.embed == "nvfp4":
                pk, bs, s2, _ = q_nvfp4(t)
                b = "model.language_model.embed_tokens"
                out[k] = pk; out[b + ".weight_scale"] = bs; out[b + ".weight_scale_2"] = s2.reshape(1)
                qlayers[b] = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
            elif k == "lm_head.weight" and a.lm_head == "int8":
                q, s = q_int8(t); out[k] = q; out["lm_head.weight_scale"] = s
                qlayers["lm_head"] = {"quant_algo": "INT8_PB_WO", "group_size": GS}
            elif a.mtp == "quant" and k.startswith("mtp.layers.0.mlp.experts.") and t.dim() == 3:
                # fused [E, out, in] bf16 MTP experts -> per-expert NVFP4 tensors
                proj = k.split(".")[-1]  # gate_up_proj | down_proj
                for e in range(t.shape[0]):
                    if proj == "gate_up_proj":
                        half = t.shape[1] // 2
                        parts = {"gate_proj": t[e, :half], "up_proj": t[e, half:]}
                    else:
                        parts = {"down_proj": t[e]}
                    # one scale_2 per fused tensor. With one per half, vLLM scaled every up_proj by gate's scale_2
                    # (0.36x to 3.06x of its own over the 256 experts) and logged "w1_weight_scale_2 must match
                    # w3_weight_scale_2" (PR #499)
                    amax = t[e].abs().max()
                    for pn, w in parts.items():
                        b = f"mtp.layers.0.mlp.experts.{e}.{pn}"
                        pk, bs, s2, ins = q_nvfp4(w, amax)
                        out[b + ".weight"] = pk; out[b + ".weight_scale"] = bs
                        out[b + ".weight_scale_2"] = s2; out[b + ".input_scale"] = ins
                qlayers["mtp.layers.0.mlp.experts"] = {"quant_algo": "NVFP4", "group_size": 16}
            else:
                out[k] = t
    save_file(out, f"{a.dst}/{f}", metadata={"format": "pt"})
    for k in out: newmap[k] = f
    print("wrote", f, len(out), flush=True)
del out
if vision:
    save_file(vision, f"{a.dst}/{VISION_FILE}", metadata={"format": "pt"})
    print("wrote", VISION_FILE, len(vision), flush=True)
    del vision
elif os.path.exists(f"{a.dst}/{VISION_FILE}"):
    os.remove(f"{a.dst}/{VISION_FILE}")  # left by an earlier --vision keep into the same DST
if ngram:
    save_file(ngram, ngram_shared + ".tmp", metadata={"format": "pt"}); os.replace(ngram_shared + ".tmp", ngram_shared)
if os.path.exists(f"{a.dst}/{NGRAM_FILE}"): os.remove(f"{a.dst}/{NGRAM_FILE}")
os.link(ngram_shared, f"{a.dst}/{NGRAM_FILE}")
json.dump({"metadata": {}, "weight_map": newmap}, open(f"{a.dst}/model.safetensors.index.json", "w"))
for p in glob.glob(f"{a.src}/*"):
    n = os.path.basename(p)
    if n.endswith(".safetensors") or n == "model.safetensors.index.json": continue
    if os.path.isdir(p): shutil.copytree(p, f"{a.dst}/{n}", dirs_exist_ok=True)
    else: shutil.copy(p, f"{a.dst}/{n}")
def fix_q(q):
    q["quantized_layers"].update(qlayers)
    key = "ignore" if "ignore" in q else "exclude_modules"
    keep = []
    for ig in q[key]:
        if re.search(r"(linear_attn|self_attn|ple\.key_proj|ple\.value_proj)\*?$", ig): continue
        if ig.endswith("shared_expert*"): continue
        if ig == "lm_head" and "lm_head" in qlayers: continue
        if ig == "model.language_model.embed_tokens" and ig in qlayers: continue
        if ig == "mtp*" and a.mtp == "quant": continue
        keep.append(ig)
    if a.mtp == "quant":
        keep += ["mtp.hyper_connection_mixer*", "mtp.layers.0.attn_hyper_connection*", "mtp.layers.0.mlp_hyper_connection*",
                 "mtp.layers.0.mlp.gate", "mtp.layers.0.mlp.shared_expert_gate"]
    q[key] = keep
    return q
cfg = json.load(open(f"{a.dst}/config.json"))
cfg["quantization_config"] = fix_q(cfg["quantization_config"])
if "config_groups" in cfg["quantization_config"]: del cfg["quantization_config"]["config_groups"]
json.dump(cfg, open(f"{a.dst}/config.json", "w"), indent=2)
if os.path.exists(f"{a.dst}/hf_quant_config.json"):
    h = json.load(open(f"{a.dst}/hf_quant_config.json"))
    hq = h.get("quantization", h)
    fix_q(hq)
    json.dump(h, open(f"{a.dst}/hf_quant_config.json", "w"), indent=2)
print("quantized layers added:", len(qlayers))
