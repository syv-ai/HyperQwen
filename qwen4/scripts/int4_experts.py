"""Swap the routed experts of a HyperQwen Qwen4 checkpoint (SRC, e.g. NVFP4 from convert_q4.py) for the int4 experts
of a GPTQ checkpoint of the same model (GPTQ, e.g. GPTQModel: bits 4, sym, desc_act false), as ModelOpt INT4_PB_WO.

Per expert projection the GPTQ tensors become
  weight       = qweight.T   int32 [out, in/8]: value k of a row at bits 4*(k%8), stored as q+8 (uint4b8)
  weight_scale = scales.T    bf16 [out, in/group_size]
after checking that they need nothing else: every zero point is the symmetric one (8; the `gptq` v1 format stores
zero-1) and g_idx is the identity grouping. Every other tensor and file of SRC is kept as is: shards without routed
experts, PLE, vision and the W4 GDN sidecar are hardlinked, and the MTP experts stay in their format.
config.json and hf_quant_config.json declare the target's experts INT4_PB_WO with the GPTQ group size.
DST must not exist yet and must be on SRC's filesystem (hardlinks); a run that fails removes it.

    python qwen4/scripts/int4_experts.py SRC GPTQ DST
"""
import argparse, json, os, re, shutil
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("gptq"); ap.add_argument("dst")
a = ap.parse_args()

# routed experts of the target only: mtp.layers.0.mlp.experts keeps its own format
EXPERT = re.compile(r"^(model\.language_model\.layers\.(\d+)\.mlp\.experts)\.(\d+)\.(gate|up|down)_proj\.(\w+)$")


def gptq_config(d):
    cfg = json.load(open(os.path.join(d, "config.json")))
    q = cfg.get("quantization_config") or cfg.get("text_config", {}).get("quantization_config")
    if q is None and os.path.exists(os.path.join(d, "quantize_config.json")):
        q = json.load(open(os.path.join(d, "quantize_config.json")))
    if not q or q.get("bits") != 4 or not q.get("sym") or q.get("desc_act"):
        raise SystemExit(f"need a 4-bit, symmetric, desc_act-free GPTQ checkpoint, got {q}")
    fmt = q.get("checkpoint_format", q.get("format", "gptq"))
    if fmt not in ("gptq", "gptq_v2"):
        raise SystemExit(f"unsupported GPTQ checkpoint_format {fmt!r}")
    if q.get("group_size") not in (32, 64, 128):  # what Marlin's MoE kernel takes
        raise SystemExit(f"group_size {q.get('group_size')}: Marlin takes 32, 64 or 128")
    return q["group_size"], 7 if fmt == "gptq" else 8


def unpack(q):
    """int32 [R, C] -> int32 [8R, C]: the 8 nibbles of each row, low bits first."""
    shifts = torch.arange(0, 32, 4, dtype=torch.int32).view(1, 8, 1)
    return ((q.unsqueeze(1) >> shifts) & 0xF).reshape(-1, q.shape[1])


class Shards:
    def __init__(self, d):
        self.d = d; self.map = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]; self.h = {}

    def get(self, k):
        f = self.map[k]
        if f not in self.h:
            self.h[f] = safe_open(os.path.join(self.d, f), "pt")
        return self.h[f].get_tensor(k)


def load_json(name):
    path = os.path.join(a.src, name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def save_json(obj, name):
    with open(os.path.join(a.dst, name), "w") as f:
        json.dump(obj, f, indent=2)


# the quantized_layers maps to rewrite, found before anything is written
hq, cfg = load_json("hf_quant_config.json"), load_json("config.json")
cq = cfg.get("quantization_config") or cfg.get("text_config", {}).get("quantization_config") or {}
qmaps = [m for m in ((hq.get("quantization") or hq).get("quantized_layers") if hq else None,
                     (cq.get("quantization") or cq).get("quantized_layers")) if m is not None]
if not qmaps:
    raise SystemExit("SRC declares no quantized_layers in hf_quant_config.json or config.json")
GS, ZERO = gptq_config(a.gptq)
src, gq = Shards(a.src), Shards(a.gptq)
# every projection is keyed by its weight's shard; the GPTQ side must have all three tensors of each
projections = {(m.group(1), int(m.group(3)), m.group(4)): f for k, f in src.map.items()
               if (m := EXPERT.match(k)) and m.group(5) == "weight"}
if not projections:
    raise SystemExit("no routed expert weights (model.language_model.layers.N.mlp.experts.E.*_proj.weight) in SRC")
missing = [f"{l}.{e}.{p}_proj.{t}" for l, e, p in projections for t in ("qweight", "qzeros", "scales")
           if f"{l}.{e}.{p}_proj.{t}" not in gq.map]
if missing:
    raise SystemExit(f"GPTQ lacks {len(missing)} expert tensors, e.g. {missing[:3]}")
os.makedirs(a.dst)  # fails if DST exists: no stale files, no writing over SRC


def int4_expert(base, out, inp):
    """INT4_PB_WO weight and weight_scale of one projection from its GPTQ tensors."""
    qw, qz, sc = (gq.get(f"{base}.{s}") for s in ("qweight", "qzeros", "scales"))
    if (qw.dtype != torch.int32 or tuple(qw.shape) != (inp // 8, out) or tuple(sc.shape) != (inp // GS, out)
            or qz.dtype != torch.int32 or tuple(qz.shape) != (inp // GS, out // 8)):
        raise SystemExit(f"{base}: qweight {tuple(qw.shape)} / qzeros {tuple(qz.shape)} / scales {tuple(sc.shape)} "
                         f"do not match [{inp}, {out}] at group {GS}")
    if not bool((unpack(qz.T.contiguous()) == ZERO).all()):  # qzeros [in/GS, out/8], packed along out
        raise SystemExit(f"{base}: zero points other than the symmetric one")
    gk = f"{base}.g_idx"
    if gk in gq.map and not torch.equal(gq.get(gk).long(), torch.arange(inp) // GS):
        raise SystemExit(f"{base}: g_idx is not the identity grouping (act-order)")
    return qw.T.contiguous(), sc.T.contiguous().to(torch.bfloat16)


def convert():
    weight_map = dict(src.map)
    by_file = {}
    for k, f in src.map.items():
        by_file.setdefault(f, []).append(k)
    for f in sorted(by_file):
        experts = sorted(p for p, pf in projections.items() if pf == f)
        others = [k for k in by_file[f] if not EXPERT.match(k)]
        for k in by_file[f]:
            if EXPERT.match(k):
                del weight_map[k]
        if not experts and len(others) == len(by_file[f]):
            os.link(os.path.join(a.src, f), os.path.join(a.dst, f))
            continue
        out = {k: src.get(k) for k in others}
        for layer, e, proj in experts:
            base = f"{layer}.{e}.{proj}_proj"
            w = src.get(f"{base}.weight")
            if w.dtype != torch.uint8:
                raise SystemExit(f"{base}.weight is {w.dtype}: SRC's experts must be NVFP4 (uint8, two values a byte)")
            o, i2 = w.shape
            out[f"{base}.weight"], out[f"{base}.weight_scale"] = int4_expert(base, o, i2 * 2)
            weight_map[f"{base}.weight"] = weight_map[f"{base}.weight_scale"] = f
        if out:
            save_file(out, os.path.join(a.dst, f), metadata={"format": "pt"})
        print(f"{f}: {len(experts)} expert projections -> INT4_PB_WO g{GS}", flush=True)
    return weight_map, set(by_file)


try:
    weight_map, shard_files = convert()
except BaseException:
    shutil.rmtree(a.dst)
    raise
layers = {layer for layer, _, _ in projections}

# every other file of SRC, hardlinked; the configs and the index are rewritten below
REWRITTEN = {"config.json", "hf_quant_config.json", "model.safetensors.index.json"}
for name in os.listdir(a.src):
    s, d = os.path.join(a.src, name), os.path.join(a.dst, name)
    if name in REWRITTEN or name in shard_files:
        continue
    if os.path.isdir(s):
        shutil.copytree(s, d, copy_function=os.link)
    else:
        os.link(s, d)


def set_experts(ql):
    for layer in layers:
        for k in [k for k in ql if k.startswith(layer + ".")]:
            del ql[k]
        ql[layer] = {"quant_algo": "INT4_PB_WO", "group_size": GS}


for m in qmaps:
    set_experts(m)
if hq is not None:
    save_json(hq, "hf_quant_config.json")
save_json(cfg, "config.json")
index = load_json("model.safetensors.index.json")
index["weight_map"] = dict(sorted(weight_map.items()))
index.get("metadata", {}).pop("total_size", None)
save_json(index, "model.safetensors.index.json")
print(f"{len(layers)} MoE layers INT4_PB_WO g{GS} -> {a.dst}")
