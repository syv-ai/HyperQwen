"""Swap the routed experts of a HyperQwen Qwen4 checkpoint (SRC, e.g. NVFP4 from convert_q4.py) for the int4 experts
of another checkpoint of the same model (EXPERTS), as ModelOpt INT4_PB_WO. EXPERTS is a GPTQ checkpoint (e.g.
GPTQModel: bits 4, sym, desc_act false) or a compressed-tensors one (e.g. llm-compressor's AWQ or GPTQ: W4A16 or
W4A16_ASYM, pack-quantized).

Per expert projection its tensors become
                       GPTQ       compressed-tensors
  weight               qweight.T  weight_packed       int32 [out, in/8]: value k of a row at bits 4*(k%8), uint4
  weight_scale         scales.T   weight_scale        bf16 [out, in/group_size]
  weight_zero_point    -          weight_zero_point   int32 [out/8, in/group_size]: row n at bits 4*(n%8), uint4
The last one is for an asymmetric scheme only; without it the zero point is 8. A GPTQ checkpoint is taken only if it
needs nothing else: every zero point is the symmetric one (8; the `gptq` v1 format stores zero-1) and g_idx is the
identity grouping. A compressed-tensors checkpoint is taken only if what surrounds the experts is SRC's: AWQ can
divide the experts' input by a scale and fold it into the norm before them, and SRC has no such norm.
Every other tensor and file of SRC is kept as is: shards without routed experts, PLE, vision and the W4 GDN sidecar
are hardlinked, and the MTP experts stay in their format.
config.json and hf_quant_config.json declare the target's experts INT4_PB_WO with the group size of EXPERTS, and
`"symmetric": false` if they have zero points.
DST must not exist yet and must be on SRC's filesystem (hardlinks); a run that fails removes it.

    python qwen4/scripts/int4_experts.py SRC EXPERTS DST
"""
import argparse, json, os, re, shutil
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("experts"); ap.add_argument("dst")
a = ap.parse_args()

# routed experts of the target only: mtp.layers.0.mlp.experts keeps its own format
EXPERT = re.compile(r"^(model\.language_model\.layers\.(\d+)\.mlp\.experts)\.(\d+)\.(gate|up|down)_proj\.(\w+)$")
LAYER = re.compile(r"^model\.language_model\.layers\.\d+\.")


def experts_config(d):
    cfg = json.load(open(os.path.join(d, "config.json")))
    q = cfg.get("quantization_config") or cfg.get("text_config", {}).get("quantization_config")
    if q is None and os.path.exists(os.path.join(d, "quantize_config.json")):
        q = json.load(open(os.path.join(d, "quantize_config.json")))
    return q


def ct_config(q, names):
    """(group_size, symmetric) of the scheme a compressed-tensors config gives the experts, which must be one."""
    def targeted(name, targets):
        return any(t == name or t.startswith("re:") and re.match(t[3:], name) for t in targets)

    def group(name):  # as vLLM resolves it: ignore, then names and regexes in the config's order, then the class
        if targeted(name, q.get("ignore") or ()):
            return None
        return next((g for g, c in groups.items() if targeted(name, c["targets"])),
                    next((g for g, c in groups.items() if "Linear" in c["targets"]), None))

    groups = q["config_groups"]
    used = {group(name) for name in names}
    if len(used) != 1 or None in used:
        raise SystemExit(f"need one scheme for every routed expert, got {sorted(used, key=str)} of {list(groups)}")
    g = groups[used.pop()]
    w = g["weights"]
    takes = {"num_bits": (4,), "type": ("int",), "strategy": ("group",), "group_size": (32, 64, 128),  # Marlin's
             "symmetric": (True, False), "actorder": (None, "static", "weight")}  # "group" reorders the columns
    wrong = {k: w.get(k) for k, v in takes.items() if w.get(k) not in v}
    if wrong or g.get("input_activations") or (g.get("format") or q.get("format")) != "pack-quantized":
        raise SystemExit(f"need pack-quantized int4 experts without activation quantization or group act-order, at "
                         f"group size 32, 64 or 128, got {wrong or g}")
    return w["group_size"], w["symmetric"]


def gptq_config(q):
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

    def shard(self, k):
        f = self.map[k]
        if f not in self.h:
            self.h[f] = safe_open(os.path.join(self.d, f), "pt")
        return self.h[f]

    def get(self, k):
        return self.shard(k).get_tensor(k)

    def dtype(self, k):
        return self.shard(k).get_slice(k).get_dtype()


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
src, xp = Shards(a.src), Shards(a.experts)
# every projection is keyed by its weight's shard; EXPERTS must have all the tensors of each
projections = {(m.group(1), int(m.group(3)), m.group(4)): f for k, f in src.map.items()
               if (m := EXPERT.match(k)) and m.group(5) == "weight"}
if not projections:
    raise SystemExit("no routed expert weights (model.language_model.layers.N.mlp.experts.E.*_proj.weight) in SRC")
bases = [f"{layer}.{e}.{p}_proj" for layer, e, p in projections]
QUANT = experts_config(a.experts)
CT = bool(QUANT) and QUANT.get("quant_method") == "compressed-tensors"
if CT:
    GS, SYM = ct_config(QUANT, bases)
    TENSORS = ("weight_packed", "weight_scale") + (() if SYM else ("weight_zero_point",))
else:
    (GS, ZERO), SYM = gptq_config(QUANT), True
    TENSORS = ("qweight", "qzeros", "scales")
missing = [f"{b}.{t}" for b in bases for t in TENSORS if f"{b}.{t}" not in xp.map]
if missing:
    raise SystemExit(f"EXPERTS lacks {len(missing)} expert tensors, e.g. {missing[:3]}")
if CT:
    # the layers' tensors that neither side quantizes: router, norms, hyper-connections
    same = [k for k in sorted(src.map) if LAYER.match(k) and not EXPERT.match(k) and not k.endswith("_scale")
            and k in xp.map and src.dtype(k) == xp.dtype(k) == "BF16"]
    for k in same:
        if not torch.equal(src.get(k), xp.get(k)):
            raise SystemExit(f"{k} is not the same in SRC and EXPERTS: a scale moved out of the experts, or another "
                             f"model; these experts would be wrong in SRC")
    print(f"{len(same)} bf16 tensors of the layers are the same in SRC and EXPERTS", flush=True)
os.makedirs(a.dst)  # fails if DST exists: no stale files, no writing over SRC


def ct_expert(base, out, inp):
    """INT4_PB_WO tensors of one projection from its compressed-tensors ones: the same layout."""
    got = [xp.get(f"{base}.{s}") for s in TENSORS]
    want = [(torch.int32, (out, inp // 8)), (got[1].dtype, (out, inp // GS)), (torch.int32, (out // 8, inp // GS))]
    if [(t.dtype, tuple(t.shape)) for t in got] != want[:len(got)]:
        raise SystemExit(f"{base}: {[(s, t.dtype, tuple(t.shape)) for s, t in zip(TENSORS, got)]} "
                         f"do not match [{out}, {inp}] at group {GS}")
    got[1] = got[1].to(torch.bfloat16)
    return dict(zip(("weight", "weight_scale", "weight_zero_point"), got))


def gptq_expert(base, out, inp):
    """INT4_PB_WO tensors of one projection from its GPTQ ones."""
    qw, qz, sc = (xp.get(f"{base}.{s}") for s in TENSORS)
    if (qw.dtype != torch.int32 or tuple(qw.shape) != (inp // 8, out) or tuple(sc.shape) != (inp // GS, out)
            or qz.dtype != torch.int32 or tuple(qz.shape) != (inp // GS, out // 8)):
        raise SystemExit(f"{base}: qweight {tuple(qw.shape)} / qzeros {tuple(qz.shape)} / scales {tuple(sc.shape)} "
                         f"do not match [{inp}, {out}] at group {GS}")
    if not bool((unpack(qz.T.contiguous()) == ZERO).all()):  # qzeros [in/GS, out/8], packed along out
        raise SystemExit(f"{base}: zero points other than the symmetric one")
    gk = f"{base}.g_idx"
    if gk in xp.map and not torch.equal(xp.get(gk).long(), torch.arange(inp) // GS):
        raise SystemExit(f"{base}: g_idx is not the identity grouping (act-order)")
    return {"weight": qw.T.contiguous(), "weight_scale": sc.T.contiguous().to(torch.bfloat16)}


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
            for name, t in (ct_expert if CT else gptq_expert)(base, o, i2 * 2).items():
                out[f"{base}.{name}"], weight_map[f"{base}.{name}"] = t, f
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
        ql[layer] = {"quant_algo": "INT4_PB_WO", "group_size": GS} | ({} if SYM else {"symmetric": False})


for m in qmaps:
    set_experts(m)
if hq is not None:
    save_json(hq, "hf_quant_config.json")
save_json(cfg, "config.json")
index = load_json("model.safetensors.index.json")
index["weight_map"] = dict(sorted(weight_map.items()))
index.get("metadata", {}).pop("total_size", None)
save_json(index, "model.safetensors.index.json")
print(f"{len(layers)} MoE layers INT4_PB_WO g{GS}{'' if SYM else ' with zero points'} -> {a.dst}")
