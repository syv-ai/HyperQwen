"""CPU-only preflight and read-only verification for requant_mtp_gptq.py.

requant_mtp_gptq.py runs its whole body at import, so the reusable checks live
here, importable (and testable) without CUDA, vLLM or compressed_tensors.

preflight() runs before the destination dir is created: it names every missing
input (a Hessian module, a copied file, the bf16 backup) instead of letting the
script die with a KeyError after half populating the destination.

verify_output() reloads the finished artifact read-only and checks the export
contract that export_mtp.py and prepare/quant_mtp.py establish: packed int32
weights, positive finite fp16 scales in group-128 geometry, a weight_map with
no stale bf16 mtp keys, and a group_3 whose targets and num_bits match the
request. It never rewrites the artifact, so a failed verification still leaves
a complete written dir behind. requant_mtp_gptq.py additionally gates each
module's GPTQ rel err against --max-rel-err (default 0.25: a catastrophic
calibration-mismatch gate, with headroom over the ~0.147 int4 mean recorded
in drafter/README.md, not a quality bar).
"""
import json
import os

import torch
from safetensors import SafetensorError
from safetensors import safe_open

MTP_LINEARS = ["mtp.fc", "mtp.layers.0.mlp.down_proj", "mtp.layers.0.mlp.gate_proj", "mtp.layers.0.mlp.up_proj",
               "mtp.layers.0.self_attn.q_proj", "mtp.layers.0.self_attn.k_proj", "mtp.layers.0.self_attn.v_proj",
               "mtp.layers.0.self_attn.o_proj"]
SHARD = "model_extra_tensors.safetensors"
# every file requant_mtp_gptq.py opens, links or copies from the source dir
REQUIRED_SOURCE_FILES = ["chat_template.jinja", "generation_config.json", "processor_config.json",
                         "quantization_config.json", "tokenizer_config.json", "config.json",
                         "model.safetensors.index.json", "mtp_draft_vocab_ids.pt", "tokenizer.json", SHARD]


def _index_problems(directory):
    try:
        with open(os.path.join(directory, "model.safetensors.index.json")) as f:
            data = json.load(f)
        mapping = data.get("weight_map") if isinstance(data, dict) else None
        if not isinstance(mapping, dict) or not mapping or not all(isinstance(s, str) for s in mapping.values()):
            return ["expected a nonempty weight_map with shard names"]
        return [f"missing referenced shard {s}" for s in sorted(set(mapping.values()))
                if os.path.basename(s) != s or not os.path.isfile(os.path.join(directory, s))]
    except (OSError, ValueError) as exc:
        return [f"cannot load index: {exc}"]


def preflight(src_dir, hessians_path, orig_dir, linears=MTP_LINEARS):
    """Check every input before the destination is touched.

    Returns a list of named problems; empty means every file the script will
    open exists and the hessians cover all `linears`.
    """
    problems = []
    src, orig = src_dir.rstrip("/"), orig_dir.rstrip("/")
    problems.extend(_index_problems(src))
    for name in REQUIRED_SOURCE_FILES:
        if not os.path.exists(os.path.join(src, name)):
            problems.append(f"source dir {src} is missing {name}")
    bak = os.path.join(orig, SHARD + ".bak-mtp")
    if not os.path.exists(bak):
        problems.append(f"--orig dir {orig} is missing {SHARD}.bak-mtp (the bf16 backup)")
    else:
        with safe_open(bak, "pt") as f:
            keys = set(f.keys())
        for m in linears:
            if m + ".weight" not in keys:
                problems.append(f"{bak} lacks the bf16 {m}.weight")
    if not os.path.exists(hessians_path):
        problems.append(f"hessians file {hessians_path} not found")
    else:
        HS = torch.load(hessians_path, map_location="cpu")
        ref = _reference_shapes(orig_dir, linears)
        for m in linears:
            if m not in HS:
                problems.append(f"hessians {hessians_path} lack a Hessian for '{m}'")
            elif m in ref and (len(ref[m]) != 2 or not torch.is_tensor(HS[m])
                               or tuple(HS[m].shape) != (ref[m][1], ref[m][1])):
                problems.append(f"invalid Hessian dimensions for {m}")
    return problems


def _reference_shapes(orig_dir, linears):
    """bf16 {module: (out, in)} from the --orig backup; header reads only."""
    path = os.path.join(orig_dir.rstrip("/"), SHARD + ".bak-mtp")
    try:
        with safe_open(path, "pt") as f:
            return {m: tuple(f.get_slice(m + ".weight").get_shape())
                    for m in linears if m + ".weight" in f.keys()}
    except Exception:
        return {}


def verify_output(model_dir, bits, orig_dir, group=128, linears=MTP_LINEARS, src_dir=None):
    """Treat malformed metadata and unreadable tensor files as validation failures."""
    try:
        return (_index_problems(model_dir)
                + _verify_output(model_dir, bits, orig_dir, group, linears, src_dir))
    except (SafetensorError, OSError, TypeError, AttributeError, ValueError) as exc:
        return [f"invalid requant artifact: {exc}"]


def _verify_output(model_dir, bits, orig_dir, group=128, linears=MTP_LINEARS, src_dir=None):
    """Read-only check of a finished requant artifact; returns named problems."""
    problems = []
    root = model_dir.rstrip("/")
    try:
        with open(os.path.join(root, "config.json")) as fh:
            qc = json.load(fh)["quantization_config"]
    except (OSError, ValueError, KeyError) as e:
        return [f"config.json in {root} unreadable: {e}"]
    g = qc.get("config_groups", {}).get("group_3")
    if g is None:
        problems.append("config.json: quantization_config.config_groups.group_3 is missing")
    else:
        if g.get("targets") != ["re:^mtp\\..*"]:
            problems.append(f"group_3 targets {g.get('targets')} != ['re:^mtp\\..*']")
        num_bits = g.get("weights", {}).get("num_bits")
        if num_bits != bits:
            problems.append(f"group_3 num_bits {num_bits} != the requested {bits}")
    for m in linears:
        if m in qc.get("ignore", []):
            problems.append(f"{m} is still listed in quantization_config.ignore")
    try:
        with open(os.path.join(root, "model.safetensors.index.json")) as fh:
            weight_map = json.load(fh)["weight_map"]
    except (OSError, ValueError, KeyError) as e:
        return problems + [f"model.safetensors.index.json in {root} unreadable: {e}"]
    for m in linears:
        if m + ".weight" in weight_map:
            problems.append(f"weight_map still lists the bf16 {m}.weight")
        for suffix in ("weight_packed", "weight_scale", "weight_shape"):
            key = f"{m}.{suffix}"
            if key not in weight_map:
                problems.append(f"weight_map lacks {key}")
            elif weight_map[key] != SHARD:
                problems.append(f"weight_map maps {key} to {weight_map[key]}, not {SHARD}")
    shard_path = os.path.join(root, SHARD)
    if not os.path.exists(shard_path):
        return problems + [f"{shard_path} was not written"]
    ref = _reference_shapes(orig_dir, linears)
    with safe_open(shard_path, "pt") as f:
        keys = set(f.keys())
        for m in linears:
            if m + ".weight" in keys:
                problems.append(f"{SHARD} still holds the bf16 {m}.weight")
            if m not in ref:
                problems.append(f"{SHARD}.bak-mtp in {orig_dir.rstrip('/')} lacks the bf16 {m}.weight")
                continue
            out_f, in_f = ref[m]
            packed = f"{m}.weight_packed"
            if packed not in keys:
                problems.append(f"{SHARD} lacks {packed}")
            else:
                view = f.get_slice(packed)
                width = -(-in_f * bits // 32)
                if view.get_dtype() != "I32":
                    problems.append(f"{packed} is {view.get_dtype()}, not int32")
                if list(view.get_shape()) != [out_f, width]:
                    problems.append(f"{packed} is {list(view.get_shape())}, expected "
                                    f"[{out_f}, {width}] for int{bits} {m}.weight_shape")
            scale = f"{m}.weight_scale"
            if scale not in keys:
                problems.append(f"{SHARD} lacks {scale}")
            else:
                t = f.get_tensor(scale)
                n_groups = -(-in_f // group)
                if t.dtype != torch.float16:
                    problems.append(f"{scale} is {t.dtype}, not float16")
                if tuple(t.shape) != (out_f, n_groups):
                    problems.append(f"{scale} has shape {list(t.shape)}, expected "
                                    f"{out_f} x {n_groups} for group {group}")
                elif not bool(torch.isfinite(t).all()) or not bool((t > 0).all()):
                    problems.append(f"{scale} holds non-finite or non-positive scales")
            shape = f"{m}.weight_shape"
            if shape not in keys:
                problems.append(f"{SHARD} lacks {shape}")
            else:
                recorded = f.get_tensor(shape).tolist()
                if recorded != [out_f, in_f]:
                    problems.append(f"{shape} says {recorded}, the bf16 reference is {[out_f, in_f]}")
        if src_dir is not None:
            with safe_open(os.path.join(src_dir.rstrip("/"), SHARD), "pt") as src:
                for key in src.keys():
                    if any(key.startswith(f"{m}.") for m in linears):
                        continue
                    if key not in keys:
                        problems.append(f"carried-over tensor {key} is missing from {SHARD}")
    return problems
