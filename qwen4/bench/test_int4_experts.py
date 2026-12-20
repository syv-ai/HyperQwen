"""Check qwen4/scripts/int4_experts.py on CPU: python qwen4/bench/test_int4_experts.py

No network and no model: a made-up two-layer checkpoint with NVFP4 experts and an MTP layer takes the routed experts
of a compressed-tensors checkpoint (asymmetric, with a zero point per group, or symmetric) and of a GPTQ one. What
DST holds is dequantized here from the layout the script documents and compared with the weights the experts were
made from. The rest of SRC must stay as it is, and a checkpoint whose experts would not fit must be refused.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import torch
from safetensors.torch import load_file, save_file

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "int4_experts.py")
H, N, G, EXPERTS, LAYERS = 256, 128, 128, 2, 2
INDEX = "model.safetensors.index.json"
LAYER = "model.language_model.layers.{}.mlp.experts"
SHAPE = {"gate": (N, H), "up": (N, H), "down": (H, N)}


def pack(q, dim):
    """Values 0..15 -> int32, eight consecutive ones along dim, the first in the low bits."""
    q = q.movedim(dim, -1).long().unflatten(-1, (-1, 8))
    p = sum(q[..., i] << (4 * i) for i in range(8))
    return torch.where(p >= 2 ** 31, p - 2 ** 32, p).to(torch.int32).movedim(-1, dim).contiguous()


def unpack(p, dim):
    p = p.movedim(dim, -1).long() & 0xFFFFFFFF
    return torch.stack([(p >> (4 * i)) & 15 for i in range(8)], -1).flatten(-2).movedim(-1, dim)


def dequantize(q, zero, scale):
    """q [out, in], zero and scale [out, in/G] -> the weight."""
    return (q - zero.repeat_interleave(G, 1)).float() * scale.float().repeat_interleave(G, 1)


def write(d, shards, config, **files):
    os.makedirs(d)
    for f, tensors in shards.items():
        save_file(tensors, os.path.join(d, f), metadata={"format": "pt"})
    files = {"config.json": config, INDEX: {"metadata": {"total_size": 1},
                                            "weight_map": {k: f for f, t in shards.items() for k in t}}, **files}
    for f, obj in files.items():
        with open(os.path.join(d, f), "w") as fh:
            json.dump(obj, fh)


def read(d, f):
    with open(os.path.join(d, f)) as fh:
        return json.load(fh)


class Int4Experts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src, self.experts, self.dst = (os.path.join(tmp.name, d) for d in ("src", "experts", "dst"))
        torch.manual_seed(0)
        self.rest = {f"model.language_model.layers.{layer}.{name}.weight": torch.randn(*shape).bfloat16()
                     for layer in range(LAYERS) for name, shape in (("mlp.gate", (EXPERTS, H)), ("mlp_norm", (H,)))}
        nvfp4 = {}
        for prefix in (*(LAYER.format(layer) for layer in range(LAYERS)), "mtp.layers.0.mlp.experts"):
            for e in range(EXPERTS):
                for p, (o, i) in SHAPE.items():
                    base = f"{prefix}.{e}.{p}_proj"
                    nvfp4[f"{base}.weight"] = torch.randint(0, 256, (o, i // 2), dtype=torch.uint8)
                    nvfp4[f"{base}.weight_scale"] = torch.randint(0, 256, (o, i // 16), dtype=torch.uint8)
                    nvfp4[f"{base}.weight_scale_2"] = torch.tensor(0.5)
        self.mtp = {k: v for k, v in nvfp4.items() if k.startswith("mtp.")}
        ql = {"lm_head": {"quant_algo": "INT8_PB_WO", "group_size": 128},
              "mtp.layers.0.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16},
              **{f"{LAYER.format(layer)}.{e}.{p}_proj": {"quant_algo": "NVFP4", "group_size": 16}
                 for layer in range(LAYERS) for e in range(EXPERTS) for p in SHAPE}}
        write(self.src, {"a.safetensors": {**nvfp4, **self.rest}, "b.safetensors": {"lm_head.weight": torch.ones(4)}},
              {"quantization_config": {"quant_algo": "MIXED_PRECISION", "quantized_layers": ql}},
              **{"hf_quant_config.json": {"quantization": {"quantized_layers": ql}}})

    def quantized(self, symmetric):
        """{projection: (q, zero, scale)} with the values as uint4, and the weights they stand for."""
        for layer in range(LAYERS):
            for e in range(EXPERTS):
                for p, (o, i) in SHAPE.items():
                    zero = torch.full((o, i // G), 8) if symmetric else torch.randint(0, 16, (o, i // G))
                    yield (f"{LAYER.format(layer)}.{e}.{p}_proj", torch.randint(0, 16, (o, i)), zero,
                           (torch.rand(o, i // G) + 0.1).bfloat16())

    def compressed_tensors(self, symmetric=False, rest=None, drop=(), ignore=(), groups=None, **weights):
        self.want, tensors = {}, dict(self.rest if rest is None else rest)
        for base, q, zero, scale in self.quantized(symmetric):
            self.want[base] = dequantize(q, zero, scale)
            tensors |= {f"{base}.weight_packed": pack(q, 1), f"{base}.weight_scale": scale,
                        f"{base}.weight_shape": torch.tensor(q.shape)}
            if not symmetric:
                tensors[f"{base}.weight_zero_point"] = pack(zero, 0)
        scheme = {"num_bits": 4, "type": "int", "strategy": "group", "group_size": G, "symmetric": symmetric, **weights}
        groups = groups or {"group_0": ["re:.*mlp\\.experts.*"], "group_1": ["Linear"]}
        write(self.experts, {"x.safetensors": {k: v for k, v in tensors.items() if k not in drop}},
              {"quantization_config": {"quant_method": "compressed-tensors", "format": "pack-quantized",
                                       "ignore": ["lm_head", *ignore], "config_groups": {
                                           name: {"targets": t, "weights": scheme if n == 0 else scheme | {"num_bits": 8}}
                                           for n, (name, t) in enumerate(groups.items())}}})

    def gptq(self, zero_stored=7, **config):
        self.want, tensors = {}, {}
        for base, q, zero, scale in self.quantized(symmetric=True):
            self.want[base] = dequantize(q, zero, scale)
            tensors |= {f"{base}.qweight": pack(q, 1).T.contiguous(), f"{base}.scales": scale.T.contiguous(),
                        f"{base}.qzeros": pack(torch.full_like(zero, zero_stored), 0).T.contiguous()}
        write(self.experts, {"x.safetensors": tensors}, {"quantization_config": {
            "quant_method": "gptq", "bits": 4, "sym": True, "desc_act": False, "group_size": G, **config}})

    def run_script(self):
        return subprocess.run([sys.executable, SCRIPT, self.src, self.experts, self.dst], capture_output=True, text=True)

    def check(self, symmetric):
        r = self.run_script()
        self.assertEqual(r.returncode, 0, r.stderr)
        got = load_file(os.path.join(self.dst, "a.safetensors"))
        for base, want in self.want.items():
            names = {k.rpartition(".")[2] for k in got if k.startswith(f"{base}.")}
            self.assertEqual(names, {"weight", "weight_scale"} | (set() if symmetric else {"weight_zero_point"}))
            weight, scale = got[f"{base}.weight"], got[f"{base}.weight_scale"]
            self.assertEqual((weight.dtype, scale.dtype), (torch.int32, torch.bfloat16))
            zero = torch.full(scale.shape, 8) if symmetric else unpack(got[f"{base}.weight_zero_point"], 0)
            self.assertTrue(torch.equal(dequantize(unpack(weight, 1), zero, scale), want), base)
        for k, v in (self.rest | self.mtp).items():                # everything else is SRC's
            self.assertTrue(torch.equal(got[k], v), k)
        self.assertTrue(os.path.samefile(*(os.path.join(d, "b.safetensors") for d in (self.src, self.dst))))
        self.assertEqual(read(self.dst, INDEX)["weight_map"], {**{k: "a.safetensors" for k in got},
                                                               "lm_head.weight": "b.safetensors"})
        # a symmetric layer is declared as before; only an asymmetric one says so
        entry = {"quant_algo": "INT4_PB_WO", "group_size": G} | ({} if symmetric else {"symmetric": False})
        for ql in (read(self.dst, "config.json")["quantization_config"]["quantized_layers"],
                   read(self.dst, "hf_quant_config.json")["quantization"]["quantized_layers"]):
            self.assertEqual(ql, {"lm_head": {"quant_algo": "INT8_PB_WO", "group_size": 128},
                                  "mtp.layers.0.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16},
                                  **{LAYER.format(layer): entry for layer in range(LAYERS)}})

    def refused(self, why):
        r = self.run_script()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn(why, r.stderr)
        self.assertFalse(os.path.exists(self.dst))

    def test_asymmetric_compressed_tensors(self):
        self.compressed_tensors()
        self.check(symmetric=False)

    def test_symmetric_compressed_tensors(self):
        self.compressed_tensors(symmetric=True)
        self.check(symmetric=True)

    def test_gptq(self):
        for zero, config in ((7, {}), (8, {"checkpoint_format": "gptq_v2"})):
            with self.subTest(config):
                self.setUp()
                self.gptq(zero, **config)
                self.check(symmetric=True)

    def test_gptq_with_other_zero_points(self):
        self.gptq(zero_stored=5)
        self.refused("zero points other than the symmetric one")

    def test_a_missing_zero_point(self):
        self.compressed_tensors(drop=(f"{LAYER.format(1)}.1.up_proj.weight_zero_point",))
        self.refused("lacks 1 expert tensors")

    def test_a_scale_moved_out_of_the_experts(self):
        # AWQ may divide what the experts read by a scale and fold it into the norm before them: SRC has no such norm
        norm = "model.language_model.layers.1.mlp_norm.weight"
        self.compressed_tensors(rest=self.rest | {norm: self.rest[norm] * 2})
        self.refused(f"{norm} is not the same")

    def test_schemes_the_kernel_does_not_take(self):
        for why, kw in (("num_bits", {"num_bits": 8}), ("strategy", {"strategy": "channel", "group_size": None}),
                        ("group_size", {"group_size": 256}), ("actorder", {"actorder": "group"})):
            with self.subTest(why):
                self.setUp()
                self.compressed_tensors(**kw)
                self.refused(f"'{why}'")

    def test_experts_without_one_scheme(self):
        for kw in ({"ignore": ["re:.*experts\\.1\\..*"]},
                   {"groups": {"group_0": ["re:.*gate_proj"], "group_1": ["re:.*experts.*"]}}):
            with self.subTest(kw):
                self.setUp()
                self.compressed_tensors(**kw)
                self.refused("one scheme for every routed expert")


if __name__ == "__main__":
    unittest.main()
