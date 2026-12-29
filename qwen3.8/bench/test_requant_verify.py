#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for drafter/verify_requant.py, the preflight and read-only
verification stage of drafter/requant_mtp_gptq.py (which runs its whole body at
import and needs CUDA + compressed_tensors, so the reusable logic is tested
here against a synthetic fixture in the exact format the script writes)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "drafter"))
from verify_requant import MTP_LINEARS, REQUIRED_SOURCE_FILES, preflight, verify_output

BITS, GROUP = 4, 128
OUT, IN = 8, 256
WIDTH = IN * BITS // 32
SHARD = "model_extra_tensors.safetensors"
HEAD = "mtp.draft_lm_head"


def bf16_tensors():
    gen = torch.Generator().manual_seed(11)
    return {f"{m}.weight": torch.randn(OUT, IN, generator=gen).to(torch.bfloat16) for m in MTP_LINEARS}


def quantized_tensors():
    tensors = {}
    for m in MTP_LINEARS:
        tensors[f"{m}.weight_packed"] = torch.zeros(OUT, WIDTH, dtype=torch.int32)
        tensors[f"{m}.weight_scale"] = torch.full((OUT, IN // GROUP), 1e-2, dtype=torch.float16)
        tensors[f"{m}.weight_shape"] = torch.tensor([OUT, IN], dtype=torch.int64)
    # non-module tensors carried over from the source shard (the draft head)
    tensors[f"{HEAD}.weight_packed"] = torch.zeros(4, WIDTH, dtype=torch.int32)
    tensors[f"{HEAD}.weight_scale"] = torch.ones(4, IN // GROUP, dtype=torch.float16)
    tensors[f"{HEAD}.weight_shape"] = torch.tensor([4, IN], dtype=torch.int64)
    return tensors


def write_config(directory, bits=BITS, targets=None, ignore=("lm_head",)):
    groups = {"group_0": {"targets": ["re:.*embed_tokens$"], "weights": {"num_bits": 8}},
              "group_3": {"targets": targets if targets is not None else ["re:^mtp\\..*"],
                          "weights": {"num_bits": bits}}}
    config = {"quantization_config": {"quant_method": "compressed-tensors", "ignore": list(ignore),
                                      "config_groups": groups}}
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")


def write_index(directory, tensors, stale=(), remap=None):
    weight_map = {"model.embed_tokens.weight_packed": "model-00001-of-00001.safetensors"}
    for key in tensors:
        weight_map[key] = SHARD
    for m in stale:
        weight_map[f"{m}.weight"] = SHARD
    if remap:
        weight_map.update(remap)
    (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}),
                                                            encoding="utf-8")


class RequantVerifyTests(unittest.TestCase):
    def build(self, root, dst_tensors=None, config=None, stale=(), remap=None):
        """orig holds the bf16 backup, src the prepared dir, dst the artifact
        requant_mtp_gptq.py's own write path produces from them."""
        orig, src, dst = (Path(root) / n for n in ("orig", "src", "dst"))
        for d in (orig, src, dst):
            d.mkdir()
        save_file(bf16_tensors(), str(orig / f"{SHARD}.bak-mtp"), metadata={"format": "pt"})
        src_t = quantized_tensors()
        save_file(src_t, str(src / SHARD), metadata={"format": "pt"})
        for name in REQUIRED_SOURCE_FILES:
            (src / name).touch()
        write_config(src, **(config or {}))
        write_index(src, src_t)
        dst_t = dict(src_t) if dst_tensors is None else dst_tensors
        save_file(dst_t, str(dst / SHARD), metadata={"format": "pt"})
        write_config(dst, **(config or {}))
        write_index(dst, dst_t, stale=stale, remap=remap)
        for directory in (src, dst):
            save_file({"model.embed_tokens.weight_packed": torch.zeros(1, 1, dtype=torch.int32)},
                      str(directory / "model-00001-of-00001.safetensors"))
        return src, dst, orig

    def hessians(self, path, missing=()):
        torch.save({m: torch.eye(IN) + 0.1 for m in MTP_LINEARS if m not in missing}, path)
        return str(path)

    def test_scale_axes_must_match_logical_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = quantized_tensors()
            key = "mtp.fc.weight_scale"
            t[key] = t[key].T.contiguous()
            src, dst, orig = self.build(tmp, dst_tensors=t)
            self.assertTrue(any(key in msg for msg in verify_output(str(dst), BITS, str(orig))))

    def test_incomplete_index_and_unreadable_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst, orig = self.build(tmp)
            hp = self.hessians(Path(tmp) / "hessians.pt")
            (src / "model-00001-of-00001.safetensors").unlink()
            self.assertTrue(any("shard" in msg for msg in preflight(str(src), hp, str(orig))))
            (dst / "model.safetensors.index.json").write_text('{"weight_map":null}', encoding="utf-8")
            self.assertTrue(verify_output(str(dst), BITS, str(orig)))
            write_index(dst, quantized_tensors())
            (dst / SHARD).write_bytes(b"invalid")
            self.assertTrue(verify_output(str(dst), BITS, str(orig)))

    def test_hessian_matches_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, _, orig = self.build(tmp)
            hp = self.hessians(Path(tmp) / "hessians.pt")
            tensors = torch.load(hp, map_location="cpu")
            tensors["mtp.fc"] = torch.eye(IN // 2)
            torch.save(tensors, hp)
            self.assertTrue(any("mtp.fc" in msg for msg in preflight(str(src), hp, str(orig))))

    def test_well_formed_artifact_passes_and_verification_does_not_rewrite_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst, orig = self.build(tmp)
            hp = self.hessians(Path(tmp) / "hessians.pt")
            self.assertEqual(preflight(str(src), hp, str(orig)), [])
            before = {p.name: p.read_bytes() for p in dst.iterdir()}
            self.assertEqual(verify_output(str(dst), BITS, str(orig), src_dir=str(src)), [])
            self.assertEqual({p.name: p.read_bytes() for p in dst.iterdir()}, before)

    def test_preflight_names_the_missing_hessian_module(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst, orig = self.build(tmp)
            hp = self.hessians(Path(tmp) / "hessians.pt", missing=["mtp.fc"])
            problems = preflight(str(src), hp, str(orig))
            self.assertTrue(any("'mtp.fc'" in p for p in problems), problems)

    def test_preflight_names_missing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst, orig = self.build(tmp)
            (src / "tokenizer.json").unlink()
            (orig / f"{SHARD}.bak-mtp").unlink()
            hp = self.hessians(Path(tmp) / "hessians.pt")
            problems = preflight(str(src), hp, str(orig))
            self.assertTrue(any(p.endswith("tokenizer.json") for p in problems), problems)
            self.assertTrue(any("bak-mtp" in p for p in problems), problems)

    def test_missing_packed_or_scale_tensors_are_reported(self):
        for key in ("mtp.fc.weight_packed", "mtp.fc.weight_scale", "mtp.fc.weight_shape"):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as tmp:
                src, dst, orig = self.build(tmp)
                t = quantized_tensors()
                t.pop(key)
                save_file(t, str(dst / SHARD), metadata={"format": "pt"})
                write_index(dst, t)
                problems = verify_output(str(dst), BITS, str(orig), src_dir=str(src))
                self.assertTrue(any(key in p for p in problems), problems)

    def test_bad_scales_are_reported(self):
        for bad in (0.0, float("inf"), float("nan")):
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as tmp:
                src, dst, orig = self.build(tmp)
                t = quantized_tensors()
                t["mtp.fc.weight_scale"] = torch.full((OUT, IN // GROUP), bad, dtype=torch.float16)
                save_file(t, str(dst / SHARD), metadata={"format": "pt"})
                problems = verify_output(str(dst), BITS, str(orig))
                self.assertTrue(any("non-finite or non-positive" in p for p in problems), problems)

    def test_packed_width_and_shape_mismatches_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst, orig = self.build(tmp)
            t = quantized_tensors()
            t["mtp.fc.weight_shape"] = torch.tensor([OUT, IN * 2], dtype=torch.int64)
            t["mtp.layers.0.mlp.up_proj.weight_packed"] = torch.zeros(OUT, WIDTH * 2, dtype=torch.int32)
            save_file(t, str(dst / SHARD), metadata={"format": "pt"})
            problems = verify_output(str(dst), BITS, str(orig))
            self.assertTrue(any("weight_shape" in p and "bf16 reference" in p for p in problems), problems)
            self.assertTrue(any("weight_packed" in p and "up_proj" in p for p in problems), problems)

    def test_stale_bf16_key_and_wrong_shard_mapping_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst, orig = self.build(tmp, stale=["mtp.fc"],
                                        remap={"mtp.fc.weight_packed": "model-00001-of-00001.safetensors"})
            problems = verify_output(str(dst), BITS, str(orig))
            self.assertTrue(any("still lists the bf16 mtp.fc.weight" in p for p in problems), problems)
            self.assertTrue(any("maps mtp.fc.weight_packed to" in p for p in problems), problems)

    def test_config_mismatches_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst, orig = self.build(tmp, config={"bits": 8, "targets": ["re:^mtp$"],
                                                      "ignore": ("lm_head", "mtp.fc")})
            problems = verify_output(str(dst), BITS, str(orig))
            self.assertTrue(any("num_bits 8 != the requested 4" in p for p in problems), problems)
            self.assertTrue(any("targets" in p for p in problems), problems)
            self.assertTrue(any("mtp.fc" in p and "ignore" in p for p in problems), problems)

    def test_missing_bf16_reference_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst, orig = self.build(tmp)
            t = bf16_tensors()
            t.pop("mtp.fc.weight")
            (orig / f"{SHARD}.bak-mtp").unlink()
            save_file(t, str(orig / f"{SHARD}.bak-mtp"), metadata={"format": "pt"})
            problems = verify_output(str(dst), BITS, str(orig))
            self.assertTrue(any("lacks the bf16 mtp.fc.weight" in p for p in problems), problems)

    def test_missing_carried_over_tensor_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst, orig = self.build(tmp)
            t = quantized_tensors()
            t.pop(f"{HEAD}.weight_packed")
            save_file(t, str(dst / SHARD), metadata={"format": "pt"})
            write_index(dst, t)
            problems = verify_output(str(dst), BITS, str(orig), src_dir=str(src))
            self.assertTrue(any(f"carried-over tensor {HEAD}.weight_packed" in p for p in problems), problems)


if __name__ == "__main__":
    unittest.main()
