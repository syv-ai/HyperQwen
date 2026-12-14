"""Check qwen4/scripts/add_vision.py on CPU: python qwen4/bench/test_add_vision.py

No network and no model: the manifest that ships with the script describes one contiguous range of bf16 tensors of
the tower; a small checkpoint and a made-up range show what the script writes (the tower's tensors, the index
naming them, every other file linked, the checkpoint unchanged) and what it refuses (bytes that are not the
manifest's, a checkpoint with a tower already, one without the tower's configuration, an OUT that exists, a Hub
that ignores the byte range).
"""
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import add_vision as av  # noqa: E402


def made_up_range():
    """A manifest and its bytes: two bf16 tensors of the tower one after the other."""
    a = torch.randn(4, 3).bfloat16()
    b = torch.randn(5).bfloat16()
    raw = a.view(torch.uint8).flatten().numpy().tobytes() + b.view(torch.uint8).flatten().numpy().tobytes()
    man = {"repo": "x/y", "revision": "0" * 40, "file": "s.safetensors", "first": 1000, "last": 1000 + len(raw) - 1,
           "sha256": hashlib.sha256(raw).hexdigest(),
           "tensors": {"model.visual.a": {"dtype": "BF16", "shape": [4, 3], "start": 0, "end": 24},
                       "model.visual.b": {"dtype": "BF16", "shape": [5], "start": 24, "end": 34}}}
    return man, raw, {"model.visual.a": a, "model.visual.b": b}


def checkpoint(d, tower=False, vision_config=True):
    os.makedirs(os.path.join(d, ".cache", "huggingface"))
    os.makedirs(os.path.join(d, "tokenizer-compat"))
    files = {"config.json": json.dumps({"vision_config": {}} if vision_config else {}), "model-1.safetensors": "w",
             "preprocessor_config.json": "{}", "processor_config.json": "{}", "tiktoken.model": "t",
             ".hyperqwen-fetched": "rev", ".cache/huggingface/m.metadata": "m", "tokenizer-compat/a.txt": "a"}
    for f, text in files.items():
        with open(os.path.join(d, f), "w") as fh:
            fh.write(text)
    wmap = {"model.language_model.embed_tokens.weight": "model-1.safetensors"}
    if tower:
        wmap["model.visual.a"] = "vision.safetensors"
    with open(os.path.join(d, av.INDEX), "w") as fh:
        json.dump({"metadata": {}, "weight_map": wmap}, fh)


class Manifest(unittest.TestCase):
    def test_the_shipped_manifest_is_one_range_of_the_tower(self):
        man = av.load(av.MANIFEST)
        size = man["last"] - man["first"] + 1
        self.assertEqual(len(man["sha256"]), 64)
        self.assertEqual(len(man["revision"]), 40)
        spans = sorted((t["start"], t["end"], n) for n, t in man["tensors"].items())
        self.assertEqual(spans[0][0], 0)
        self.assertEqual(spans[-1][1], size)
        for (s0, e0, _), (s1, _, n1) in zip(spans, spans[1:]):
            self.assertEqual(e0, s1, n1)                          # no gap, no overlap
        for n, t in man["tensors"].items():
            self.assertTrue(n.startswith("model.visual."), n)
            self.assertEqual(t["dtype"], "BF16")
            self.assertEqual(t["end"] - t["start"], 2 * torch.Size(t["shape"]).numel(), n)
        self.assertIn("model.visual.patch_embed.proj.weight", man["tensors"])


class Writes(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.ckpt = os.path.join(self.tmp.name, "ckpt")
        self.man, self.raw, self.tensors = made_up_range()
        self.manifest = os.path.join(self.tmp.name, "manifest.json")
        with open(self.manifest, "w") as fh:
            json.dump(self.man, fh)
        self.rawfile = os.path.join(self.tmp.name, "raw")
        with open(self.rawfile, "wb") as fh:
            fh.write(self.raw)

    def run_main(self, *argv, raw=None):
        with patch.object(av, "MANIFEST", self.manifest), patch.dict(os.environ, {"RAW": self.rawfile if raw is None else raw}):
            av.main(list(argv))

    def run_download(self, data, *argv):
        response = io.BytesIO(data)
        response.status = 206
        with patch.object(av.urllib.request, "urlopen", return_value=response):
            self.run_main(*argv, raw="")

    def test_out(self):
        checkpoint(self.ckpt)
        before = av.load(os.path.join(self.ckpt, av.INDEX), "rb")
        self.run_main(self.ckpt)
        out = self.ckpt + "-vision"
        got = load_file(os.path.join(out, "vision.safetensors"))
        self.assertEqual(sorted(got), sorted(self.tensors))
        for n, t in self.tensors.items():
            self.assertTrue(torch.equal(got[n], t), n)
        wmap = av.load(os.path.join(out, av.INDEX))["weight_map"]
        self.assertEqual(wmap["model.visual.a"], "vision.safetensors")
        self.assertEqual(wmap["model.language_model.embed_tokens.weight"], "model-1.safetensors")
        for f in ("model-1.safetensors", "config.json", "tiktoken.model", "tokenizer-compat/a.txt"):
            self.assertTrue(os.path.samefile(os.path.join(out, f), os.path.join(self.ckpt, f)), f)
        self.assertFalse(os.path.exists(os.path.join(out, ".hyperqwen-fetched")))
        self.assertFalse(os.path.exists(os.path.join(out, ".cache")))
        self.assertEqual(av.load(os.path.join(self.ckpt, av.INDEX), "rb"), before)   # the checkpoint is not changed
        self.assertFalse(os.path.exists(os.path.join(self.ckpt, "vision.safetensors")))

    def test_out_named(self):
        checkpoint(self.ckpt)
        out = os.path.join(self.tmp.name, "elsewhere")
        self.run_main(self.ckpt + "/", out)
        self.assertTrue(os.path.isfile(os.path.join(out, "vision.safetensors")))

    def test_raw_named_like_a_download_is_kept(self):
        checkpoint(self.ckpt)
        out = self.ckpt + "-vision"
        raw = out + ".download"
        os.rename(self.rawfile, raw)
        self.run_main(self.ckpt, out, raw=raw)
        self.assertEqual(av.load(raw, "rb"), self.raw)

    def test_download_leaves_existing_file_alone(self):
        checkpoint(self.ckpt)
        out = self.ckpt + "-vision"
        with open(out + ".download", "wb") as fh:
            fh.write(b"keep")
        self.run_download(self.raw, self.ckpt, out)
        self.assertEqual(av.load(out + ".download", "rb"), b"keep")
        self.assertTrue(os.path.isfile(os.path.join(out, "vision.safetensors")))

    def test_download_to_new_parent(self):
        checkpoint(self.ckpt)
        out = os.path.join(self.tmp.name, "new", "vision")
        self.run_download(self.raw, self.ckpt, out)
        self.assertEqual(os.listdir(os.path.dirname(out)), ["vision"])
        self.assertTrue(os.path.isfile(os.path.join(out, "vision.safetensors")))

    def test_failed_download_leaves_no_partial_file(self):
        checkpoint(self.ckpt)
        before = set(os.listdir(self.tmp.name))
        with self.assertRaisesRegex(SystemExit, "more than the byte range"):
            self.run_download(self.raw + b"x", self.ckpt)
        self.assertEqual(set(os.listdir(self.tmp.name)), before)

    def test_nested_out_is_not_linked_into_itself(self):
        checkpoint(self.ckpt)
        out = os.path.join(self.ckpt, "vision")
        self.run_main(self.ckpt, out)
        self.assertFalse(os.path.exists(os.path.join(out, "vision")))
        self.assertTrue(os.path.isfile(os.path.join(out, "vision.safetensors")))

    def test_refusals(self):
        checkpoint(self.ckpt)
        os.makedirs(self.ckpt + "-vision")
        with self.assertRaises(SystemExit):                       # OUT exists
            self.run_main(self.ckpt)
        with open(self.rawfile, "wb") as fh:                      # one byte changed
            fh.write(bytes([self.raw[0] ^ 1]) + self.raw[1:])
        with self.assertRaises(SystemExit):
            self.run_main(self.ckpt, os.path.join(self.tmp.name, "o1"))
        with open(self.rawfile, "wb") as fh:                      # one byte short
            fh.write(self.raw[:-1])
        with self.assertRaises(SystemExit):
            self.run_main(self.ckpt, os.path.join(self.tmp.name, "o2"))
        for kw in ({"tower": True}, {"vision_config": False}):
            d = os.path.join(self.tmp.name, f"c{len(kw)}{list(kw)[0]}")
            checkpoint(d, **kw)
            with self.assertRaises(SystemExit, msg=str(kw)):
                self.run_main(d, d + "-o")
            self.assertFalse(os.path.exists(d + "-o"))
        with self.assertRaises(SystemExit):                       # not a checkpoint
            self.run_main(self.tmp.name, os.path.join(self.tmp.name, "o3"))

    def test_fetch(self):
        class Answer(io.BytesIO):
            def __init__(self, status, data):
                super().__init__(data)
                self.status = status

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        dest = os.path.join(self.tmp.name, "part")
        seen = []

        def urlopen(req, timeout):
            seen.append(req)
            return Answer(206, self.raw)
        with patch.object(av.urllib.request, "urlopen", urlopen):
            self.assertEqual(av.fetch(self.man, dest), self.raw)
        self.assertEqual(seen[0].get_header("Range"), f"bytes={self.man['first']}-{self.man['last']}")
        self.assertIn("/x/y/resolve/" + "0" * 40 + "/s.safetensors", seen[0].full_url)
        with patch.object(av.urllib.request, "urlopen", lambda req, timeout: Answer(200, self.raw + b"x" * 10)):
            with self.assertRaises(SystemExit):                   # the whole file instead of the range
                av.fetch(self.man, dest)
        with patch.object(av.urllib.request, "urlopen", lambda req, timeout: Answer(206, self.raw + b"x")):
            with self.assertRaises(SystemExit):
                av.fetch(self.man, dest)


if __name__ == "__main__":
    unittest.main(verbosity=1)
