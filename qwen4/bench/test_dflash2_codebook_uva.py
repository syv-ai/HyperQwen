"""DFlash2 codebook placement. Run with the installed Qwen4 patches.

The default runs CPU checks. Pass --cuda for the real mapped allocations,
checkpoint copies and score kernel on an idle CUDA card. Exit 0 on success,
1 on failure or 2 if CUDA was requested and is unavailable.
"""

import os
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn
from vllm import envs
from vllm.model_executor.models import qwen3_dflash2 as draft


def make_selector(flag):
    with (
        patch.object(envs, "HQ_DFLASH_CODEBOOK_UVA", flag),
        patch.object(draft, "ReplicatedLinear", return_value=nn.Identity()),
    ):
        return draft.CandidateSelector(256, 512, 256, 16, torch.bfloat16, "test")


class Codebooks(unittest.TestCase):
    def test_flag(self):
        read = envs.environment_variables["HQ_DFLASH_CODEBOOK_UVA"]
        with patch.dict(os.environ):
            os.environ.pop("HQ_DFLASH_CODEBOOK_UVA", None)
            self.assertEqual(read(), "0")
            os.environ["HQ_DFLASH_CODEBOOK_UVA"] = "1"
            self.assertEqual(read(), "1")
            os.environ["HQ_DFLASH_CODEBOOK_UVA"] = "2"
            with self.assertRaises(ValueError):
                read()

    def test_default(self):
        with torch.device("cpu"):
            selector = make_selector("0")
        self.assertEqual(
            list(selector.state_dict()),
            [
                "predecessor_codebook",
                "successor_codebook",
            ],
        )
        self.assertEqual(selector._codebook_hosts, [])
        for param in selector.parameters():
            self.assertFalse(param.requires_grad)
            self.assertEqual(param.device.type, "cpu")
            self.assertEqual(param.shape, (512, 256))
            self.assertEqual(param.dtype, torch.bfloat16)

    def test_no_mapping_on_cpu(self):
        with torch.device("cpu"), self.assertRaisesRegex(ValueError, "requires CUDA"):
            make_selector("1")


class CudaCodebooks(unittest.TestCase):
    def test_disabled(self):
        for knob in (
            "VLLM_WEIGHT_OFFLOADING_DISABLE_UVA",
            "VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY",
        ):
            with (
                self.subTest(knob=knob),
                torch.device("cuda"),
                patch.object(envs, knob, True),
                self.assertRaisesRegex(ValueError, "pinned memory"),
            ):
                make_selector("1")

    def test_lookup(self):
        with torch.device("cuda"):
            local = make_selector("0")
            mapped = make_selector("1")
        self.assertEqual(len(mapped._codebook_hosts), 2)
        rng = torch.Generator().manual_seed(7)
        state = {
            k: torch.randn(t.shape, dtype=t.dtype, generator=rng)
            for k, t in local.state_dict().items()
        }
        local.load_state_dict(state)
        mapped.load_state_dict(state)
        torch.cuda.synchronize()
        for (name, p), owner in zip(mapped.named_parameters(), mapped._codebook_hosts):
            self.assertTrue(p.is_cuda and p._vllm_is_uva_offloaded)
            self.assertTrue(owner.is_pinned() and owner.device.type == "cpu")
            self.assertTrue(torch.equal(owner, state[name]))
            self.assertTrue(torch.equal(p, local.get_parameter(name)))
        ids = torch.randint(0, 512, (2, 3, 16), generator=rng).cuda()
        logits = torch.randn(2, 3, 16, generator=rng).cuda()
        hidden = torch.randn(2, 3, 256, generator=rng, dtype=torch.bfloat16).cuda()
        anchors = torch.tensor([511, 512], device="cuda")
        a = local(ids, logits, hidden, anchors)
        b = mapped(ids, logits, hidden, anchors)
        self.assertTrue(torch.isfinite(a).all())
        self.assertTrue(torch.equal(a, b))


if __name__ == "__main__":
    cuda = "--cuda" in sys.argv
    if cuda and not torch.cuda.is_available():
        print("SKIP GPU checks, CUDA unavailable")
        sys.exit(2)
    suites = [Codebooks, CudaCodebooks] if cuda else [Codebooks]
    tests = unittest.TestSuite(
        unittest.defaultTestLoader.loadTestsFromTestCase(c) for c in suites
    )
    sys.exit(0 if unittest.TextTestRunner().run(tests).wasSuccessful() else 1)
