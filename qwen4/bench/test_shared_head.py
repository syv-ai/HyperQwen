"""Exercise DFlash2 head allocation with tiny CPU weights and no checkpoint."""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from torch import nn

from vllm.model_executor.models import qwen3_dflash as draft, qwen3_dflash2 as draft2
from vllm.model_executor.models.qwen3_dflash2 import DFlash2Qwen3ForCausalLM
from vllm.v1.worker.gpu.spec_decode.dflash import utils


class FakeDecoder(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.mask_embedding = torch.empty(1)
        self.has_separate_mask_embedding = False
        self.use_aux_hidden_state = False


class HeadTest(unittest.TestCase):
    def run_case(self, *, declared=False, weights=False, target=True, family="qwen4_exp",
                 architecture="DFlash2DraftModel", fail=False):
        config = NS(vocab_size=7, hidden_size=4, architectures=[architecture],
                    dflash_config={}, has_own_lm_head=declared)
        spec = NS(draft_model_config=NS(hf_config=config), attention_backend=None,
                  kv_cache_dtype=None, apply_draft_eplb_overrides=lambda x: x)
        cfg = NS(speculative_config=spec, attention_config=NS(), cache_config=NS(),
                 model_config=NS(hf_config=NS(model_type=family),
                                 get_total_num_hidden_layers=lambda: 1, get_vocab_size=lambda: 7))
        language = nn.Module()
        if target:
            language.lm_head = nn.Linear(4, 7, bias=False)
        calls = []

        def head(n, k, **kwargs):
            calls.append(kwargs["prefix"])
            return nn.Linear(k, n, bias=False)

        def load(**kwargs):
            if fail:
                raise ValueError("load failed")
            model = DFlash2Qwen3ForCausalLM(vllm_config=cfg, prefix="draft")
            model.load_weights([("lm_head.weight", torch.ones(7, 4))] if weights else [])
            return model

        cls = DFlash2Qwen3ForCausalLM
        with ExitStack() as stack:
            for obj, attr, fn in (
                (utils, "replace", lambda cfg, **kwargs: cfg),
                (utils, "get_draft_load_config", lambda cfg: None),
                (utils, "get_model", load),
                (draft, "dflash_has_any_non_causal", lambda cfg: False),
                (draft, "get_draft_quant_config", lambda cfg: None),
                (draft, "ParallelLMHead", head),
                (draft, "LogitsProcessor", lambda *a, **kw: nn.Identity()),
                (draft2, "LogitsProcessor", lambda *a, **kw: nn.Identity()),
                (cls, "model_cls", FakeDecoder),
                (cls, "_read_mask_embedding", lambda self: None),
            ):
                stack.enter_context(patch.object(obj, attr, fn))
            result = utils.load_dflash_model(language, cfg)
        self.assertFalse(hasattr(result, "_deferred_head_prefix"))
        if weights:
            self.assertTrue(torch.equal(result.lm_head.weight, torch.ones(7, 4)))
        elif target:
            self.assertIs(result.lm_head, language.lm_head)
        else:
            self.assertIsNotNone(result.lm_head)
        return calls

    def test_shared(self):
        for family in ("qwen4_exp", "qwen4_moe"):
            self.assertEqual(self.run_case(family=family), [])

    def test_checkpoint_head(self):
        for declared in (False, True):
            self.assertEqual(self.run_case(weights=True, declared=declared), ["draft.lm_head"])

    def test_no_target(self):
        self.assertEqual(self.run_case(target=False), ["draft.lm_head"])

    def test_other_models(self):
        self.assertEqual(self.run_case(family="qwen3"), ["draft.lm_head"])
        self.assertEqual(self.run_case(architecture="DFlash2RicursiveDraftModel"), ["draft.lm_head"])

    def test_failure_does_not_leak(self):
        with self.assertRaisesRegex(ValueError, "load failed"):
            self.run_case(fail=True)
        self.assertEqual(self.run_case(family="qwen3"), ["draft.lm_head"])
        if hasattr(draft, "defer_dflash_head"):
            self.assertFalse(draft.defer_dflash_head.get())


if __name__ == "__main__":
    unittest.main()
