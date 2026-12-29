"""Check reasoning-stop-mask on CPU: python qwen4/bench/test_reasoning_stop_mask.py

Needs the installed Qwen4 track, no GPU and no checkpoint: with a grammar and an open <think>, the stop tokens are
masked on every row before the reasoning end (drafts included) and on none where the grammar allows them; a prompt
without an open block can still stop; an EOS that ignore_eos ignores is not masked; and reading which tokens to mask
does not ask xgrammar to accept one.
"""
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch
import xgrammar as xgr

from vllm import SamplingParams
from vllm.reasoning import ReasoningParserManager
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.structured_output.backend_xgrammar import XgrammarGrammar

WORDS = ["{", "}", "x", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
         "<|endoftext|>"]
OPEN, CLOSE, TEXT, START, IM_END, THINK, END, CALL, CALL_END, EOT = range(len(WORDS))
STOPS = {IM_END, EOT}
K = 4


class Tokenizer:
    all_special_ids = list(range(START, len(WORDS)))

    def get_vocab(self):
        return {w: i for i, w in enumerate(WORDS)}

    def encode(self, text, **_):
        return [WORDS.index(text)]

    def decode(self, ids, **_):
        return "".join(WORDS[i] for i in ([ids] if isinstance(ids, int) else ids))

    def convert_tokens_to_ids(self, token):
        return WORDS.index(token)


class Mask(unittest.TestCase):
    def setUp(self):
        self.manager = m = StructuredOutputManager.__new__(StructuredOutputManager)
        m.vllm_config = NS(model_config=NS(get_vocab_size=lambda: len(WORDS), is_diffusion=False),
                           num_speculative_tokens=K, scheduler_config=NS(max_num_seqs=1))
        m.reasoner_cls = ReasoningParserManager.get_reasoning_parser("qwen4")
        m.tokenizer, m.enable_in_reasoning, m._grammar_bitmask = Tokenizer(), False, None
        m._full_mask, m.fill_bitmask_parallel_threshold = torch.tensor(-1, dtype=torch.int32), 128

    def rows(self, draft=(), prompt=(START, THINK), stops=(EOT,), ignore_eos=False):
        """The tokens each row allows."""
        info = xgr.TokenizerInfo([w if i < START else "" for i, w in enumerate(WORDS)], stop_token_ids=[EOT])
        ctx = xgr.GrammarCompiler(info).compile_grammar('root ::= "{" "}"')
        g = XgrammarGrammar(vocab_size=len(WORDS), ctx=ctx, matcher=xgr.GrammarMatcher(
            ctx, override_stop_tokens=list(STOPS), max_rollback_tokens=K))
        so = NS(grammar=g, reasoner=None, reasoning_ended=None, masked_reasoning_end_ids=None,
                reasoning_parser_kwargs={"chat_template_kwargs": {"enable_thinking": True}})
        params = SamplingParams(stop_token_ids=list(stops), ignore_eos=ignore_eos)
        params.update_from_generation_config({}, IM_END)
        r = NS(structured_output_request=so, sampling_params=params,
               prompt_token_ids=list(prompt), _all_token_ids=list(prompt), use_structured_output=True)
        bits = self.manager.grammar_bitmask({"r": r}, ["r"], {"r": list(draft)} if draft else {}).view(np.uint32)
        return [{t for t in range(len(WORDS)) if int(bits[i][t >> 5]) >> (t & 31) & 1} for i in range(len(draft) + 1)]

    def test_stops_wait_for_the_reasoning_end(self):
        reasoning = set(range(len(WORDS))) - STOPS - {CALL}
        self.assertEqual(self.rows(), [reasoning])
        self.assertEqual(self.rows([TEXT, IM_END]), [reasoning] * 3)
        self.assertEqual(self.rows([TEXT, END, OPEN, CLOSE]), [reasoning, reasoning, {OPEN}, {CLOSE}, STOPS])

    def test_without_an_open_block_the_request_can_stop(self):
        for prompt in ((TEXT,), (START, TEXT), (START, THINK, TEXT, IM_END, START, TEXT)):
            self.assertLessEqual(STOPS, self.rows(prompt=prompt)[0], prompt)

    def test_an_end_given_as_a_stop_token_stays_allowed(self):
        self.assertIn(END, self.rows(stops=(EOT, END))[0])

    def test_only_the_stops_that_end_the_request_are_masked(self):
        self.assertIn(IM_END, self.rows(ignore_eos=True)[0])
        self.assertNotIn(IM_END, self.rows(stops=(IM_END,), ignore_eos=True)[0])

    def test_reading_the_mask_asks_xgrammar_to_accept_nothing(self):
        with patch.object(XgrammarGrammar, "validate_tokens", side_effect=AssertionError):
            self.rows()


if __name__ == "__main__":
    unittest.main()
