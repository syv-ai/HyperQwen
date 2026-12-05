"""CPU regression for the Qwen4Exp attention input captured for DFlash2."""
import unittest
from types import SimpleNamespace

import torch
from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpDecoderLayer


class Qwen4DraftInput(unittest.TestCase):
    def test_attention_input_and_target_output(self):
        state = torch.arange(24, dtype=torch.float32).reshape(3, 8)
        mixed = state[:, :2].contiguous()
        layer = SimpleNamespace(
            ple=None,
            layer_type="linear_attention",
            use_hc_sequence_parallel=False,
            use_sequence_parallel=False,
            attn_hyper_connection=SimpleNamespace(mix=lambda h: (h, mixed, None)),
            linear_attn=lambda hidden_states: hidden_states + 1,
            mlp_hyper_connection=SimpleNamespace(
                combine_and_mix=lambda h, attn, inj: (h, attn + 10, inj)
            ),
            mlp=lambda h: h * 2,
        )
        kwargs = dict(input_ids=None, query_start_loc=None, ngram_context=None)
        plain = Qwen4ExpDecoderLayer.forward(
            layer, state, None, None, torch.arange(3), **kwargs
        )
        taps = []
        with_draft = Qwen4ExpDecoderLayer.forward(
            layer, state, None, None, torch.arange(3), aux_outputs=taps, **kwargs
        )
        self.assertEqual(len(taps), 1)
        torch.testing.assert_close(taps[0], mixed)
        self.assertNotEqual(taps[0].data_ptr(), mixed.data_ptr())
        torch.testing.assert_close(with_draft, plain)


if __name__ == "__main__":
    unittest.main()
