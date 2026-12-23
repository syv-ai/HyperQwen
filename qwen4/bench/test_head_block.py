"""Check head-block (NO_CJK=1, HQ_HEAD_BLOCK) on CPU: python qwen4/bench/test_head_block.py

Needs the installed Qwen4 track, no GPU and no model: which tokens of a vocabulary file are listed, what the list
does to full logits, to a draft vocabulary and to the LM-head screen's rows, and that a screen built from a part
of the head's rows returns its results in token order with -inf everywhere else (the Triton kernels are replaced
by stand-ins that write what the real ones would).
"""
import base64
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from vllm.model_executor.layers.quantization import hq_head_block as hb
from vllm.model_executor.layers.quantization import hq_lm_screen, modelopt
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

NINF = float("-inf")
# a small vocabulary: (bytes, listed)
VOCAB = [
    (b"the", False), (" lamp".encode(), False), ("灯".encode(), True), ("的".encode(), True),
    ("é".encode(), False), ("ø".encode(), False), ("я".encode(), False), ("—".encode(), False),
    ("，".encode(), True), ("。".encode(), True), ("「".encode(), True), ("の".encode(), True),
    ("カ".encode(), True), ("한".encode(), True), ("ｆ".encode(), True), ("…".encode(), False),
    ("€".encode(), False), ("😀".encode(), False), ("a中".encode(), True), ("𠀀".encode(), True),
    ("ㄅ".encode(), True), ("ᄀ".encode(), True), ("ก".encode(), False), ("α".encode(), False),
    # the first bytes of a character at a token's end: only East Asian ones can follow, or others too
    (b"\xe4", True), (b"\xe4\xb8", True), (b" \xe7", True), (b"\xe3", True), (b"\xe3\x81", True),
    (b"\xef\xbc", True), (b"\xea\xb0", True), (b"\xed\x95", True), (b"\xf0\xa0", True), (b"\xe1\x84", True),
    (b"\xe2", False), (b"\xe2\x80", False), (b"\xef", False), (b"\xef\xbf", False), (b"\xea", False),
    (b"\xed", False), (b"\xf0", False), (b"\xf0\x9f", False), (b"\xe1", False), (b" \xe2", False),
    # continuation bytes alone, and in front of something else
    (b"\xb8\xad", False), (b"\xad", False), (b"\xadthe", False), ("\xad\xe4".encode("latin-1"), True),
]


class Listed(unittest.TestCase):
    def test_tokens(self):
        for raw, want in VOCAB:
            with self.subTest(raw=raw):
                self.assertEqual(hb.listed(raw), want)

    def test_every_east_asian_character_and_no_other(self):
        """Each code point on its own, and each of its incomplete prefixes that can only become such a one."""
        ranges = hb.RANGES
        for cp in list(range(0x80, 0x30000, 7)) + [lo for lo, _ in ranges] + [hi for _, hi in ranges]:
            if 0xD800 <= cp <= 0xDFFF:
                continue
            want = any(lo <= cp <= hi for lo, hi in ranges)
            self.assertEqual(hb.listed(chr(cp).encode()), want, hex(cp))
            self.assertEqual(hb.listed(b"x" + chr(cp).encode() + b"y"), want, hex(cp))

    def test_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "tiktoken.model")
            with open(path, "wb") as f:
                for i, (raw, _) in enumerate(VOCAB):
                    f.write(base64.b64encode(raw) + b" " + str(i).encode() + b"\n")
            self.assertEqual(hb.blocked_ids(path), [i for i, (_, want) in enumerate(VOCAB) if want])


class Blocked(unittest.TestCase):
    """The list at work, with ids 2, 3 and 5 of an 8-token head listed."""

    def setUp(self):
        for p in (patch.object(hb, "PATH", "a file"), patch.object(hb, "_IDS", [2, 3, 5]), patch.dict(hb._ON)):
            p.start()
            self.addCleanup(p.stop)
        hb._ON.clear()

    def test_mask(self):
        logits = torch.arange(16.0).view(2, 8)
        out = hb.mask_(logits)
        self.assertIs(out, logits)
        self.assertEqual(logits.tolist(), [[0, 1, NINF, NINF, 4, NINF, 6, 7], [8, 9, NINF, NINF, 12, NINF, 14, 15]])
        with self.assertRaises(ValueError):
            hb.mask_(torch.zeros(1, 5))

    def test_kept_and_without(self):
        self.assertEqual(hb.kept(8, torch.device("cpu")).tolist(), [0, 1, 4, 6, 7])
        with self.assertRaises(ValueError):
            hb.kept(5, torch.device("cpu"))
        self.assertEqual(hb.without(torch.tensor([7, 5, 0, 2, 6, 3])).tolist(), [7, 0, 6])

    def test_unset(self):
        with patch.object(hb, "PATH", None), patch.object(hb, "_IDS", None), self.assertRaises(ValueError):
            hb.ids()

    def head(self, rows=8):
        head = ParallelLMHead.__new__(ParallelLMHead)
        torch.nn.Module.__init__(head)
        head.tp_size = 1
        w = torch.arange(rows, dtype=torch.uint8)[:, None].expand(rows, 128) + 128   # row r is the int8 value r
        head.weight = torch.nn.Parameter(w.contiguous(), requires_grad=False)
        head.weight_scale = torch.arange(1.0, rows + 1)[:, None]
        return head

    def process(self, head):
        method = SimpleNamespace(
            spec=SimpleNamespace(weight=modelopt.kInt8Static, activation=None),
            akey=None, wkey=Mock(), fmt=Mock(), kernel=Mock(),
        )
        with (
            patch.dict(os.environ, {"HQ_LM_SCREEN": "1"}),
            patch.object(torch.cuda, "get_device_capability", return_value=(8, 6)),
            patch.object(modelopt, "is_weights_pre_processed", return_value=False),
            patch.object(modelopt, "maybe_fuse_global_scales"),
            patch.object(hq_lm_screen, "LMScreen") as screen,
        ):
            modelopt.ModelOptLinearMethod.process_weights_after_loading(method, head)
        return screen

    def test_the_screen_selects_kept_rows_from_the_checkpoint(self):
        head = self.head()
        screen = self.process(head)
        (q, s, keep, rows), kwargs = screen.call_args
        self.assertEqual((kwargs, rows, keep.tolist()), ({"uint8b128": True}, 8, [0, 1, 4, 6, 7]))
        self.assertEqual(q.data_ptr(), head.weight.data_ptr())
        self.assertEqual((q[keep, 0].to(torch.int16) - 128).tolist(), [0, 1, 4, 6, 7])
        self.assertEqual(s[:, 0].tolist(), [1.0, 2.0, 5.0, 7.0, 8.0])
        self.assertIs(head._hq_screen, screen.return_value)

    def test_without_the_switch_it_gets_them_all(self):
        with patch.object(hb, "PATH", None):
            screen = self.process(self.head())
        args, kwargs = screen.call_args
        self.assertEqual((kwargs, args[0].shape[0], args[2], args[3]), ({"uint8b128": True}, 8, None, 8))


class Kernel:
    """A stand-in for a Triton kernel: kernel[grid](*args, **constants) calls `fn(*args)`."""

    def __init__(self, fn=None):
        self.fn, self.calls = fn, 0

    def __getitem__(self, grid):
        def launch(*args, **constants):
            self.calls += 1
            if self.fn is not None:
                self.fn(*args)
        return launch


class ScreenOrder(unittest.TestCase):
    """LMScreen over rows 0, 1, 4, 6, 7 of an 8-token head."""

    def screen(self, keep, rows):
        v = len(keep) if keep is not None else rows
        q = torch.zeros(v, 128, dtype=torch.int8)
        s = torch.ones(v, 1)
        with patch.object(torch.cuda, "get_device_properties", return_value=SimpleNamespace(multi_processor_count=2)):
            if keep is None:
                return hq_lm_screen.LMScreen(q, s)
            return hq_lm_screen.LMScreen(q, s, torch.tensor(keep), rows)

    def run_screen(self, scr, m, cand, dtype=torch.bfloat16):
        """One call in which the kernels find `cand` (rows of the screen) and score row r of token m as 10 m + r."""
        def compact(u, t, out, cand_buf, cnt, m_, v, stride):
            self.assertEqual((out.shape[0], stride, v), (m, out.stride(0), scr.V))
            out[:, :v] = NINF

        def rescore(x, h, l, s, cand_buf, cnt, out, m_, v, sx, so, nprog):
            for r in cand:
                out[:, r] = 10.0 * torch.arange(m) + r

        fakes = {
            "_screen_fma1_kernel": Kernel(), "_screen_dot_kernel": Kernel(), "_threshold_kernel": Kernel(),
            "_compact_kernel": Kernel(compact), "_rescore_kernel": Kernel(rescore),
        }
        # without a GPU vllm.triton_utils hands out a placeholder for triton, which has cdiv and no next_power_of_2
        pow2 = patch.object(hq_lm_screen.triton, "next_power_of_2", lambda n: 1 << (n - 1).bit_length(), create=True)
        with patch.multiple(hq_lm_screen, **fakes), pow2:
            out = scr(torch.zeros(m, 128, dtype=torch.bfloat16), 1, dtype)
        self.assertEqual(fakes["_screen_fma1_kernel"].calls + fakes["_screen_dot_kernel"].calls, 1)
        self.assertEqual(fakes["_screen_fma1_kernel"].calls, int(m == 1))
        return out

    def test_results_are_in_token_order(self):
        scr = self.screen([0, 1, 4, 6, 7], 8)
        self.assertEqual(scr.col.tolist(), [0, 1, 5, 5, 2, 5, 3, 4])
        out = self.run_screen(scr, 2, [1, 2, 4])   # the screen's rows 1, 2, 4 are tokens 1, 4, 7
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertEqual(out.tolist(), [[NINF, 1, NINF, NINF, 2, NINF, NINF, 4],
                                        [NINF, 11, NINF, NINF, 12, NINF, NINF, 14]])
        # the next call's result holds nothing of this one, whatever its size and type
        out1 = self.run_screen(scr, 1, [0])
        self.assertEqual(out1.tolist(), [[0, NINF, NINF, NINF, NINF, NINF, NINF, NINF]])
        self.assertEqual(out.tolist()[1][1], 11)
        out3 = self.run_screen(scr, 3, [3], torch.float32)
        self.assertEqual(out3.dtype, torch.float32)
        self.assertEqual(out3.tolist(), [[NINF] * 6 + [3, NINF], [NINF] * 6 + [13, NINF], [NINF] * 6 + [23, NINF]])
        self.assertEqual(sorted(str(k) for k in scr.bufs), ["torch.bfloat16", "torch.float32"])
        again = self.run_screen(scr, 2, [])
        self.assertEqual(again.tolist(), [[NINF] * 8] * 2)

    def test_the_whole_head_is_as_before(self):
        scr = self.screen(None, 8)
        self.assertIsNone(scr.col)
        out = self.run_screen(scr, 2, [2, 5])
        self.assertEqual(out.shape, (2, 8))
        self.assertEqual(out.tolist(), [[NINF, NINF, 2, NINF, NINF, 5, NINF, NINF],
                                        [NINF, NINF, 12, NINF, NINF, 15, NINF, NINF]])


if __name__ == "__main__":
    unittest.main()
