"""Replay batch streams with a scripted clock. Standard library only, no server or GPU.

    python3 qwen4/bench/test_demo_capture.py
"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import demo_capture as capture


class BatchTest(unittest.TestCase):
    def record(self, streams):
        # One worker. Each tuple gives the send time, (time, cumulative tokens)
        # events and the end time. The 15 s warm-up ends halfway through the run.
        times = [0]
        replies = []
        for sent, events, end in streams:
            times.extend([sent, sent])
            response = MagicMock()
            response.content.__aiter__.return_value = [
                b'data: {"usage":{"prompt_tokens":12,"completion_tokens":%d}}' % count
                for _, count in events
            ]
            replies.append(response)
            times.extend(t for t, _ in events)
            if events:
                times.append(end)
        times.append(60)
        client = MagicMock()
        client.post.return_value.__aenter__.side_effect = replies
        aiohttp = MagicMock()
        aiohttp.ClientSession.return_value.__aenter__.return_value = client
        with tempfile.TemporaryDirectory() as out, contextlib.redirect_stdout(io.StringIO()) as log:
            with patch.dict(sys.modules, aiohttp=aiohttp), patch.object(capture.time, "time", side_effect=times):
                capture.batch(1, 30, out)
            return json.loads((Path(out) / "batch.json").read_bytes()), log.getvalue()

    def test_initial_request_outlasts_window(self):
        data, log = self.record([(0, [(1, 1), (17, 151), (30, 301), (42, 512)], 43)])
        self.assertEqual(data["requests_done"], 0)
        self.assertEqual(data["per_request"], [[0, 0, 1, 43, 512]])
        self.assertEqual(data["generated"], 512)
        self.assertEqual(sum(data["tokens_per_100ms"]), 512)
        self.assertEqual(data["window_tokens"], 300)
        self.assertEqual(data["sustained_tok_s"], 20)
        for key in ("mean_ttft_ms", "median_ttft_ms", "p90_ttft_ms", "p99_ttft_ms",
                    "mean_tpot_ms", "median_tpot_ms", "p99_tpot_ms"):
            self.assertIsNone(data[key])
        self.assertIn("n/a", log)

    def test_one_token_has_ttft_only(self):
        data, log = self.record([(0, [(1, 512)], 15), (15, [(16, 1)], 31)])
        self.assertEqual(data["median_ttft_ms"], 1000)
        self.assertIsNone(data["median_tpot_ms"])
        self.assertIn("n/a", log)

    def test_post_warmup_latency_counts_a_late_finish(self):
        data, log = self.record([(0, [(1, 512)], 15), (15, [(15.5, 1), (31, 512)], 32)])
        self.assertEqual(data["median_ttft_ms"], 500)
        self.assertEqual(data["p90_ttft_ms"], 500)
        self.assertEqual(data["median_tpot_ms"], round(16500 / 511, 2))
        self.assertIn("TTFT p50 500 ms p90 500 ms", log)

    def test_no_tokens_is_an_invalid_run(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            self.record([(0, [], 31)])
        self.assertEqual(exc.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
