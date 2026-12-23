"""CPU-only coverage checks for repeat_check.py. Run with python3 qwen4/bench/test_repeat_check.py."""

import contextlib
import io
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).with_name("repeat_check.py")


class RepeatCheckTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name) / "reference.json"

    def check_run(self, expected, context=2048, **env):
        def answer(request, timeout):
            if isinstance(request, str):
                response = {"data": [{"max_model_len": context}]}
            else:
                token = {"token": "ok", "logprob": -0.5}
                entry = {"token": "ok", "top_logprobs": [token]}
                choice = {"message": {"content": "ok"}, "logprobs": {"content": [entry]}}
                response = {"choices": [choice], "usage": {"prompt_tokens": 30, "completion_tokens": 1}}
            return io.BytesIO(json.dumps(response).encode())

        output = io.StringIO()
        with patch.dict(os.environ, env, clear=True), patch.object(sys, "argv", [str(SCRIPT), "2"]), \
                patch("urllib.request.urlopen", answer), contextlib.redirect_stdout(output), \
                self.assertRaises(SystemExit) as exc:
            runpy.run_path(str(SCRIPT), run_name="__main__")
        self.assertEqual(exc.exception.code, expected, output.getvalue())
        if expected:
            self.assertNotIn("PASS", output.getvalue())
        return output.getvalue()

    def test_round_trip(self):
        self.check_run(0, SAVE=str(self.file))
        text = self.check_run(0, COMPARE=str(self.file))
        self.assertIn("and matches the saved run", text)

    def test_different_answer(self):
        self.check_run(0, SAVE=str(self.file))
        saved = json.loads(self.file.read_text())
        key = next(k for k in saved if k.endswith("/text"))
        saved[key] = ["other"]
        self.file.write_text(json.dumps(saved))
        self.assertIn("DIFFERS", self.check_run(1, COMPARE=str(self.file)))

    def test_truncated_reference(self):
        self.file.write_text("{")
        self.check_run(2, COMPARE=str(self.file))

    def test_invalid_reference(self):
        for value in (None, [], {}):
            with self.subTest(value=value):
                self.file.write_text(json.dumps(value))
                self.check_run(2, COMPARE=str(self.file))

    def test_missing_mode(self):
        self.check_run(0, SAVE=str(self.file))
        saved = json.loads(self.file.read_text())
        key = next(k for k in saved if k.endswith("/logprobs"))
        del saved[key]
        self.file.write_text(json.dumps(saved))
        self.assertIn(key, self.check_run(2, COMPARE=str(self.file)))

    def test_different_prompt_sets(self):
        for before, after in ((2048, 4096), (4096, 2048)):
            with self.subTest(before=before):
                self.check_run(0, context=before, SAVE=str(self.file))
                previous = self.file.read_bytes()
                text = self.check_run(2, context=after, SAVE=str(self.file), COMPARE=str(self.file))
                self.assertIn("select/text", text)
                self.assertEqual(previous, self.file.read_bytes())


if __name__ == "__main__":
    unittest.main()
