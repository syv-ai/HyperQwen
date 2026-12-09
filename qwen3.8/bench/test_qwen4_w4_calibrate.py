"""Exercise the W4 calibration CLI against a local, token-limited collector fixture."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

CLI = Path(__file__).resolve().parents[1] / "qwen4/scripts/w4_calibrate.py"


class CalibrationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.corpus = self.root / "texts"
        self.corpus.mkdir()
        self.inputs = []
        self.saved_with = []
        self.frozen_counts = []
        self.collected_while_armed = []
        self.fail_at = None
        self.finish_other_run = False
        self.context = 2048
        case = self

        class API(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, body, status=200):
                self.send_response(status)
                self.end_headers()
                self.wfile.write(json.dumps(body).encode())

            def do_GET(self):
                assert self.path == "/v1/models"
                self.reply({"data": [{"id": "qwen4", "max_model_len": case.context}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                prompt = body["prompt"]
                ids = case.encode(prompt) if isinstance(prompt, str) else prompt
                if self.path == "/tokenize":
                    if case.finish_other_run:
                        (case.root / "saved").write_text("previous")
                    self.reply({"tokens": ids})
                    return
                assert self.path == "/v1/completions" and body["max_tokens"] == 1
                if len(ids) + 1 > case.context or len(case.inputs) == case.fail_at:
                    self.reply({"error": "prefill rejected"}, 400)
                    return
                if (case.root / "save").exists() and len(ids) >= 64:
                    case.frozen_counts.append(int((case.root / "save").read_text()))
                    case.saved_with.append(ids)
                    (case.root / "save").unlink()
                    (case.root / "saved").write_text("2")
                else:
                    case.collected_while_armed.append((case.root / "active").is_file())
                    case.inputs.append(ids)
                self.reply({"usage": {"prompt_tokens": len(ids)}})

        self.server = HTTPServer(("127.0.0.1", 0), API)
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    @staticmethod
    def encode(text):
        # The fixture has one token per eight repeated spaces and one per other character.
        return [ord(c) for c in text.replace(" " * 8, " ")]

    def invoke(self):
        return subprocess.run(
            [sys.executable, str(CLI), str(self.root), str(self.corpus)],
            env={**os.environ, "PORT": str(self.server.server_port)},
            capture_output=True, text=True, timeout=12,
        )

    def test_equal_character_counts_keep_all_tokens_including_short_tail(self):
        nested = self.corpus / "nested"
        nested.mkdir()
        texts = [" " * 8192, "01234567" * 1024, "Z"]
        for path, text in zip([self.corpus / "a.txt", nested / "b.txt", nested / "c.txt"], texts):
            path.write_text(text)
        (self.corpus / "empty.txt").touch()
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = [token for text in texts for token in self.encode(text)]
        self.assertEqual([x for chunk in self.inputs for x in chunk], expected)
        self.assertTrue(all(64 <= len(chunk) <= 1024 for chunk in self.inputs))
        self.assertIn("9217 from 3 files", result.stdout)
        self.assertEqual(len(self.saved_with), 1)
        self.assertEqual(self.frozen_counts, [len(expected)])
        self.assertTrue(all(self.collected_while_armed))
        self.assertFalse((self.root / "active").exists())
        self.assertGreaterEqual(len(self.saved_with[0]), 64)

    def test_rejected_window_never_requests_save(self):
        (self.corpus / "a.txt").write_text("abcd" * 2000)
        self.fail_at = 1
        result = self.invoke()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("prefill rejected", result.stderr)
        self.assertFalse((self.root / "save").exists())
        self.assertEqual(self.saved_with, [])
        self.assertFalse((self.root / "active").exists())
        self.assertTrue((self.root / "aborted").is_file())
        count = len(self.inputs)
        self.assertNotEqual(self.invoke().returncode, 0)
        self.assertEqual(len(self.inputs), count)

    def test_insufficient_corpus_never_requests_save(self):
        (self.corpus / "a.txt").write_text("short")
        result = self.invoke()
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.root / "save").exists())
        self.assertEqual(self.inputs, [])

    def test_rejected_trigger_does_not_leave_a_pending_save(self):
        (self.corpus / "a.txt").write_text("a" * 800)
        self.fail_at = 1
        result = self.invoke()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("prefill rejected", result.stderr)
        self.assertFalse((self.root / "save").exists())
        self.assertEqual(self.saved_with, [])

    def test_server_context_reserves_one_output_token(self):
        self.context = 129
        (self.corpus / "a.txt").write_text("a" * 257)
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([len(chunk) for chunk in self.inputs], [128, 65, 64])

    def test_empty_directory_never_requests_save(self):
        result = self.invoke()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("empty calibration corpus", result.stderr)
        self.assertFalse((self.root / "save").exists())

    def test_stale_acknowledgment_is_rejected(self):
        (self.root / "saved").write_text("2")
        (self.corpus / "a.txt").write_text("abc" * 500)
        self.assertNotEqual(self.invoke().returncode, 0)
        self.assertFalse((self.root / "save").exists())
        self.assertEqual(self.inputs, [])

    def test_completed_during_tokenization_does_not_reuse_ack(self):
        (self.corpus / "a.txt").write_text("A" * 200)
        self.finish_other_run = True
        self.assertNotEqual(self.invoke().returncode, 0)
        self.assertEqual((self.root / "saved").read_text(), "previous")
        self.assertFalse((self.root / "active").exists())
        self.assertEqual(self.inputs, [])


if __name__ == "__main__":
    unittest.main()
