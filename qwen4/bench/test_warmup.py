"""scripts/warmup.py against a stub server: what it prints for a server that answers with text, one that repeats a
token, and one whose log-probabilities are not numbers (issue #526). Standard library only, no GPU.

    python3 qwen4/bench/test_warmup.py
"""
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
WARMUP = os.path.join(HERE, "..", "scripts", "warmup.py")
TEXT = ["One", ",", " two", ",", " three", ",", " four", ",", " five", ",", " six", ",", " seven", ",", " eight", ",",
        " nine", ",", " ten", ",", " eleven", ",", " twelve", ","]
ok = failed = 0


def check(name, good, got=""):
    global ok, failed
    ok, failed = ok + bool(good), failed + (not good)
    print(("ok   " if good else "FAIL ") + name + ("" if good else f": {got}"))


def serve(kind):
    """a stub of the server's three routes; `kind` is how it answers a request for log-probabilities"""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def reply(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.reply(200, {"data": [{"id": "qwen4"}]} if self.path == "/v1/models" else {})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            if not body.get("logprobs"):
                if kind == "error" and len(seen) == 2:
                    return self.reply(500, {"error": {"message": "warm-up failed"}})
                return self.reply(200, {"choices": [{"message": {"content": "The sea."}, "finish_reason": "length"}],
                                        "usage": {"completion_tokens": 2 if kind == "partial" else 8}})
            if kind == "empty":
                return self.reply(200, {"choices": [{"logprobs": {"content": []}}]})
            if kind == "nan":
                return self.reply(400, {"error": {"message": "Out of range float values are not JSON compliant: nan"}})
            if kind == "refused":
                return self.reply(400, {"error": {"message": "logprobs are not enabled on this server"}})
            words = {"text": TEXT, "error": TEXT, "repeat": ["#"] + ["!"] * 23, "short": ["One", "."]}[kind]
            self.reply(200, {"choices": [{"message": {"content": "".join(words)},
                                          "logprobs": {"content": [{"token": w, "logprob": -0.25} for w in words]}}]})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    return server, seen


def run(kind, seqs="2", timeout="20", expected=0):
    server, seen = serve(kind)
    env = dict(os.environ, PORT=str(server.server_address[1]), WARMUP_TIMEOUT=timeout)
    env.pop("VLLM_API_KEY", None)
    out = subprocess.run([sys.executable, WARMUP, seqs], env=env, capture_output=True, text=True, timeout=120)
    server.shutdown()
    server.server_close()
    check(f"{kind} {seqs} exit {expected}", out.returncode == expected, out.stderr)
    return out.stderr, seen


err, seen = run("text")
check("a server that answers with text: the one line", err.count("\n") == 1 and "[qwen4 warm-up] done in" in err, err)
check("  no warning", "WARNING" not in err, err)
asked = [b for b in seen if b.get("logprobs")]
check("  one request with log-probabilities, greedy, without thinking",
      len(asked) == 1 and asked[0]["temperature"] == 0.0 and asked[0]["max_tokens"] == 24
      and asked[0]["chat_template_kwargs"] == {"enable_thinking": False}, asked)
check("  behind the warming requests", seen and seen[-1].get("logprobs") is True, [b.get("logprobs") for b in seen])

err, _ = run("repeat")
check("one token repeated: a warning that names it",
      "WARNING: this server does not answer with text: an answer is one token repeated ('!')" in err, err)
check("  and the line that ends the warm-up", "[qwen4 warm-up] done in" in err.splitlines()[-1], err)
check("  the warning says where to read on", 'see "If it does not start" in qwen4/README.md' in err, err)

err, _ = run("nan")
check("log-probabilities that are not numbers: a warning",
      "WARNING: this server does not answer with text: the log-probabilities of an answer are not numbers" in err, err)

err, _ = run("refused")
check("a request for log-probabilities refused for another reason: no warning", "WARNING" not in err, err)

err, _ = run("short")
check("a short answer: no warning", "WARNING" not in err, err)

err, seen = run("text", "--quick")
check("quick announces readiness after two prompts and the check",
      "one greedy stream ready" in err and len(seen) == 3 and seen[-1].get("logprobs") is True, err)
check("quick forces eight tokens for each input size",
      len(seen) == 3 and all(b["max_tokens"] == 8 and b["temperature"] == 0 and b["ignore_eos"]
                             and not b["chat_template_kwargs"]["enable_thinking"] for b in seen[:2])
      and len(seen[0]["messages"][0]["content"]) < len(seen[1]["messages"][0]["content"]))
for kind in ("repeat", "nan", "empty", "refused", "partial", "error"):
    err, seen = run(kind, "--quick", expected=1)
    check(f"{kind} cannot signal readiness", "ready" not in err and "Traceback" not in err
          and len(seen) == {"partial": 1, "error": 2}.get(kind, 3), err)
err, seen = run("text", "--quick", timeout="0", expected=1)
check("unavailable server gets no requests", not seen and "server unavailable" in err, err)
err, seen = run("error")
check("background warm-up remains best effort", "request(s) failed" in err and "done in" in err, err)

print(f"{ok} passed, {failed} failed")
sys.exit(1 if failed else 0)
