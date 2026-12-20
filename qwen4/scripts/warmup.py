"""Warm a freshly booted qwen4 server, so the first real request does not wait for kernel compiles.

vLLM compiles the kernels inside its CUDA graphs while it starts. The ones outside the graphs (prefill, the sampler,
the LM-head screen, the MTP draft and rejection sampler) are Triton kernels that compile on first use, several per
batch-size range: without this the first request, and the first one at each new concurrency, waits for them.
serve.sh starts this script in the background (WARMUP=0 turns that off). It waits for /health, sends a few short
requests at each batch-size range the kernels specialize on, prints one line and exits.

Its last request is a check: a greedy answer with its log-probabilities. A server whose kernels compute wrongly on
the machine it runs on still starts and still answers, with one token repeated or with log-probabilities that are
not numbers (issue #526). The check says so in a line of its own, where the log is read first.

    python qwen4/scripts/warmup.py [SEQS [PID]]     # SEQS: the server's --max-num-seqs (default 1)
    python qwen4/scripts/warmup.py --quick [PID]   # foreground readiness check for one greedy stream

PID is the server's process id: if that process exits before the server is healthy (a failed boot), this script
exits too. With --quick, exit 0 requires two eight-token replies and a successful log-probability check.
Environment: PORT (8000), VLLM_API_KEY (sent as a bearer token if set), WARMUP_TIMEOUT (seconds to wait
for the server, 1800), WARM_CHUNK and WARM_MML (the server's prefill chunk and context, 1024 and 2048). Standard
library only.
"""
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:" + os.environ.get("PORT", "8000")
HEADERS = {"Content-Type": "application/json"}
if os.environ.get("VLLM_API_KEY"):
    HEADERS["Authorization"] = "Bearer " + os.environ["VLLM_API_KEY"]
# longer than the server's prefill chunk (WARM_CHUNK, from serve.sh) and within its context (WARM_MML), so the
# chunked prefill (a second chunk with an initial state) runs; an item is 17 to 19 tokens
_LONG_TOKENS = min(int(os.environ.get("WARM_CHUNK", "1024")) + 256, int(os.environ.get("WARM_MML", "2048")) - 300)
LONG = " ".join(f"Item {i}: the quick brown fox jumps over the lazy dog near the riverbank." for i in range(max(1, _LONG_TOKENS // 19)))


def call(path, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode()
    with urllib.request.urlopen(urllib.request.Request(BASE + path, data, HEADERS), timeout=timeout) as r:
        return r.read()


def alive(pid):
    if not pid:
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def wait_ready(deadline, pid):
    while time.time() < deadline and alive(pid):
        try:
            call("/health", timeout=5)
            return True
        except (urllib.error.URLError, OSError):
            time.sleep(2)
    return False


def chat(model, prompt, greedy, errors, tokens=12):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": tokens,
            "temperature": 0.0 if greedy else 0.7, "chat_template_kwargs": {"enable_thinking": False}}
    if not greedy:
        body.update(top_p=0.8, top_k=20)
    try:
        call("/v1/chat/completions", body)
    except Exception as e:  # a warm-up request that fails must not take the launcher down
        errors.append(str(e)[:120])


def sane(model, required=False):
    """None if a greedy answer is text with log-probabilities that are numbers, else what is wrong with it."""
    body = {"model": model, "messages": [{"role": "user", "content": "Count from one to twenty in words."}],
            "max_tokens": 24, "temperature": 0.0, "logprobs": True,
            "chat_template_kwargs": {"enable_thinking": False}}
    unavailable = "could not check the answer's log-probabilities" if required else None
    try:
        answer = json.loads(call("/v1/chat/completions", body))
    except urllib.error.HTTPError as e:
        text = e.read(400).decode("utf-8", "replace")
        if "nan" in text.lower() or "out of range float" in text.lower():
            return "the log-probabilities of an answer are not numbers"
        return unavailable
    except Exception:
        return unavailable
    try:
        tokens = answer["choices"][0]["logprobs"]["content"]
        values = [t["logprob"] for t in tokens]
        words = [t["token"] for t in tokens]
    except (KeyError, IndexError, TypeError):
        return unavailable
    if required and (not all(isinstance(w, str) for w in words) or not "".join(words).strip()
                     or not all(type(v) in (float, int) for v in values)):
        return unavailable
    if any(v is None or v != v or v in (float("inf"), float("-inf")) for v in values):
        return "the log-probabilities of an answer are not numbers"
    if len(words) >= 16 and len(set(words[1:])) <= 2:
        return f"an answer is one token repeated ({words[-1]!r})"
    return None


def burst(model, n, greedy, errors, prompt="Write two sentences about the sea."):
    threads = [threading.Thread(target=chat, args=(model, f"{prompt} ({i})" if n > 1 else prompt, greedy, errors))
               for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


def quick(model):
    """Prime two input sizes. Fail closed so a caller can wait for a successful exit before routing traffic."""
    for prompt in ("Write exactly the numbers 2 to 17 separated by commas.",
                   "Summarize these items. " + " ".join(LONG.split()[:240])):
        body = {"model": model, "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 8, "temperature": 0.0, "ignore_eos": True,
                "chat_template_kwargs": {"enable_thinking": False}}
        answer = json.loads(call("/v1/chat/completions", body))
        choice = answer["choices"][0]
        content = choice["message"]["content"]
        if (answer["usage"]["completion_tokens"] != 8 or choice["finish_reason"] != "length"
                or not isinstance(content, str) or not content.strip()):
            raise ValueError("incomplete warm-up")
    wrong = sane(model, required=True)
    if wrong:
        sys.exit(f"[qwen4 warm-up] {wrong}")


def main():
    foreground = sys.argv[1:2] == ["--quick"]
    seqs = int(sys.argv[1]) if len(sys.argv) > 1 and not foreground else 1
    pid = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    if not wait_ready(time.time() + float(os.environ.get("WARMUP_TIMEOUT", "1800")), pid):
        if foreground:
            sys.exit("[qwen4 warm-up] server unavailable")
        print("[qwen4 warm-up] the server did not come up; nothing warmed", file=sys.stderr)
        return
    try:
        model = json.loads(call("/v1/models"))["data"][0]["id"]
        if foreground:
            quick(model)
            print("[qwen4 warm-up] one greedy stream ready", file=sys.stderr)
            return
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        if foreground:
            sys.exit("[qwen4 warm-up] quick check failed")
        raise
    errors, t0 = [], time.time()
    burst(model, 1, False, errors)                  # sampled: fast top-k sampler, LM-head screen
    first = time.time() - t0
    burst(model, 1, True, errors)                   # greedy
    burst(model, 1, False, errors, prompt=LONG + " Summarize in one sentence.")
    # one burst per batch-size range the out-of-graph kernels specialize on (screen <= 16 rows, mid 17-128, large)
    for n in sorted({n for n in (2, 4, 16, 32, 64, 96, 128, seqs) if n <= seqs}):
        burst(model, n, False, errors)
    wrong = sane(model)
    if wrong:
        print(f"[qwen4 warm-up] WARNING: this server does not answer with text: {wrong}. The model's kernels compute "
              "wrongly on this machine (the card, its driver, or something that changes the card): see \"If it does "
              "not start\" in qwen4/README.md", file=sys.stderr)
    note = f"; {len(errors)} request(s) failed, first: {errors[0]}" if errors else ""
    print(f"[qwen4 warm-up] done in {time.time() - t0:.1f} s (first request {first:.1f} s){note}", file=sys.stderr)


if __name__ == "__main__":
    main()
