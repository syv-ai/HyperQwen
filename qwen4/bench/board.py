"""Single-stream decode rate on the four board prompts of chenwainuo/qwen4_fast (Apache-2.0,
tools/bench_iq_3090_4070.py), sent the way that board sends them: greedy, 256 new tokens, one request at a time.

    python qwen4/bench/board.py [think [MAX_TOKENS]]      # RUNS=3 good runs per prompt, PORT=8000

Prints, per prompt, the tokens per decode step and the draft tokens per step (from /metrics: 1.0 and 0 without a
drafter), the decode rate (the tokens after the first chunk over the time after it), the step time, the
whole-request rate and the time to the first token. A run counts when a short canary request had its first token
within TTFT_OK ms (110) before and after it: a shared host has phases in which the engine's Python runs 2-3 times
slower, and a rate from such a phase is not the stack's. The best counted run is reported; if none of 6 x RUNS
counted, the best of them, and the line says so. Set TTFT_OK to what a short request's first token takes on your
box when it is healthy, or to 0 to count every run."""
import json, os, sys, time, urllib.request
THINK = len(sys.argv) > 1 and sys.argv[1] == "think"
MAXT = int(sys.argv[2]) if len(sys.argv) > 2 else 256
URL = "http://127.0.0.1:" + os.environ.get("PORT", "8000")
RUNS = int(os.environ.get("RUNS", "3"))
TTFT_OK = float(os.environ.get("TTFT_OK", "110"))
BOARD = [
    ("prose", "Write a detailed 800-word essay explaining transformer attention."),
    ("code", "Write a Python implementation of quicksort with comments explaining each step."),
    ("json", 'Generate a valid JSON array of 20 realistic synthetic server telemetry records with keys: "host", '
             '"region", "cpu_pct", "mem_gb", "p99_ms", "status", "alerts". Output only JSON.'),
    ("edit", """Here is a Python monitoring helper:

```python
class MonitorSoak:
    def __init__(self, timeout_s: float = 30.0):
        self.timeout_s = timeout_s
        self.failures = 0
        self.successes = 0
        self.latencies = []

    def record(self, ok: bool, latency_ms: float) -> None:
        if ok:
            self.successes += 1
            self.latencies.append(latency_ms)
        else:
            self.failures += 1

    def failure_rate(self) -> float:
        total = self.successes + self.failures
        return (self.failures / total) if total else 0.0

    def summary(self) -> dict:
        return {
            "successes": self.successes,
            "failures": self.failures,
            "failure_rate": round(self.failure_rate(), 4),
            "count": len(self.latencies),
        }
```

Rename the attribute `failures` to `failed_requests` everywhere it is used (including dict keys), and change nothing else. Reply with the complete updated file in one ```python block, no explanation."""),
]
CANARY = "Count from one to sixty in English words, separated by commas."


def drafts():
    """verify steps and the draft tokens they verified so far (0, 0 on a server without a drafter)"""
    v = {"drafts": 0.0, "verified_tokens": None, "draft_tokens": 0.0}
    for line in urllib.request.urlopen(URL + "/metrics").read().decode().splitlines():
        for k in v:
            if line.startswith(f"vllm:spec_decode_num_{k}_total"):
                v[k] = float(line.split()[-1])
    return v["drafts"], v["draft_tokens"] if v["verified_tokens"] is None else v["verified_tokens"]


def run(prompt, think, max_tokens):
    b = {"model": "qwen4", "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
         "temperature": 0.0, "stream": True,
         "stream_options": {"include_usage": True, "continuous_usage_stats": True},
         "chat_template_kwargs": {"enable_thinking": think}}
    t0 = time.perf_counter()
    r = urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", json.dumps(b).encode(),
                                                      {"Content-Type": "application/json"}))
    t1 = n1 = None
    n, t2 = 0, t0
    for line in r:
        if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
            continue
        d = json.loads(line[6:])
        if d.get("error") or d.get("object") == "error":
            raise RuntimeError(f"the server answered a request with an error: {json.dumps(d)[:400]}")
        u = d.get("usage")
        if u and u.get("completion_tokens"):
            n, t2 = u["completion_tokens"], time.perf_counter()
            if t1 is None:
                t1, n1 = t2, n
    if not n:
        raise RuntimeError("the server sent no tokens for a request")
    return n, n1 or 0, t0, t1 or t2, t2


def canary():
    """ms to the first token of a short request: the host's health, whatever the drafter"""
    _, _, t0, t1, _ = run(CANARY, False, 24)
    return (t1 - t0) * 1e3


if __name__ == "__main__":
    for name, prompt in BOARD:
        run(prompt, THINK, MAXT)  # the board's numbers are warm
        best = spare = None
        good = tries = 0
        while good < RUNS and tries < 6 * RUNS:
            tries += 1
            c0, (s0, d0) = canary(), drafts()
            n, n1, t0, t1, t2 = run(prompt, THINK, MAXT)
            s1, d1 = drafts()
            # the step that ends the prompt and every verify step; a step per token without a drafter. Not
            # tokens minus accepted drafts: the last step accepts drafts past max_tokens that are never sent
            steps = s1 - s0 + 1 if s1 > s0 else float(n)
            c1 = canary()
            row = ((n - n1) / max(t2 - t1, 1e-9), n / (t2 - t0), n / steps, n, (t1 - t0) * 1e3,
                   (t2 - t1) * 1e3 / max(steps - 1, 1), (d1 - d0) / max(s1 - s0, 1))
            if TTFT_OK <= 0 or max(c0, c1) <= TTFT_OK:
                good += 1
                if best is None or row[0] > best[0]:
                    best = row
            else:
                if spare is None or row[0] > spare[0]:
                    spare = row
                time.sleep(2)
        note = f"best of {good} runs on a healthy host, {tries - good} discarded"
        if best is None:
            best, note = spare, (f"NO RUN COUNTED: the canary's first token took more than {TTFT_OK:.0f} ms in all "
                                 f"{tries} runs. A slow phase of the host, or a box where it always does: see TTFT_OK")
        print(f"{name:5s} think={'on ' if THINK else 'off'} {best[3]:4d} tok  {best[2]:.2f} tok/step of "
              f"{best[6]:.1f} drafted  decode {best[0]:6.1f} tok/s  {best[5]:.2f} ms/step  whole request "
              f"{best[1]:6.1f} tok/s  first token {best[4]:.0f} ms  ({note})", flush=True)
