"""Acceptance length (tokens per verify step) and single-stream tok/s per prompt category, from /metrics deltas."""
import json, os, sys, time, urllib.request
URL = "http://127.0.0.1:" + os.environ.get("PORT", "8000")
TEMP = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
THINK = len(sys.argv) > 2 and sys.argv[2] == "think"
CATS = {
 "prose": ["Write a long, vivid short story about a lighthouse keeper's last night on the island.",
           "Write an essay about why people love autumn, in flowing paragraphs.",
           "Describe a busy market in Marrakech at dawn in rich literary prose."],
 "math": ["Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May? Explain step by step.",
          "A train travels 240 km in 3 hours, then 180 km in 2 hours. What is its average speed for the whole trip? Show your work.",
          "Solve for x: 3x + 7 = 2x - 5 + 4x. Explain each step."],
 "code": ["Write a Python function that parses a CSV file and returns the average of each numeric column, with docstrings and error handling.",
          "Implement a binary search tree in Python with insert, delete and in-order traversal methods."],
}
def metric():
    t = urllib.request.urlopen(URL + "/metrics").read().decode()
    v = {}
    for line in t.splitlines():
        for k in ("spec_decode_num_drafts_total", "spec_decode_num_accepted_tokens_total"):
            if line.startswith("vllm:" + k): v[k] = float(line.split()[-1])
    return v
for cat, ps in CATS.items():
    m0 = metric(); toks = 0; dt = 0
    for p in ps:
        b = {"model": "qwen4", "messages": [{"role": "user", "content": p}], "max_tokens": int(os.environ.get("MAXT","400")), "temperature": TEMP,
             "top_p": 0.8 if TEMP else 1.0, "top_k": 20 if TEMP else -1, "chat_template_kwargs": {"enable_thinking": THINK}}
        t0 = time.time()
        r = json.load(urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions",
            json.dumps(b).encode(), {"Content-Type": "application/json"})))
        dt += time.time() - t0; toks += r["usage"]["completion_tokens"]
    m1 = metric()
    d = m1["spec_decode_num_drafts_total"] - m0["spec_decode_num_drafts_total"]
    a = m1["spec_decode_num_accepted_tokens_total"] - m0["spec_decode_num_accepted_tokens_total"]
    print(f"{cat:6s} AL {1 + a / max(d, 1):.2f}  {toks / dt:.0f} tok/s ({toks} tok)")
