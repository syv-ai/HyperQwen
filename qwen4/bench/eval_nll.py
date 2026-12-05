"""Mean NLL per token of fixed text under the served model (prompt_logprobs, one request per file). Lower is better.
Compares quantization variants: run against each server with the same files.

    python eval_nll.py [FILE ...]      (default: the repo's README.md, docs/install.md, docs/docker.md)"""
import json, os, sys, urllib.request
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
files = sys.argv[1:] or [os.path.join(ROOT, p) for p in ("README.md", "docs/install.md", "docs/docker.md")]
port = os.environ.get("PORT", "8000")
tot_nll = 0.0; tot_n = 0
for p in files:
    b = {"model": "qwen4", "prompt": open(p).read(), "max_tokens": 1, "temperature": 0, "prompt_logprobs": 0}
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions",
        json.dumps(b).encode(), {"Content-Type": "application/json"})))
    for d in r["choices"][0]["prompt_logprobs"][1:]:
        if d:
            tot_nll -= list(d.values())[0]["logprob"]; tot_n += 1
print(f"NLL/token {tot_nll/tot_n:.4f} over {tot_n} tokens ({len(files)} files)")
