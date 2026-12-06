"""Mean NLL per token of fixed text under the served model (prompt_logprobs). Lower is better.
Compares quantization variants: run against each server with the same files and the same WIN.

    python eval_nll.py [FILE ...]      (default: the repo's README.md, docs/install.md, docs/docker.md)

Each file is tokenized by the server (/tokenize) and scored in consecutive windows of WIN tokens. WIN defaults
to the server's max_model_len - 1, so a file that fits is one request, as before, and a longer one (the default
docs exceed MODE=conc's 2048) still scores. The first token of each window has no logprob and is skipped. A shorter
window gives tokens less context and a higher NLL: compare runs with the same WIN. A rejected request prints the
server's error body."""
import json, os, sys, urllib.error, urllib.request
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
files = sys.argv[1:] or [os.path.join(ROOT, p) for p in ("README.md", "docs/install.md", "docs/docker.md")]
port = os.environ.get("PORT", "8000")


def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        sys.exit(f"{path}: HTTP {e.code}: {e.read(4096).decode('utf-8', 'replace') or e.reason}")


def max_len():
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models") as r:
        return json.load(r)["data"][0].get("max_model_len") or 2048


WIN = int(os.environ.get("WIN") or max_len() - 1)
tot_nll = 0.0; tot_n = 0
for p in files:
    ids = post("/tokenize", {"model": "qwen4", "prompt": open(p).read()})["tokens"]
    for s in range(0, len(ids), WIN):
        chunk = ids[s:s + WIN]
        if len(chunk) < 2:
            continue
        r = post("/v1/completions", {"model": "qwen4", "prompt": chunk, "max_tokens": 1, "temperature": 0,
                                     "prompt_logprobs": 0})
        for t, d in zip(chunk[1:], r["choices"][0]["prompt_logprobs"][1:]):
            if d:
                tot_nll -= d[str(t)]["logprob"] if str(t) in d else list(d.values())[0]["logprob"]; tot_n += 1
print(f"NLL/token {tot_nll/tot_n:.4f} over {tot_n} tokens ({len(files)} files, WIN={WIN})")
