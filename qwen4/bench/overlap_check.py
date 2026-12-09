"""Does a request that overlaps other requests get an answer the model stands behind when asked alone?

    python overlap_check.py [PROMPT_TOKENS [STREAMS (2) [RUNS (3) [FILE ...]]]]

Each of STREAMS requests asks for a summary of its own slice of PROMPT_TOKENS tokens of the files (default: the
repo's README.md, docs/*.md, qwen4/README.md and qwen4/docs/*.md; PROMPT_TOKENS defaults to 3500, or what the
server's context leaves), greedy, MAXTOK (160) tokens, thinking off. Every request first runs alone. Then all are sent together,
RUNS times, STAGGER (0) seconds apart: the first to finish its prompt decodes while the others still read theirs,
which is the step shape a busy server has all the time and a test with one request at a time never has.

An overlapping answer need not be the alone answer: batching changes the last bits of the logits, and a greedy
answer can then take another word that was as likely. So every answer is scored by the server with nothing else
running: the NLL of its tokens after its prompt (prompt_logprobs), as a mean and as the worst mean over WINDOW
(16) consecutive tokens. An answer the model would give scores like the alone answer. A corrupted one does not:
MODE=mtp before gdn-replay-conv-window gave a few right words and then confident nonsense at 4 to 6 nats per
token, while the server's own logprobs for those tokens looked normal.

Exits 1 if an overlapping answer's mean NLL is more than TOL (0.5) above its alone answer's, or its worst window
more than WTOL (2.0) above the alone answer's worst window. SHOW=1 prints every answer, not only the flagged ones.
PORT and VLLM_API_KEY as for serve.sh.
"""
import glob, json, os, sys, threading, time, urllib.error, urllib.request
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
port = os.environ.get("PORT", "8000")
MAXTOK = int(os.environ.get("MAXTOK", "160"))
WINDOW = int(os.environ.get("WINDOW", "16"))
TOL = float(os.environ.get("TOL", "0.5")); WTOL = float(os.environ.get("WTOL", "2.0"))
STAGGER = float(os.environ.get("STAGGER", "0"))
HDR = {"Content-Type": "application/json"}
if os.environ.get("VLLM_API_KEY"):
    HDR["Authorization"] = "Bearer " + os.environ["VLLM_API_KEY"]


def post(path, body, stream=False):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), HDR)
    try:
        r = urllib.request.urlopen(req, timeout=3600)
    except urllib.error.HTTPError as e:
        sys.exit(f"{path}: HTTP {e.code}: {e.read(4096).decode('utf-8', 'replace') or e.reason}")
    if stream:
        return r
    with r:
        return json.load(r)


with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/models", headers=HDR)) as r:
    MML = json.load(r)["data"][0].get("max_model_len") or 2048
args = sys.argv[1:]
N = int(args.pop(0)) if args and args[0].isdigit() else min(3500, MML - MAXTOK - 100)
S = int(args.pop(0)) if args and args[0].isdigit() else 2
RUNS = int(args.pop(0)) if args and args[0].isdigit() else 3
files = args or [os.path.join(ROOT, "README.md")] + sorted(glob.glob(os.path.join(ROOT, "docs", "*.md"))) + [
    os.path.join(ROOT, "qwen4", "README.md")] + sorted(glob.glob(os.path.join(ROOT, "qwen4", "docs", "*.md")))
if N + MAXTOK + 100 > MML:
    sys.exit(f"{N} prompt tokens and {MAXTOK} answer tokens do not fit the server's context of {MML}")

# /tokenize refuses a request of more than 131,072 tokens (HTTP 400), and the default files together are past
# that: the text goes in pieces of PIECE characters, and only as many files as the prompts need.
PIECE = 100_000
ids = []
for p in files:
    text = open(p, errors="ignore").read() + "\n\n"
    for k in range(0, len(text), PIECE):
        ids += post("/tokenize", {"model": "qwen4", "prompt": text[k:k + PIECE], "add_special_tokens": False})["tokens"]
    if len(ids) >= N * S:
        break
if len(ids) < N * S:
    sys.exit(f"{len(files)} files hold {len(ids)} tokens, {S} prompts of {N} need {N * S}: pass more files")
prompts = []
for i in range(S):
    part = post("/detokenize", {"model": "qwen4", "tokens": ids[i * N:(i + 1) * N]})["prompt"]
    prompts.append(post("/tokenize", {"model": "qwen4", "add_generation_prompt": True,
                                      "chat_template_kwargs": {"enable_thinking": False}, "messages": [
        {"role": "user", "content": "Summarize the following text in a few sentences.\n\n" + part}]})["tokens"])


def generate(i, res):
    """Answer of prompt i: token ids, text, and when the first and the last token arrived."""
    b = {"model": "qwen4", "prompt": prompts[i], "max_tokens": MAXTOK, "temperature": 0, "stream": True,
         "logprobs": 1, "return_tokens_as_token_ids": True}
    toks = []; text = ""; first = None
    with post("/v1/completions", b, stream=True) as r:
        for line in r:
            if not line.startswith(b"data: {"):
                continue
            c = (json.loads(line[6:]).get("choices") or [None])[0]
            if not c:
                continue
            got = [int(t.split(":")[1]) for t in ((c.get("logprobs") or {}).get("tokens") or [])]
            if got and first is None:
                first = time.time()
            toks += got; text += c.get("text") or ""
    res[i] = {"ids": toks, "text": text, "first": first or time.time(), "end": time.time()}


def score(i, a):
    """Mean NLL of answer a after prompt i with nothing else running, and the worst mean over WINDOW tokens."""
    if not a["ids"]:
        return 0.0, 0.0
    r = post("/v1/completions", {"model": "qwen4", "prompt": prompts[i] + a["ids"], "max_tokens": 1,
                                 "temperature": 0, "prompt_logprobs": 0})
    nll = []
    for t, d in zip(a["ids"], r["choices"][0]["prompt_logprobs"][len(prompts[i]):]):
        nll.append(-(d[str(t)]["logprob"] if str(t) in d else list(d.values())[0]["logprob"]))
    w = min(WINDOW, len(nll))
    return sum(nll) / len(nll), max(sum(nll[k:k + w]) for k in range(len(nll) - w + 1)) / w


def show(tag, a, m, w):
    print(f"    {tag}: {len(a['ids'])} tokens, NLL {m:.3f}, worst {WINDOW} {w:.2f} | " + a["text"][:140].replace("\n", " "))


alone = [None] * S
for i in range(S):
    generate(i, alone)
ref = [score(i, alone[i]) for i in range(S)]
print(f"{S} prompts of {len(prompts[0])} tokens, {MAXTOK} answer tokens, context {MML}; alone: "
      + ", ".join(f"NLL {m:.3f} (worst {WINDOW}: {w:.2f})" for m, w in ref))
bad = 0; overlapped = 0
for run in range(RUNS):
    res = [None] * S
    th = [threading.Thread(target=generate, args=(i, res)) for i in range(S)]
    for t in th:
        t.start(); time.sleep(STAGGER)
    for t in th: t.join()
    last_first = max(a["first"] for a in res)
    for i in range(S):
        m, w = score(i, res[i])
        same = next((k for k, (x, y) in enumerate(zip(alone[i]["ids"], res[i]["ids"])) if x != y),
                    min(len(alone[i]["ids"]), len(res[i]["ids"])))
        # time this request decoded while another one had not produced a token yet (it was still in its prompt)
        over = max(0.0, min(res[i]["end"], last_first) - res[i]["first"])
        flag = m > ref[i][0] + TOL or w > ref[i][1] + WTOL
        bad += flag; overlapped += over > 0
        print(f"run {run + 1} request {i}: NLL {m:.3f} (alone {ref[i][0]:.3f}), worst {WINDOW}: {w:.2f} (alone {ref[i][1]:.2f}), "
              f"alone answer for {same} of {len(res[i]['ids'])} tokens, decoded {over:.1f} s next to a prompt"
              + ("  <-- CORRUPTED" if flag else ""))
        if flag or os.environ.get("SHOW") == "1":
            show("alone  ", alone[i], *ref[i]); show("overlap", res[i], m, w)
print(f"overlap check: {bad} of {RUNS * S} answers flagged ({overlapped} decoded next to another request's prompt)"
      + ("" if overlapped else "; no request overlapped a prompt: use longer prompts or more streams"))
sys.exit(1 if bad else 0)
