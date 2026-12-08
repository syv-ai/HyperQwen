"""HumanEval-164 and GSM8K-200 with the prompts and the scoring of chenwainuo/qwen4_fast (Apache-2.0,
tools/eval_accuracy.py), against a running server: greedy, 512 new tokens, thinking off, one request at a time.

    python qwen4/bench/suites.py humaneval HumanEval.jsonl.gz [LIMIT [OUT.json]]
    python qwen4/bench/suites.py gsm8k test-00000-of-00001.parquet [LIMIT [OUT.json]]
    RESCORE=OUT.json python qwen4/bench/suites.py humaneval HumanEval.jsonl.gz    # score saved answers again

The data files are OpenAI's: `data/HumanEval.jsonl.gz` of github.com/openai/human-eval and `main/test-*.parquet` of
the Hugging Face dataset openai/gsm8k (read with pyarrow).

HumanEval answers are executed. Each runs in a Python process of its own, in an empty temporary directory, without
stdin, for at most HE_TIMEOUT s (5, their limit), with 4 GiB of memory and 64 MiB of output where the system has
such limits, and what it started is killed with it. That keeps an answer from disturbing the run. It does not keep
it from doing harm: run this where running model-written code is acceptable. An answer passes as in their check:
the program (the prompt, the answer, the tests and the call of `check`) runs to its end without an exception. An
answer that exits on the way fails, and code under `if __name__ == "__main__"` does not run. Their rule for
finding the code in an answer is kept as it is, so that the scores compare: the opening fence is part of the
prompt, and an answer that goes on with a second fenced block after its code fails.

Their statistic is the mean over the problems of each problem's decode rate; the pooled rate (all tokens over all
decode time) is printed beside it. Tokens per step come from /metrics. The problems run in chunks of CHUNK (10)
between two canary requests, and a chunk is repeated when a canary's first token took longer than TTFT_OK ms
(110): a shared host has phases in which the engine's Python runs 2-3 times slower. Repeats and waiting take at
most WAIT_S s (600) of a run; after that the chunks count as they come, and the last line says how many did. Set
TTFT_OK to what a short request's first token takes on your box when it is healthy, or to 0 for no check."""
import gzip, json, os, re, signal, subprocess, sys, tempfile, time, urllib.request
URL = "http://127.0.0.1:" + os.environ.get("PORT", "8000")
if len(sys.argv) < 3 or sys.argv[1] not in ("humaneval", "gsm8k"):
    sys.exit(__doc__)
SUITE, DATA = sys.argv[1], sys.argv[2]
LIMIT = int(sys.argv[3]) if len(sys.argv) > 3 else (164 if SUITE == "humaneval" else 200)
OUT = sys.argv[4] if len(sys.argv) > 4 else None
MAXT = int(os.environ.get("MAXT", "512"))
RESCORE = os.environ.get("RESCORE")  # a file written as OUT: its answers are scored again, without a server
HE_TIMEOUT = float(os.environ.get("HE_TIMEOUT", "5"))


def post(path, body):
    r = urllib.request.urlopen(urllib.request.Request(URL + path, json.dumps(body).encode(),
                                                      {"Content-Type": "application/json"}))
    return json.load(r)


def metric():
    t = urllib.request.urlopen(URL + "/metrics").read().decode()
    v = {"spec_decode_num_drafts_total": 0.0, "spec_decode_num_accepted_tokens_total": 0.0}
    for line in t.splitlines():
        for k in v:
            if line.startswith("vllm:" + k):
                v[k] = float(line.split()[-1])
    return v


def chat_ids(user_msg, tail=()):
    """the token ids of a chat prompt, then `tail`: tokens the answer starts with"""
    return post("/tokenize", {"model": "qwen4", "messages": [{"role": "user", "content": user_msg}],
                              "add_generation_prompt": True,
                              "chat_template_kwargs": {"enable_thinking": False}})["tokens"] + list(tail)


def generate(ids, max_tokens=MAXT):
    b = {"model": "qwen4", "prompt": ids, "max_tokens": max_tokens, "temperature": 0.0, "stream": True,
         "stream_options": {"include_usage": True, "continuous_usage_stats": True}}
    t0 = time.perf_counter()
    r = urllib.request.urlopen(urllib.request.Request(URL + "/v1/completions", json.dumps(b).encode(),
                                                      {"Content-Type": "application/json"}))
    text = []
    t1 = n1 = None
    n = 0
    t2 = t0
    for line in r:
        if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
            continue
        d = json.loads(line[6:])
        if d.get("error") or d.get("object") == "error":
            raise RuntimeError(f"the server answered a request with an error: {json.dumps(d)[:400]}")
        u = d.get("usage")
        if u and u.get("completion_tokens"):
            n = u["completion_tokens"]
            t2 = time.perf_counter()
            if t1 is None:
                t1, n1 = t2, n
        for c in d.get("choices") or []:
            text.append(c.get("text") or "")
    if not n:
        raise RuntimeError("the server sent no tokens for a request")
    return "".join(text), n, n1 or 0, t0, t1 or t2, t2


def he_program(prompt_code, completion_text, test_code, entry_point):
    # the rules of check_humaneval_solution in their tools/eval_accuracy.py
    text = completion_text
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    body = m.group(1) if m else text.split("```")[0]
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\b", body, re.MULTILINE):
        return prompt_code + "\n" + body + "\n\n" + test_code + f"\n\ncheck({entry_point})\n"
    lines = body.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines and not lines[0].startswith((" ", "\t")):
        lines = ["    " + ln if ln.strip() else ln for ln in lines]
    return prompt_code + "\n".join(lines) + "\n\n" + test_code + f"\n\ncheck({entry_point})\n"


# What runs an answer: the program in an empty namespace, as `exec(code, ns, ns)` in their worker runs it (so
# `__name__` is not "__main__"), and a mark once it has run to its end. An exception, an exit and a kill leave no
# mark. The limits are best effort: not every system has them.
HE_RUNNER = """
import sys
try:
    import resource
    for what, limit in ((resource.RLIMIT_AS, 4 << 30), (resource.RLIMIT_FSIZE, 64 << 20)):
        try:
            resource.setrlimit(what, (limit, limit))
        except (ValueError, OSError):
            pass
except ImportError:
    pass
exec(compile(open(sys.argv[1]).read(), "answer", "exec"), {})
open(sys.argv[2], "w").write("passed")
"""


def he_run(prog):
    """(passed, the reason if not) for one program of he_program"""
    with tempfile.TemporaryDirectory(prefix="he_") as d:
        p, out, mark = (os.path.join(d, x) for x in ("prog.py", "output.txt", "passed"))
        with open(p, "w") as f:
            f.write(prog)
        with open(out, "wb") as o:
            proc = subprocess.Popen([sys.executable, "-I", "-c", HE_RUNNER, p, mark], cwd=d, stdin=subprocess.DEVNULL,
                                    stdout=o, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                proc.wait(timeout=HE_TIMEOUT)
                timeout = False
            except subprocess.TimeoutExpired:
                timeout = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)  # the answer's process, if it still runs, and what it started
            except (ProcessLookupError, PermissionError):
                pass
            proc.wait()
        if timeout:
            return False, "Timeout"
        if os.path.exists(mark):
            return True, ""
        with open(out, "rb") as f:
            f.seek(max(os.path.getsize(out) - 2000, 0))
            tail = f.read().decode("utf-8", "replace").strip().splitlines()
        return False, (tail[-1] if tail else f"exit code {proc.returncode}")[:200]


def gsm_number(text):
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    m = re.findall(r"####\s*([-+]?\$?\d[\d,]*(?:\.\d+)?)", text)
    if m:
        return m[-1].replace(",", "").replace("$", "").strip()
    m = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if m:
        nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", m[-1])
        if nums:
            return nums[-1].replace(",", "").strip()
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip() if nums else None


def norm_num(s):
    if s is None:
        return None
    try:
        v = float(s)
        return str(int(round(v))) if abs(v - round(v)) < 1e-6 else f"{v:.6g}"
    except Exception:
        return s.strip()


if SUITE == "humaneval":
    rows = [json.loads(x) for x in gzip.open(DATA, "rt") if x.strip()][:LIMIT]
else:
    import pyarrow.parquet as pq
    t = pq.read_table(DATA)
    rows = [{"question": q, "answer": a} for q, a in zip(t.column("question").to_pylist()[:LIMIT],
                                                         t.column("answer").to_pylist()[:LIMIT])]


def make_prompts():
    if SUITE == "humaneval":
        fence = post("/tokenize", {"model": "qwen4", "prompt": "```python\n", "add_special_tokens": False})["tokens"]
        return [chat_ids("Complete the following Python function. Output ONLY valid Python code "
                         "(either the full function or its body) inside a ```python code block, with no explanations.\n\n"
                         f"```python\n{r['prompt']}```", fence) for r in rows]
    return [chat_ids("Solve the following grade-school math problem concisely step by step. "
                     "End your response with the final numeric answer on the last line in the exact format: "
                     f"#### <number>\n\nProblem: {r['question']}") for r in rows]


prompts = CANARY = None
CHUNK = int(os.environ.get("CHUNK", "10"))
TTFT_OK = float(os.environ.get("TTFT_OK", "110"))  # ms to the canary's first token: ~75 on the test box, 200+ in a slow phase
WAIT_S = float(os.environ.get("WAIT_S", "600"))    # the most a run spends on repeated chunks and on waiting for the host


def canary():
    """ms to the first token of a short request: the host's health, whatever the drafter"""
    _, _, _, t0, t1, _ = generate(CANARY, 24)
    return (t1 - t0) * 1e3


def one(i):
    ids = prompts[i]
    m0 = metric()
    text, n, n1, t0, t1, t2 = generate(ids)
    m1 = metric()
    a = m1["spec_decode_num_accepted_tokens_total"] - m0["spec_decode_num_accepted_tokens_total"]
    d = m1["spec_decode_num_drafts_total"] - m0["spec_decode_num_drafts_total"]
    # the step that ends the prompt and every verify step; a step per token without a drafter. Not tokens minus
    # accepted drafts: the last step accepts drafts past the answer's end that are never sent
    st = d + 1 if d > 0 else float(max(n, 1))
    return {"i": i, "prompt_tokens": len(ids), "tokens": n, "first_tokens": n1, "accepted": a, "steps": st,
            "decode_s": t2 - t1, "whole_s": t2 - t0, "first_ms": (t1 - t0) * 1e3,
            "decode_tps": (n - n1) / (t2 - t1) if t2 > t1 and n > n1 else 0.0, "al": n / st, "text": text}


def measure():
    """every problem's request, in chunks between two canaries: the details, the chunks repeated, the chunks
    taken as they came, the slowest canary"""
    generate(prompts[0])  # warm
    canary()
    details = []
    repeats = slow_chunks = 0
    worst = waited = 0.0
    gate = TTFT_OK > 0
    for i in range(0, len(rows), CHUNK):
        idx = range(i, min(i + CHUNK, len(rows)))
        while True:
            t = time.time()
            c0 = c1 = canary()
            if not gate or c0 <= TTFT_OK or waited >= WAIT_S:
                got = [one(j) for j in idx]
                c1 = canary()
                if not gate or max(c0, c1) <= TTFT_OK:
                    break
                if waited >= WAIT_S:
                    slow_chunks += 1
                    break
            # a slow phase: wait for it to pass (two minutes, then look again) and run the chunk again; what
            # the dropped chunk took counts as waiting too
            repeats += 1
            while canary() > TTFT_OK and time.time() - t < 120 and waited + time.time() - t < WAIT_S:
                time.sleep(2)
            waited += time.time() - t
        worst = max(worst, c0, c1)
        details += got
        done = i + CHUNK
        if done % (CHUNK * 4) == 0:
            print(f"  {min(done, len(rows))}/{len(rows)}: canary {c0:.0f}/{c1:.0f} ms, {repeats} chunk repeats", flush=True)
    return details, repeats, slow_chunks, worst


if RESCORE:
    saved = json.load(open(RESCORE))
    details, was = saved["details"][:LIMIT], saved.get("summary", {})
    repeats, slow_chunks, worst = was.get("chunk_repeats", 0), was.get("slow_chunks", 0), was.get("canary_worst_ms", 0.0)
else:
    prompts = make_prompts()
    CANARY = chat_ids("Count from one to sixty in English words, separated by commas.")
    details, repeats, slow_chunks, worst = measure()
    if OUT:  # the answers are safe before anything is scored
        json.dump({"details": details}, open(OUT, "w"))
ok = 0
for x in details:
    r = rows[x["i"]]
    if SUITE == "humaneval":
        good, err = he_run(he_program(r["prompt"], x["text"], r["test"], r["entry_point"]))
    else:
        got_n, gold = norm_num(gsm_number(x["text"])), norm_num(gsm_number(r["answer"]))
        good, err = got_n is not None and got_n == gold, f"{got_n} / {gold}"
    x["ok"], x["err"] = bool(good), err
    ok += good
tok = sum(x["tokens"] for x in details)
dec_n = sum(x["tokens"] - x["first_tokens"] for x in details)
dec_t = sum(x["decode_s"] for x in details)
whole_t = sum(x["whole_s"] for x in details)
steps = sum(x["steps"] for x in details)
rates = [x["decode_tps"] for x in details if x["decode_tps"] > 0] or [0.0]
summary = {"suite": SUITE, "n": len(rows), "right": ok, "pct": round(100.0 * ok / len(rows), 2),
           "mean_of_rates": round(sum(rates) / len(rates), 1), "peak_rate": round(max(rates), 1),
           "pooled_decode_tps": round(dec_n / max(dec_t, 1e-9), 1), "pooled_whole_tps": round(tok / whole_t, 1),
           "al": round(tok / steps, 3), "mean_al": round(sum(x["al"] for x in details) / len(details), 3),
           "step_ms": round(dec_t * 1e3 / max(steps - len(details), 1), 2), "tokens": int(tok),
           "canary_worst_ms": round(worst, 1), "chunk_repeats": repeats, "slow_chunks": slow_chunks,
           "mean_tokens": round(tok / len(rows), 1), "wall_s": round(whole_t, 1)}
if OUT:
    json.dump({"summary": summary, "details": details}, open(OUT, "w"))
print(f"{SUITE}-{len(rows)}: {ok}/{len(rows)} ({summary['pct']}%)  mean of per-problem rates {summary['mean_of_rates']} tok/s "
      f"(peak {summary['peak_rate']})  pooled decode {summary['pooled_decode_tps']}  whole requests {summary['pooled_whole_tps']}  "
      f"{summary['al']} tokens per step (mean over problems {summary['mean_al']})  {summary['step_ms']} ms per step  "
      f"{summary['mean_tokens']} tokens per answer  {repeats} chunks repeated for a slow host, "
      f"{slow_chunks} chunks taken slow", flush=True)
