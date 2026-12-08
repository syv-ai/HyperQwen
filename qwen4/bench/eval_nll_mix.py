"""Mean NLL per token of fixed text when N texts are scored in the same steps (prompt_logprobs). Lower is better.

    python eval_nll_mix.py N [WIN (256)] FILE...

`eval_nll.py` scores one document at a time, so a step holds rows of one text. This cuts the files into windows of
WIN tokens and scores N windows at a time. On a server started with `--long-prefill-token-threshold 1` every
running window advances one token per step: the step then holds one row of each of N unrelated texts, which is
the batch a decode step of N streams has. That is what the batch-dependent paths see, moe-share above all (it
moves experts by what else is in the batch):

    MODE=conc MODEL=... WARMUP=0 bash qwen4/serve.sh --long-prefill-token-threshold 1

Only full windows are scored, in groups of N (the last incomplete group is dropped). The scheduler lifts the
one-token cap for a request that is alone, so a window that reached an idle engine first would be scored in one
step and leave N-1 rows to the others. Each group therefore starts behind a request of BLOCK (1000) tokens that
occupies the engine for one step (at most the server's --max-num-batched-tokens): the N windows queue up
meanwhile and then start, advance and end together. The last line counts the groups where that did not hold (a
window ended early, or the first request was still running): repeat such a run.

Compare runs with the same N, WIN and files. One run moves by about 0.001 with the int8 GDN state (the rows
arrive in another order and the state rounds differently): repeat it and compare means. DUMP=file writes
[file name, NLL] of every window as JSON, to see whether a difference is spread over the windows or sits in a few
texts. PORT as for serve.sh.
"""
import json, os, sys, threading, time, urllib.request
N = int(sys.argv[1])
WIN = int(sys.argv[2]) if sys.argv[2].isdigit() else 256
files = sys.argv[3:] if sys.argv[2].isdigit() else sys.argv[2:]
port = os.environ.get("PORT", "8000")
BLOCK = int(os.environ.get("BLOCK", "1000"))


def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.load(r)


wins = []; every = []; name = []
for p in files:
    ids = post("/tokenize", {"model": "qwen4", "prompt": open(p, errors="ignore").read()})["tokens"]
    wins += [ids[s:s + WIN] for s in range(0, len(ids) - WIN + 1, WIN)]
    name += [os.path.basename(p)] * (len(ids) // WIN)
    every += ids
wins = wins[:len(wins) // N * N]
if not wins:
    sys.exit(f"fewer than {N} full windows of {WIN} tokens in {len(files)} files")
block = (every * (BLOCK // len(every) + 1))[:BLOCK]
res = [None] * len(wins); done = [0.0] * len(wins)


def run(i):
    r = post("/v1/completions", {"model": "qwen4", "prompt": wins[i], "max_tokens": 1, "temperature": 0,
                                 "prompt_logprobs": 0})
    done[i] = time.time()
    nll = 0.0; n = 0
    for t, d in zip(wins[i][1:], r["choices"][0]["prompt_logprobs"][1:]):
        if d:
            nll -= d[str(t)]["logprob"] if str(t) in d else list(d.values())[0]["logprob"]; n += 1
    res[i] = (nll, n)


t0 = time.time(); ragged = 0
for g in range(0, len(wins), N):
    # the logprobs of the first request are not used: they only make its one step long enough for N arrivals
    first = threading.Thread(target=post, args=("/v1/completions", {
        "model": "qwen4", "prompt": block, "max_tokens": 1, "temperature": 0, "prompt_logprobs": 0}))
    tg = time.time(); first.start(); time.sleep(0.05)
    th = [threading.Thread(target=run, args=(i,)) for i in range(g, g + N)]
    for t in th: t.start()
    for t in th: t.join()
    if any(r is None for r in res[g:g + N]):
        sys.exit("a request failed")
    end = max(done[g:g + N])
    ragged += first.is_alive() or end - min(done[g:g + N]) > 0.05 * (end - tg)
    first.join()
tot = sum(r[0] for r in res); n = sum(r[1] for r in res)
if os.environ.get("DUMP"):
    json.dump([[f, round(r[0] / r[1], 5)] for f, r in zip(name, res)], open(os.environ["DUMP"], "w"))
print(f"NLL/token {tot / n:.4f} over {n} tokens ({len(wins)} windows of {WIN}, {N} at a time, {time.time() - t0:.0f} s"
      + (f"; {ragged} of {len(wins) // N} groups did not run in step: repeat" if ragged else "") + ")")
