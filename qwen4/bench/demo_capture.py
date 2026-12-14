"""The recordings behind the film at the top of the README (qwen4/bench/demo): what arrived, and when.

    python qwen4/bench/demo_capture.py single LANE OUT_DIR     # one request at a time -> OUT_DIR/LANE.json
    python qwen4/bench/demo_capture.py batch N D OUT_DIR       # N at once for D s     -> OUT_DIR/batch.json

`single` is run once per lane against a server started in that lane's mode (there is one GPU, so the lanes are
recorded one after the other and the film replays them side by side at their recorded speed):

    MODE=conc MML=4096 ... bash qwen4/serve.sh     # one token per step      -> LANE conc
    MODE=mtp ...           bash qwen4/serve.sh     # the MTP head's drafts   -> LANE mtp
    MODE=dflash ...        bash qwen4/serve.sh     # the DFlash2 drafter's   -> LANE dflash

It sends four prompts, greedy, thinking off, each answer to its own stop token: a chat question, a function to
write, a module to write, and a file of this repository to send back with one function renamed. Every streamed chunk is kept with
the time it arrived after the first one and the number of tokens in it (the server's own running count, so a
chunk of several accepted drafts counts as what it is). Each prompt runs RUNS (3) times and the run with the
median decode rate is the one kept; the rates of all runs are in the file.

`batch` is bench/sustain2.py with a record of every request: N prose requests in flight for D seconds, each
replaced as it finishes (a one-line prompt, 512 tokens of answer, T 0.7, top_p 0.8, top_k 20), and the rate is
the tokens streamed after the first 15 seconds over the time left. It also writes when each request was sent,
got its first token and ended, and the tokens of every tenth of a second, which is what the film replays.

Standard library, and aiohttp for batch. Environment: PORT (8000), RUNS (3), EDIT_FILE (the file of the third
prompt; scripts/warmup.py of this directory's parent).
"""
import json
import os
import statistics
import sys
import time
import urllib.request
from pathlib import Path

URL = "http://127.0.0.1:" + os.environ.get("PORT", "8000")
RUNS = int(os.environ.get("RUNS", "3"))
WARM, OUT = 15, 512   # batch: seconds that are not counted, and the tokens of an answer (bench/sustain2.py)
SRC = Path(os.environ.get("EDIT_FILE") or Path(__file__).resolve().parents[1] / "scripts/warmup.py")
def prompt_list():
    return [
        ("chat", "Chat",
         "Explain briefly why 24 GB of VRAM is a hard constraint when serving a 35B model, and what can be done "
         "about it."),
        ("code", "Code",
         "Write a Python function that merges overlapping intervals. Include a short docstring and three test cases."),
        ("module", "A module",
         "Write a complete, well-commented Python module implementing an LRU cache with a time-to-live per entry, "
         "and unit tests for it."),
        ("edit", "Edit a file",
         "Here is a file:\n\n```python\n" + SRC.read_text(encoding="utf-8").rstrip() + "\n```\n\nRename the function "
         "`burst` to `send_burst` everywhere it is used, and change nothing else. Reply with the complete file in one "
         "```python block, no explanation."),
    ]


def stream(content, max_tokens=None):
    """One greedy request: (chunks [[ms after the first, text, tokens]], usage, seconds to the first chunk,
    seconds from the first chunk to the end)"""
    body = {"model": "qwen4", "messages": [{"role": "user", "content": content}], "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True, "continuous_usage_stats": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    if max_tokens:
        body["max_tokens"] = max_tokens
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = None
    chunks, usage, seen, counted = [], {}, 0, 0
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            if not line.startswith(b"data: {"):
                continue
            d = json.loads(line[6:])
            if d.get("usage"):
                usage = d["usage"]
                seen = usage.get("completion_tokens", seen)
            piece = "".join((c.get("delta") or {}).get("content") or "" for c in d.get("choices", []))
            if piece:
                now = time.perf_counter()
                if first is None:
                    first = now
                # tokens since the last chunk with text (a token whose bytes do not end a character has none)
                chunks.append([round((now - first) * 1000, 1), piece, max(seen - counted, 0)])
                counted = max(seen, counted)
    end = time.perf_counter()
    if chunks and seen > counted:   # the stop token has no text: it counts with the last chunk
        chunks[-1][2] += seen - counted
    return chunks, usage, (first or end) - t0, end - (first or end)


def single(lane, out):
    stream("Write one sentence about the weather.", max_tokens=32)   # first-use kernels are not part of a lane
    prompts = []
    for key, label, content in prompt_list():
        runs = []
        for _ in range(RUNS):
            chunks, usage, ttft, decode_s = stream(content)
            n = usage.get("completion_tokens", sum(c[2] for c in chunks))
            runs.append({"tokens": chunks, "n_out": n, "prompt_tokens": usage.get("prompt_tokens", 0),
                         "ttft_s": round(ttft, 3), "decode_s": round(decode_s, 3),
                         "decode_tok_s": round((n - 1) / decode_s, 1) if decode_s > 1e-3 else 0.0})
        runs.sort(key=lambda r: r["decode_tok_s"])
        kept = runs[len(runs) // 2]
        same = len({"".join(c[1] for c in r["tokens"]) for r in runs}) == 1
        print(f"{lane:8s} {key:5s} prompt={kept['prompt_tokens']:5d} out={kept['n_out']:5d} chunks={len(kept['tokens']):5d} "
              f"ttft={kept['ttft_s']:5.2f}s decode={kept['decode_tok_s']:6.1f} tok/s (runs: "
              f"{', '.join(str(r['decode_tok_s']) for r in runs)}; the same text in each: {same})", flush=True)
        prompts.append({"key": key, "label": label, "prompt": content, "runs_tok_s": [r["decode_tok_s"] for r in runs], **kept})
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"{lane}.json")
    json.dump({"lane": lane, "date": time.strftime("%Y-%m-%d", time.gmtime()), "prompts": prompts},
              open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote", path)


def batch(n, d, out):
    import asyncio
    import random

    import aiohttp

    if d <= WARM:
        sys.exit(f"batch: D has to be more than {WARM} (seconds): the first {WARM} s are warm-up and are not counted")
    topics = ["a lighthouse", "the sea at night", "a city in winter", "an old library", "a train journey",
              "a mountain village", "a summer storm", "a market at dawn", "a forgotten garden", "a ship's captain",
              "a jazz club", "a desert crossing"]
    stamps, rows = [], []   # the time of every token; per request (worker, sent, first token, end, tokens, prompt)

    async def worker(s, wid, t_end):
        k = 0
        while time.time() < t_end:
            k += 1
            b = {"model": "qwen4", "max_tokens": OUT, "temperature": 0.7, "top_p": 0.8, "top_k": 20, "stream": True,
                 "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False},
                 "messages": [{"role": "user", "content":
                               f"Write a long, vivid story about {random.choice(topics)} (variant {wid}-{k})."}],
                 "stream_options": {"include_usage": True, "continuous_usage_stats": True}}
            sent, first, prev, ptok = time.time(), None, 0, 0
            async with s.post(URL + "/v1/chat/completions", json=b) as r:
                async for line in r.content:
                    if line.startswith(b"data: {"):
                        u = json.loads(line[6:]).get("usage")
                        if u and u.get("completion_tokens") is not None:
                            c, now = u["completion_tokens"], time.time()
                            if prev == 0 and c > 0:
                                first = now
                            stamps.extend([now] * (c - prev))
                            prev, ptok = c, u.get("prompt_tokens", ptok)
            if first is not None:
                rows.append((wid, sent, first, time.time(), prev, ptok))

    async def main():
        t0 = time.time()
        # limit=0: aiohttp's connector holds 100 connections by default
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0),
                                         timeout=aiohttp.ClientTimeout(total=3600)) as s:
            await asyncio.gather(*[worker(s, i, t0 + d) for i in range(n)])
        return t0

    t0 = asyncio.run(main())
    if not stamps:
        print("batch: no completion tokens received", file=sys.stderr)
        sys.exit(2)
    w0, w1 = t0 + WARM, t0 + d
    in_window = sum(w0 <= t <= w1 for t in stamps)

    # The initial requests can keep producing tokens beyond the end of the window.
    # Only later sends qualify for latency, and a one-token answer has no TPOT.
    def pct(values, p):
        return values[min(len(values) - 1, int(len(values) * p))]

    ttft = sorted((r[2] - r[1]) * 1e3 for r in rows if r[1] >= w0)
    tpot = sorted((r[3] - r[2]) * 1e3 / (r[4] - 1) for r in rows if r[4] > 1 and r[1] >= w0)
    hist = [0] * (int((max(stamps) - t0) * 10) + 1)
    for t in stamps:
        hist[int((t - t0) * 10)] += 1
    res = {
        "date": time.strftime("%Y-%m-%d", time.gmtime()), "concurrency": n, "duration_s": d, "warmup_s": WARM,
        "output_len": OUT, "input_len": round(statistics.mean(r[5] for r in rows)),
        "sustained_tok_s": round(in_window / (w1 - w0), 1), "window_tokens": in_window, "generated": len(stamps),
        "requests": len(rows), "requests_done": sum(r[3] <= w1 for r in rows),
        "mean_ttft_ms": round(statistics.mean(ttft), 1) if ttft else None,
        "median_ttft_ms": round(statistics.median(ttft), 1) if ttft else None,
        "p90_ttft_ms": round(pct(ttft, 0.9), 1) if ttft else None,
        "p99_ttft_ms": round(pct(ttft, 0.99), 1) if ttft else None,
        "mean_tpot_ms": round(statistics.mean(tpot), 2) if tpot else None,
        "median_tpot_ms": round(statistics.median(tpot), 2) if tpot else None,
        "p99_tpot_ms": round(pct(tpot, 0.99), 2) if tpot else None,
        # per request: its worker, then seconds after the start: sent, first token, end; and its tokens
        "per_request": [[r[0], round(r[1] - t0, 3), round(r[2] - t0, 3), round(r[3] - t0, 3), r[4]] for r in sorted(rows)],
        "tokens_per_100ms": hist,
    }
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, "batch.json")
    with open(path, "w") as fp:
        json.dump(res, fp, separators=(",", ":"))
    first = (f"p50 {res['median_ttft_ms']:.0f} ms p90 {res['p90_ttft_ms']:.0f} ms over {len(ttft)} requests"
             if ttft else "n/a (no requests sent after warm-up)")
    per_token = f"{res['median_tpot_ms']} ms" if tpot else "n/a"
    print(f"N={n} sustained {res['sustained_tok_s']} tok/s over {w1 - w0:.0f}s window (tokens counted; total {len(stamps)}); "
          f"TTFT {first}; time per token median {per_token}; {res['requests']} requests")
    print("wrote", path)


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 3 and a[0] == "single":
        single(a[1], a[2])
    elif len(a) == 4 and a[0] == "batch":
        batch(int(a[1]), float(a[2]), a[3])
    else:
        sys.exit(__doc__)
