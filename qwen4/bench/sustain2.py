"""Closed-loop load: keep N prose requests in flight for D seconds (replace each as it finishes).
Reports output tokens/s over the measurement window (after a warm-up), counting streamed tokens.
SPREAD=1 draws each request's length from OUT/2..3*OUT/2, so the streams do not all finish (and re-arrive) at once."""
import asyncio, aiohttp, json, random, sys, time
N = int(sys.argv[1]); D = float(sys.argv[2]) if len(sys.argv) > 2 else 90; OUT = int(sys.argv[3]) if len(sys.argv) > 3 else 512
if D <= 15: sys.exit("sustain2.py: D has to be more than 15 (seconds): the first 15 s are warm-up and are not counted")
TOPICS = ["a lighthouse", "the sea at night", "a city in winter", "an old library", "a train journey", "a mountain village",
          "a summer storm", "a market at dawn", "a forgotten garden", "a ship's captain", "a jazz club", "a desert crossing"]
import os
URL = "http://127.0.0.1:" + os.environ.get("PORT", "8000") + "/v1/chat/completions"
MODE = os.environ.get("MODE", "prose")
SPREAD = os.environ.get("SPREAD", "0") == "1"
CODE = ["a priority queue", "an LRU cache", "a JSON tokenizer", "a trie", "Dijkstra shortest paths", "a rate limiter", "a matrix class", "an interval tree"]
stamps = []
ttfts = []   # (send time, seconds to the first token)
async def worker(s, wid, t_end):
    k = 0
    while time.time() < t_end:
        k += 1
        p = (f"Write a long, vivid story about {random.choice(TOPICS)} (variant {wid}-{k})." if MODE == "prose" else f"Write a complete, well-commented Python module implementing {random.choice(CODE)} with unit tests (variant {wid}-{k}).")
        out = random.randint(OUT // 2, OUT * 3 // 2) if SPREAD else OUT
        b = {"model": "qwen4", "messages": [{"role": "user", "content": p}], "max_tokens": out, "temperature": 0.7,
             "top_p": 0.8, "top_k": 20, "stream": True, "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False},
             "stream_options": {"include_usage": True, "continuous_usage_stats": True}}
        prev = 0; sent = time.time()
        async with s.post(URL, json=b) as r:
            async for line in r.content:
                if line.startswith(b"data: {"):
                    d = json.loads(line[6:])
                    u = d.get("usage")
                    if u and u.get("completion_tokens") is not None:
                        c = u["completion_tokens"]
                        if prev == 0 and c > 0:
                            ttfts.append((sent, time.time() - sent))
                        stamps.extend([time.time()] * (c - prev)); prev = c
async def main():
    t0 = time.time(); t_end = t0 + D
    # limit=0: aiohttp's connector holds 100 connections by default, so streams past the 100th waited for one
    # (a run with N=128 had 100 requests in flight, PR #499)
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0),
                                     timeout=aiohttp.ClientTimeout(total=3600)) as s:
        await asyncio.gather(*[worker(s, i, t_end) for i in range(N)])
    w0, w1 = t0 + 15, t_end
    n = sum(w0 <= t <= w1 for t in stamps)
    tt = sorted(d for t, d in ttfts if t >= w0)
    ttft = f"; TTFT p50 {tt[len(tt) // 2] * 1e3:.0f} ms p90 {tt[len(tt) * 9 // 10] * 1e3:.0f} ms over {len(tt)} requests" if tt else ""
    print(f"N={N} sustained {n / (w1 - w0):.1f} tok/s over {w1 - w0:.0f}s window (tokens counted; total {len(stamps)}){ttft}")
asyncio.run(main())
