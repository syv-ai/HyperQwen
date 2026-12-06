"""Prose decode throughput: N concurrent streaming chat requests, thinking off.
python bench_q4.py --n 1,16,64 --out 512 [--port 8080]
Reports per-N: aggregate decode tok/s (tokens after each stream's first token / decode window),
e2e agg, per-stream median tok/s, TTFT median."""
import argparse, asyncio, json, time, random, statistics
import aiohttp, os
TEMP = float(os.environ.get("TEMP", "0.7"))
TOPICS = ["a lighthouse keeper who finds a message in a bottle", "the history of the Silk Road",
 "a city where it never stops raining", "why bees dance", "a chef cooking for a dying king",
 "the first winter on Mars", "an old violin and its seven owners", "how glaciers shape valleys",
 "a detective who can hear lies", "the life cycle of a star", "a village under a volcano",
 "two rival clockmakers", "the invention of paper", "a train that never arrives",
 "migrating whales", "a library with infinite rooms"]
async def one(sess, url, model, i, out, salt, res):
    topic = TOPICS[i % len(TOPICS)]
    body = {"model": model, "messages": [{"role": "user", "content":
        f"[{salt}-{i}] Write a long, richly detailed piece of prose about {topic}. Do not use lists or headings."}],
        "max_tokens": out, "min_tokens": out, "temperature": TEMP, "top_p": 0.8 if TEMP else 1.0, "top_k": 20 if TEMP else -1,
        "stream": True, "stream_options": {"include_usage": True}, "ignore_eos": True,
        "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}}
    t0 = time.perf_counter(); first = None; last = None; ntok = 0; stamps = []
    async with sess.post(url, json=body) as r:
        if r.status != 200:
            raise RuntimeError(f"{r.status} {await r.text()}")
        async for line in r.content:
            line = line.strip()
            if not line.startswith(b"data: ") or line == b"data: [DONE]": continue
            d = json.loads(line[6:])
            if d.get("usage"): ntok = d["usage"]["completion_tokens"]
            if d.get("choices") and (d["choices"][0]["delta"].get("content") or d["choices"][0]["delta"].get("reasoning_content") or d["choices"][0]["delta"].get("reasoning")):
                now = time.perf_counter()
                if first is None: first = now
                last = now; stamps.append(now)
    res.append((t0, first, last, ntok, stamps))
async def run(n, out, port, model):
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    res = []; salt = f"{time.time():.0f}{random.random():.4f}"
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600)) as s:
        T0 = time.perf_counter()
        await asyncio.gather(*[one(s, url, model, i, out, salt, res) for i in range(n)])
        T1 = time.perf_counter()
    lastfirst = max(r[1] for r in res); firstlast = min(r[2] for r in res)
    tot = sum(r[3] for r in res)
    per = [(r[3] - 1) / (r[2] - r[1]) for r in res if r[2] > r[1]]
    # steady-state: tokens/s summed over streams while all are decoding
    agg_dec = sum(per)
    ttft = statistics.median(r[1] - r[0] for r in res)
    # steady state: chunks (~tokens) that arrived while every stream was decoding
    w0, w1 = lastfirst, firstlast
    if w1 > w0:
        frac = sum(sum(1 for t in r[4] if w0 <= t <= w1) / max(len(r[4]), 1) * r[3] for r in res)
        steady = frac / (w1 - w0)
    else:
        steady = float('nan')
    print(f"N={n:3d} out={out} tokens={tot} e2e_agg={tot/(T1-T0):8.1f} tok/s  sum_per_stream={agg_dec:8.1f} tok/s  "
          f"steady_agg={steady:8.1f}  per_stream_med={statistics.median(per):7.1f}  ttft_med={ttft*1000:7.0f} ms  wall={T1-T0:6.1f}s", flush=True)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--n", default="1"); ap.add_argument("--out", type=int, default=512)
    ap.add_argument("--port", type=int, default=8000); ap.add_argument("--model", default=None)
    a = ap.parse_args()
    import urllib.request
    model = a.model or json.load(urllib.request.urlopen(f"http://127.0.0.1:{a.port}/v1/models"))["data"][0]["id"]
    for n in [int(x) for x in a.n.split(",")]:
        asyncio.run(run(n, a.out, a.port, model))
