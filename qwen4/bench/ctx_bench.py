"""ctx_bench.py N PROMPT [OUT (512) [D (150) [WARM (30)]]] DIR...: closed-loop load with prompts of a given length.

N requests in flight for D seconds (each replaced as it finishes), every one with its own PROMPT tokens of text
from the directories and an answer of OUT/2 to 3*OUT/2 tokens, so that the streams do not arrive together.
sustain2.py is the same loop with one-line prompts. Over the window after the first WARM seconds it prints the
output tokens per second, the prompt tokens per second (of the requests whose answers began in the window), the
requests per minute, the time to the first token, the fullest the KV cache was, and the server's preemptions.
POOL=file keeps the tokenized texts between runs."""
import asyncio, glob, json, os, random, re, sys, time, urllib.request

import aiohttp

N, P = int(sys.argv[1]), int(sys.argv[2])
nums = [a for a in sys.argv[3:] if re.fullmatch(r"[0-9.]+", a)]
DIRS = [a for a in sys.argv[3:] if not re.fullmatch(r"[0-9.]+", a)]
OUT = int(nums[0]) if nums else 512
D = float(nums[1]) if len(nums) > 1 else 150.0
WARM = float(nums[2]) if len(nums) > 2 else 30.0
B = "http://127.0.0.1:" + os.environ.get("PORT", "8000")
POOL = os.environ.get("POOL")
if D <= WARM or not DIRS:
    sys.exit(__doc__)
rng = random.Random(N * 1000003 + P)


def post(path, body):
    req = urllib.request.Request(B + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))


def metric(name):
    t = urllib.request.urlopen(B + "/metrics", timeout=30).read().decode()
    m = re.search(rf"^vllm:{name}(?:\{{[^}}]*\}})? ([0-9.e+-]+)", t, re.M)
    return float(m.group(1)) if m else None


need = max(300_000, 2 * P)
ids = []
if POOL and os.path.exists(POOL):
    ids = json.load(open(POOL))
if len(ids) < need:
    ids = []
    for d in DIRS:
        for p in sorted(glob.glob(d + "/**", recursive=True)):
            if os.path.isfile(p) and os.path.getsize(p) <= 4_000_000 and len(ids) < need:
                ids += post("/tokenize", {"model": "qwen4", "prompt": open(p, errors="ignore").read()})["tokens"]
    if len(ids) < 2 * P:
        sys.exit(f"the directories hold {len(ids)} tokens, {2 * P} needed")
    if POOL:
        json.dump(ids, open(POOL, "w"))
texts = []
for _ in range(max(2 * N, 24)):
    at = rng.randrange(0, len(ids) - P)
    texts.append(post("/detokenize", {"model": "qwen4", "tokens": ids[at : at + P]})["prompt"])

stamps, done, errors, usage = [], [], [], []


async def worker(s, wid, t_end):
    k = 0
    while time.time() < t_end:
        k += 1
        content = (f"Request {wid}-{k}. Write a detailed summary of the following text, part by part.\n\n"
                   + texts[(wid * 2 + k) % len(texts)])
        b = {"model": "qwen4", "messages": [{"role": "user", "content": content}],
             "max_tokens": rng.randint(OUT // 2, OUT * 3 // 2), "temperature": 0.7, "top_p": 0.8, "top_k": 20,
             "stream": True, "ignore_eos": True, "chat_template_kwargs": {"enable_thinking": False},
             "stream_options": {"include_usage": True, "continuous_usage_stats": True}}
        prev = ptok = 0
        sent = time.time()
        first = None
        async with s.post(B + "/v1/chat/completions", json=b) as r:
            if r.status != 200:
                errors.append(f"{r.status} {(await r.text())[:160]}")
                await asyncio.sleep(1)
                continue
            async for line in r.content:
                if line.startswith(b"data: {"):
                    u = json.loads(line[6:]).get("usage")
                    if u and u.get("completion_tokens") is not None:
                        c, ptok = u["completion_tokens"], u.get("prompt_tokens", ptok)
                        if prev == 0 and c > 0:
                            first = time.time()
                        stamps.extend([time.time()] * (c - prev))
                        prev = c
        done.append((sent, first, ptok))


async def watch(t_end):
    while time.time() < t_end:
        await asyncio.sleep(3)
        try:
            v = await asyncio.to_thread(metric, "kv_cache_usage_perc")
        except OSError:
            v = None
        if v is not None:
            usage.append((time.time(), v))


async def main():
    pre = metric("num_preemptions_total") or 0.0
    t0 = time.time()
    t_end = t0 + D
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0),
                                     timeout=aiohttp.ClientTimeout(total=3600)) as s:
        await asyncio.gather(watch(t_end), *[worker(s, i, t_end) for i in range(N)])
    w0, w1 = t0 + WARM, t_end
    span = w1 - w0
    began = [(sent, first, ptok) for sent, first, ptok in done if first is not None and w0 <= first <= w1]
    tt = sorted(first - sent for sent, first, _ in began if sent >= w0)
    ptoks = [ptok for _, _, ptok in began]
    full = max((v for t, v in usage if t >= w0), default=None)
    print(f"N={N} prompt {sum(ptoks) / max(len(ptoks), 1):.0f} tok: {sum(w0 <= t <= w1 for t in stamps) / span:.1f} output "
          f"tok/s, {sum(ptoks) / span:.0f} prompt tok/s, {len(began) / span * 60:.0f} requests/min over a {span:.0f} s "
          f"window; TTFT p50 {tt[len(tt) // 2] if tt else 0:.2f} s p90 {tt[len(tt) * 9 // 10] if tt else 0:.2f} s; KV cache "
          f"at most {'?' if full is None else f'{full * 100:.0f}%'} full; preemptions "
          f"{(metric('num_preemptions_total') or 0.0) - pre:.0f}; errors {len(errors)}{': ' + errors[0] if errors else ''}")


asyncio.run(main())
