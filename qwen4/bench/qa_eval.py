"""Tiny greedy short-answer check (non-thinking). Prints accuracy; same questions for every variant.
SHOW=1 also prints each miss (question, expected, reply). CONC=n asks n questions at a time (default 1): what
the batch-dependent paths answer (moe-share moves experts in steps with 17 or more requests). PORT as for
serve.sh."""
import json, os, urllib.request, re, random
from concurrent.futures import ThreadPoolExecutor
random.seed(7)
Q = []
for _ in range(25):
    h1, m1 = random.randint(6, 15), random.choice([5, 10, 20, 35, 40, 55]); dh, dm = random.randint(1, 5), random.choice([15, 25, 45, 50])
    t2 = h1 * 60 + m1 + dh * 60 + dm
    Q.append((f"A train leaves at {h1:02d}:{m1:02d} and arrives at {t2//60:02d}:{t2%60:02d}. How many minutes is the trip? Answer with just the number.", str(dh * 60 + dm)))
for _ in range(25):
    a, b = random.randint(12, 99), random.randint(12, 99)
    Q.append((f"What is {a}*{b}? Answer with just the number.", str(a * b)))
for _ in range(15):
    n = random.randint(3, 9); w = random.choice(["apples", "books", "coins"]); g = random.randint(2, 6)
    Q.append((f"Anna has {n*g} {w} and shares them equally among {g} friends. How many does each friend get? Answer with just the number.", str(n)))
URL = f"http://127.0.0.1:{os.environ.get('PORT', '8000')}/v1/chat/completions"


def ask(qa):
    q, a = qa
    b = {"model": "qwen4", "messages": [{"role": "user", "content": q}], "max_tokens": 40, "temperature": 0,
         "chat_template_kwargs": {"enable_thinking": False}}
    r = json.load(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(b).encode(),
        {"Content-Type": "application/json"}), timeout=600))
    out = r["choices"][0]["message"]["content"].replace(",", "")
    nums = re.findall(r"-?\d+", out)
    return bool(nums) and nums[-1] == a, out


CONC = int(os.environ.get("CONC", "1"))
with ThreadPoolExecutor(CONC) as ex:
    res = list(ex.map(ask, Q))
ok = sum(hit for hit, _ in res)
if os.environ.get("SHOW") == "1":
    for (q, a), (hit, out) in zip(Q, res):
        if not hit:
            print(f"miss: {q!r} expected {a} got {out!r}")
print(f"QA accuracy {ok}/{len(Q)}" + (f" ({CONC} at a time)" if CONC > 1 else ""))
