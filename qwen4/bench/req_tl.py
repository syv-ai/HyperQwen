"""Timeline of single chat requests (streaming): connect -> first token -> last token -> done."""
import json, os, time, urllib.request, sys
URL = "http://127.0.0.1:" + os.environ.get("PORT", "8000") + "/v1/chat/completions"
P = ["Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May? Explain step by step.",
     "Write an essay about why people love autumn, in flowing paragraphs."]
for rep in range(int(sys.argv[1]) if len(sys.argv) > 1 else 3):
    for p in P:
        b = {"model": "qwen4", "messages": [{"role": "user", "content": p}], "max_tokens": 300, "temperature": 0,
             "stream": True, "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
        t0 = time.time(); first = last = None; n = 0
        with urllib.request.urlopen(urllib.request.Request(URL, json.dumps(b).encode(),
                                                           {"Content-Type": "application/json"})) as r:
            for line in r:
                line = line.strip()
                if not line.startswith(b"data: ") or line == b"data: [DONE]": continue
                d = json.loads(line[6:])
                if d.get("usage"): n = d["usage"]["completion_tokens"]
                if d.get("choices") and d["choices"][0]["delta"].get("content"):
                    now = time.time(); first = first or now; last = now
        t1 = time.time()
        print(f"{p[:20]!r}: ttft {1000*(first-t0):6.0f} ms  decode {n} tok in {last-first:5.2f}s ({(n-1)/(last-first):5.0f} tok/s)  tail {1000*(t1-last):5.0f} ms  total {t1-t0:5.2f}s", flush=True)
