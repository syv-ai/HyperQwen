"""al3.py [N_PROSE (120) [N_CODE (40) [N_DANISH (40)]]]: tokens per verify step on a sample large enough to compare two
drafter configurations to about 1%: greedy answers of MAXT (300) tokens to N_PROSE English prose prompts (topic x
task), N_CODE code prompts in eight languages and N_DANISH Danish prose prompts, one request at a time. The prompts
are fixed by SEED (1). Prints per category the tokens per step with its standard error over prompts, tok/s and ms
per step, from /metrics deltas per request."""
import json, math, os, random, sys, time, urllib.request
URL = "http://127.0.0.1:" + os.environ.get("PORT", "8000")
MAXT = int(os.environ.get("MAXT", "300"))
NP = int(sys.argv[1]) if len(sys.argv) > 1 else 120
NC = int(sys.argv[2]) if len(sys.argv) > 2 else 40
ND = int(sys.argv[3]) if len(sys.argv) > 3 else 40
rnd = random.Random(int(os.environ.get("SEED", "1")))
TOPICS = (
    "how vaccines train the immune system|the history of the bicycle|planning a week of family dinners|"
    "why the sky is blue|saving for retirement in your thirties|how a bill becomes law|the rules of football|"
    "preparing for a job interview|the water cycle|how search engines rank pages|learning to play the guitar|"
    "the causes of the First World War|moving to a new city|how solar panels work|a good morning routine|"
    "the life of Marie Curie|how to brew coffee at home|climate change and agriculture|"
    "public transport in large cities|the plot of a detective novel|how the stock market works|"
    "caring for houseplants|the invention of the printing press|a healthy sleep schedule|"
    "how airplanes stay in the air|starting a small business|the Roman Empire|recycling at home|"
    "how to give feedback to a colleague|the human digestive system|choosing a laptop|"
    "a weekend trip to the mountains|how elections work|the importance of bees|writing a cover letter|"
    "how the internet routes data|raising a bilingual child|the Renaissance|training for a first marathon|"
    "the difference between weather and climate|how banks create money|a recipe for vegetable soup|"
    "the future of electric cars|how to negotiate a salary|volcanoes and earthquakes|the history of jazz|"
    "privacy on social media|how antibiotics work|buying a first home|the theory of evolution|"
    "remote work and productivity|the life cycle of stars|learning a foreign language as an adult|"
    "how a refrigerator works|the Silk Road|managing a small team|ocean currents|the benefits of walking|"
    "how vaccines are approved|a child's first day at school|the Industrial Revolution|"
    "how to read a scientific paper|renewable energy storage|the basics of first aid|the history of chess|"
    "urban gardening|how GPS works|caring for an elderly parent|inflation and interest rates|"
    "a visit to a museum|how memory works in the brain|the Moon landing|reducing food waste|"
    "how to write a good email|the architecture of bridges|artificial intelligence in medicine|the Vikings|"
    "budgeting for a household|how plants make food|customer service for an online shop"
).split("|")
TASKS = [
    "Explain {t} to a curious teenager.",
    "Write a detailed article about {t}.",
    "Give practical step-by-step advice on {t}, as a numbered list with short explanations.",
    "Write a friendly email to a colleague about {t}.",
    "Write a short story in which {t} plays a central role.",
    "List common misconceptions about {t} and correct each one.",
    "Write a dialogue between two friends discussing {t}.",
    "Summarize the key facts about {t} with headings and bullet points.",
    "Write an FAQ with six questions and answers about {t}.",
    "Compare two different views on {t} and give a balanced conclusion.",
    "Write a customer-support style reply to someone who asks about {t}.",
    "Write a blog post with a catchy title about {t}.",
]
CODE_TASKS = (
    "an LRU cache|a command-line to-do list that saves to a file|a tokenizer for arithmetic expressions|"
    "Dijkstra's shortest path|a rate limiter|a binary search tree with insert, delete and search|"
    "a function that parses a CSV line with quoted fields|a simple HTTP client with retries and timeouts|"
    "a matrix type with multiplication and transpose|a word-frequency counter for a text file|"
    "a priority queue|a trie with prefix search|an interval merger|a JSON pretty-printer|"
    "a thread-safe counter|a bank account model with deposits, withdrawals and a transaction log|"
    "unit tests for a string utility module|a retry decorator or wrapper with exponential backoff|"
    "a config file loader with validation|an inventory system with a few classes|"
    "a recursive directory size calculator|a date range iterator|"
    "a simple state machine for an order workflow|a Fibonacci function with memoization and a benchmark|"
    "a function that validates email addresses and phone numbers|"
    "a small REST API handler for a notes resource|a linked list with reverse and cycle detection|"
    "a text-wrapping function|a logger with levels and timestamps|"
    "an event emitter with subscribe and unsubscribe|a binary heap|a temperature conversion tool|"
    "a sudoku validator|a queue backed by two stacks|a function that flattens nested lists or arrays|"
    "a pagination helper|a password strength checker|a prime sieve|a simple bank of unit conversions|"
    "a tic-tac-toe game loop"
).split("|")
CODE_LANGS = ["Python", "JavaScript", "TypeScript", "C++", "Rust", "Go", "Java", "C"]
pairs = rnd.sample([(t, k) for t in TOPICS for k in TASKS], NP + ND)
CATS = {"prose_en": [k.format(t=t) for t, k in pairs[:NP]],
        "code": [f"Implement {CODE_TASKS[i % len(CODE_TASKS)]} in {CODE_LANGS[i % len(CODE_LANGS)]}. "
                 "Write complete, well-commented code." for i in range(NC)],
        "danish": [k.format(t=t) + " Respond only in Danish." for t, k in pairs[NP:]]}


def post(path, body):
    return json.load(urllib.request.urlopen(urllib.request.Request(URL + path, json.dumps(body).encode(),
                                                                   {"Content-Type": "application/json"}), timeout=900))


def metric():
    t = urllib.request.urlopen(URL + "/metrics").read().decode()
    v = {}
    for line in t.splitlines():
        for k in ("spec_decode_num_drafts_total", "spec_decode_num_accepted_tokens_total"):
            if line.startswith("vllm:" + k):
                v[k] = float(line.split()[-1])
    return v["spec_decode_num_drafts_total"], v["spec_decode_num_accepted_tokens_total"]


T = [0, 0.0, 0.0, 0.0]
for cat, ps in CATS.items():
    if not ps:
        continue
    toks = 0; dt = 0.0; D = 0.0; A = 0.0; als = []
    for p in ps:
        b = {"model": "qwen4", "messages": [{"role": "user", "content": p}], "max_tokens": MAXT, "temperature": 0,
             "chat_template_kwargs": {"enable_thinking": False}}
        d0, a0 = metric(); t0 = time.time()
        r = post("/v1/chat/completions", b)
        dt += time.time() - t0; toks += r["usage"]["completion_tokens"]
        d1, a1 = metric()
        D += d1 - d0; A += a1 - a0
        als.append(1 + (a1 - a0) / max(d1 - d0, 1))
    m = sum(als) / len(als)
    se = math.sqrt(sum((x - m) ** 2 for x in als) / max(len(als) - 1, 1) / len(als))
    T[0] += toks; T[1] += dt; T[2] += D; T[3] += A
    print(f"{cat:9s} {len(ps):3d} prompts  AL {1 + A / max(D, 1):.3f} (mean over prompts {m:.3f} +- {se:.3f})  {toks / dt:5.0f} tok/s  "
          f"{dt / max(D, 1) * 1e3:5.2f} ms/step ({toks} tok)", flush=True)
print(f"{'all':9s} AL {1 + T[3] / max(T[2], 1):.3f}  {T[0] / T[1]:5.0f} tok/s  {T[1] / max(T[2], 1) * 1e3:5.2f} ms/step ({T[0]} tok)")
