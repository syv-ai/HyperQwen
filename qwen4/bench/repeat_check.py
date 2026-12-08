"""Greedy repeatability: the same request, sent alone N times at temperature 0, must return the same tokens and the
same top-5 logprobs at every position. Exit 1 if the runs of any prompt differ.

    python3 qwen4/bench/repeat_check.py [runs (12)] [max_tokens (48)]

Each prompt runs N times with logprobs (full LM head) and N times without (the greedy LM-head screen), and the two
have to give the same answer: a screen that is off can repeat itself perfectly (PR #499, tensor parallelism). The prompts
are 20 to 1300 tokens long: the MoE token sort changes kernel at 33 tokens, the int8 GEMMs at 17 and 65 rows, and a
prompt above 1024 tokens is prefilled in two chunks. On a server with a context of 4096 tokens or more (MML=4096)
a prompt of 2863 tokens is added: past 2048 tokens of context the sparse attention selects 512 of the key
blocks it has, and that selection has to repeat too (qsa-topk-order). OTHER=k sends an unrelated request before
every k-th run. PORT as for serve.sh. Requests that run at the same time are not covered: what a request is
batched with changes the last bits of its logits, and in a step with 17 or more requests moe-share lets the batch
pick between a token's near-equal experts (HQ_MOE_SHARE=0 turns that off).

SAVE=file writes each prompt's result, COMPARE=file checks against an earlier run: two boots that differ only in a
host-side knob (HQ_KV_ALLOC_FAST, HQ_MD_REUSE, WARMUP) must agree to the last digit. A different kernel config,
card or checkpoint legitimately does not.
"""
import json, os, re, sys, urllib.request
N = int(sys.argv[1]) if len(sys.argv) > 1 else 12
T = int(sys.argv[2]) if len(sys.argv) > 2 else 48
OTHER = int(os.environ.get("OTHER", "0"))
SAVE, COMPARE = os.environ.get("SAVE"), os.environ.get("COMPARE")
base = json.load(open(COMPARE)) if COMPARE else None
saved = {}
URL = f"http://127.0.0.1:{os.environ.get('PORT', '8000')}/v1/chat/completions"
with urllib.request.urlopen(URL.replace("chat/completions", "models"), timeout=60) as r:
    MML = json.load(r)["data"][0].get("max_model_len") or 2048
DOC = [f"Section {i}: the {w} subsystem keeps {i * 7 % 13 + 2} queues and reports status code {i * 31 % 97}."
       for i, w in enumerate(("ingest", "routing", "billing", "audit", "cache", "scheduler", "telemetry") * 8)]
ASK = "\n\nUsing only the text above, how many queues does the billing subsystem keep in Section 2? Answer in one sentence."
P = {"short": "Hi",
     "mid": "List three facts about the river Rhine, one sentence each, and then name the country where it rises.",
     "qa": "A train leaves at 15:05 and arrives at 20:55. How many minutes is the trip? Answer with just the number.",
     "story": "Write a short story about a lighthouse keeper who finds a message in a bottle.",
     "long": "\n".join(DOC[:21]) + ASK,
     "two-chunk": "\n".join(DOC) + ASK}
SELECT = 2863  # tokens of the prompt below
if MML >= SELECT + T + 100:
    P["select"] = ("\n".join(s.replace("Section", f"Part {k}, section") for k in range(2) for s in DOC)
                   + ASK.replace("Section 2", "Part 1, section 2"))
else:
    print(f"(no prompt above 2048 tokens: the server's context is {MML}; MML=4096 or more adds one)")
def ask(prompt, max_tokens, logprobs):
    b = {"model": "qwen4", "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": 0,
         "chat_template_kwargs": {"enable_thinking": False}}
    if logprobs:
        b.update(logprobs=True, top_logprobs=5)
    r = json.load(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(b).encode(),
        {"Content-Type": "application/json"}), timeout=600))
    c = r["choices"][0]
    if not logprobs:
        return (c["message"]["content"],), r["usage"]
    return tuple((e["token"], tuple((t["token"], t["logprob"]) for t in e["top_logprobs"]))
                 for e in c["logprobs"]["content"]), r["usage"]
bad = 0
for name, prompt in P.items():
    first = {}
    for logprobs in (True, False):
        runs = []
        for i in range(N):
            if OTHER and i % OTHER == OTHER - 1:
                ask(f"Write one sentence about run number {i} of a noise test, mentioning the weather.", 12, False)
            out, usage = ask(prompt, T, logprobs)
            runs.append(out)
        same = len(set(runs)) == 1
        bad += not same
        line = (f"{'OK  ' if same else 'DIFF'} {name:9s} {usage['prompt_tokens']:4d} prompt tokens, "
                f"{usage['completion_tokens']:3d} generated, {'top-5 logprobs' if logprobs else 'text only     '}: "
                f"{len(set(runs))} distinct of {N} runs")
        if not same and logprobs:
            other = next(r for r in runs if r != runs[0])
            pos = next((p for p, (x, y) in enumerate(zip(runs[0], other)) if x != y), min(len(runs[0]), len(other)))
            line += f"; first difference at position {pos}, {len({tuple(t for t, _ in r) for r in runs})} distinct texts"
        first[logprobs] = runs[0]
        key = f"{name}/{'logprobs' if logprobs else 'text'}"
        saved[key] = json.loads(json.dumps(runs[0]))
        if base is not None:
            if key not in base:
                line += "  (not in the saved run)"
            elif base[key] == saved[key]:
                line += "  (matches the saved run)"
            else:
                bad += 1
                line += "  DIFFERS from the saved run"
        print(line, flush=True)
    # the tokens of the logprobs run, without the end token, against the text of the other run (not compared when
    # a character is split over tokens: its pieces do not print as text)
    full = re.sub(r"(<\|[^|>]*\|>)+$", "", "".join(t for t, _ in first[True]))
    if "\ufffd" not in full and full.strip() != first[False][0].strip():
        bad += 1
        print(f"DIFF {name:9s} the text-only answer is not the answer of the logprobs run: {first[False][0][:60]!r} "
              f"against {full[:60]!r} (text only goes through the LM-head screen where there is one: HQ_LM_SCREEN=0 "
              "tells whether it is the screen)", flush=True)
if SAVE:
    json.dump(saved, open(SAVE, "w"))
print(("PASS: every run of every prompt is identical" + (" and matches the saved run" if base is not None else ""))
      if not bad else f"FAIL: {bad} difference(s) in {3 * len(P)} checks")
sys.exit(1 if bad else 0)
