"""copy_bench.py TASK SRC [LINES (220) [RUNS (2)]]: answers that repeat their prompt, the copy-heavy case of a
coding agent (a whole file sent back with an edit) and of quoting. The first LINES lines of SRC go to the model:

    rename:OLD:NEW   to send back with the identifier OLD renamed to NEW (an edit every few lines)
    insert           to send back with one comment line added above a definition in the middle (one edit)
    repeat           to send back as they are
    typehints        to send back with type hints on every function's parameters (an edit per definition)
    proofread        with two letters swapped in every eighth longer word of its prose lines, to send back with
                     the spelling fixed (edits of a token or two in running text)
    quote            to quote one paragraph from the middle word for word and then explain it (a copy, then prose)
    indent           to send back with every line four spaces deeper (an edit at every line's start)
    comment          to send back with `# ` in front of every line (the same, with a token more a line)
    wrap             to send back with `if True:` above a line a third of the way down and the lines from there to
                     two thirds of the way down four spaces deeper (a stretch with an edit at every line's start)
    json:N           SRC is not read: N generated records as a JSON array, to send back with one field changed in
                     the records that meet a condition (an edit every record or two)

One request at a time, greedy (TEMP=0.7 in the environment samples, with seed 1), thinking off, at most MAXT
(4096) tokens of answer. Prints the prompt and answer lengths, tokens per verify step and drafts per step (from
/metrics, so of every request the server ran meanwhile), decode tok/s (the answer's tokens over the time after
its first chunk), time to first token, and how the answer compares with the text the task describes (a rename
by regular expression also renames the word in comments and docstrings, which the model may rightly leave
alone; type hints and a quote are the model's own, so those two say how many lines of the source came back
unchanged)."""
import difflib, json, os, random, re, sys, time, urllib.request
URL = "http://127.0.0.1:" + os.environ.get("PORT", "8000")
task, src_path = sys.argv[1:3]
LINES = int(sys.argv[3]) if len(sys.argv) > 3 else 220
RUNS = int(sys.argv[4]) if len(sys.argv) > 4 else 2
MAXT = int(os.environ.get("MAXT", 4096))
TEMP = float(os.environ.get("TEMP", 0))
exact = True   # the task describes the answer to the letter
if task.startswith("json:"):
    rnd = random.Random(1)
    first = "Anna Bo Carl Dina Emil Freja Gorm Hanne Ivan Jette Karl Lone Mads Nina Otto Pia".split()
    city = "Aarhus Odense Aalborg Esbjerg Randers Kolding Horsens Vejle Roskilde Herning".split()
    tag = "admin editor viewer billing support beta".split()
    rec = [{"id": 1000 + i, "name": rnd.choice(first), "age": rnd.randint(19, 67), "city": rnd.choice(city),
            "active": rnd.random() < 0.8, "tags": rnd.sample(tag, rnd.randint(1, 3))} for i in range(int(task[5:]))]
    src = json.dumps(rec, indent=2) + "\n"
    lang = "json"
else:
    lines = open(src_path, encoding="utf-8").read().split("\n")[:LINES]
    src = "\n".join(lines).rstrip() + "\n"
    lang = "python" if src_path.endswith(".py") else "text"
shown = src    # what the model is sent
tail = f" Reply with the complete file in one ```{lang} block, no explanation."
if task.startswith("rename:"):
    _, old, new = task.split(":")
    want = re.sub(r"\b" + re.escape(old) + r"\b", new, src)
    ask = f"Rename the identifier `{old}` to `{new}` everywhere it is used, and change nothing else."
elif task == "insert":
    body = src.rstrip().split("\n")
    defs = [i for i, line in enumerate(body)
            if line.lstrip().startswith(("def ", "class ")) and body.count(line) == 1]
    at = min(defs or [i for i, line in enumerate(body) if line.strip() and body.count(line) == 1],
             key=lambda i: abs(i - len(body) // 2))  # the definition (or else the line) nearest the middle
    indent = body[at][: len(body[at]) - len(body[at].lstrip())]
    want = "\n".join(body[:at] + [indent + "# TODO: review"] + body[at:]) + "\n"
    ask = (f"Insert the comment line `# TODO: review` directly above the line `{body[at].strip()}`, with "
           "that line's indentation, and change nothing else.")
elif task == "repeat":
    want = src
    ask = "Repeat this file exactly as it is."
elif task == "typehints":
    want, exact = src, False
    ask = ("Add type hints to the parameters and the return value of every function and method, and change "
           "nothing else.")
elif task == "proofread":
    want, out, fence, n = src, [], False, 0
    for line in src.split("\n"):
        fence ^= line.startswith("```")
        if not fence and line[:1].isalpha():   # prose: not a heading, a table row, a list item or code
            def swap(m):
                global n
                n += 1
                w = m.group(0)
                return w[:2] + w[3] + w[2] + w[4:] if n % 8 == 0 and w[2] != w[3] else w
            line = re.sub(r"(?<= )[a-z]{6,}(?=[ ,.;:])", swap, line)   # plain words, not names or paths
        out.append(line)
    shown = "\n".join(out)
    ask = "Fix the spelling mistakes in this text and change nothing else."
elif task == "quote":
    paras = [p for p in src.split("\n\n") if len(p) > 400 and p[:1].isalpha()]
    para = paras[len(paras) // 2]
    want, exact = src, False
    ask = (f"Quote the paragraph that starts with \"{' '.join(para.split()[:6])}\" word for word, and then "
           "explain in three sentences what it says.")
    tail = ""
elif task in ("indent", "comment"):
    front = "    " if task == "indent" else "# "
    want = "\n".join(front + line if line.strip() else line for line in src.rstrip().split("\n")) + "\n"
    ask = ("Indent every line of this file by four more spaces" if task == "indent" else
           "Comment out every line of this file by putting `# ` in front of it") + \
        " (lines that are empty stay empty), and change nothing else."
elif task == "wrap":
    body = src.rstrip().split("\n")
    uniq = [i for i, line in enumerate(body) if line.strip() and body.count(line) == 1]
    a, b = (min(uniq, key=lambda i: abs(i - len(body) * k // 3)) for k in (1, 2))
    indent = body[a][: len(body[a]) - len(body[a].lstrip())]
    want = "\n".join(body[:a] + [indent + "if True:"] + ["    " + line if line.strip() else line for line in body[a:b + 1]]
                     + body[b + 1:]) + "\n"
    ask = (f"Put the line `if True:` directly above the line `{body[a].strip()}`, with that line's indentation, and "
           f"indent every line from that line down to and including the line `{body[b].strip()}` by four more "
           "spaces (lines that are empty stay empty). Change nothing else.")
elif task.startswith("json:"):
    for r in rec:
        r["active"] = r["active"] and r["age"] <= 40
    want = json.dumps(rec, indent=2) + "\n"
    ask = 'Set "active" to false in every record whose "age" is over 40, and change nothing else.'
else:
    sys.exit(__doc__)
prompt = f"Here is a file:\n\n```{lang}\n{shown}```\n\n" + ask + tail


def metric():
    t = urllib.request.urlopen(URL + "/metrics").read().decode()
    v = {"spec_decode_num_drafts_total": 0.0, "spec_decode_num_accepted_tokens_total": 0.0,
         "spec_decode_num_draft_tokens_total": 0.0, "spec_decode_num_verified_tokens_total": None}
    for line in t.splitlines():
        for k in v:
            if line.startswith("vllm:" + k):
                v[k] = float(line.split()[-1])
    if v["spec_decode_num_verified_tokens_total"] is not None:  # the drafts a step verified, where the server counts them
        v["spec_decode_num_draft_tokens_total"] = v["spec_decode_num_verified_tokens_total"]
    return v


def run():
    body = {"model": "qwen4", "messages": [{"role": "user", "content": prompt}], "max_tokens": MAXT, "temperature": TEMP,
            "seed": 1, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    m0 = metric(); t0 = time.time(); t1 = None; text = []; usage = {}
    req = urllib.request.Request(URL + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            d = json.loads(line[6:])
            if d.get("usage"):
                usage = d["usage"]
            for c in d.get("choices", []):
                piece = (c.get("delta") or {}).get("content")
                if piece:
                    if t1 is None:
                        t1 = time.time()
                    text.append(piece)
    t2 = time.time(); m1 = metric()
    out = "".join(text)
    m = re.search(r"```" + lang + r"\n(.*?)```\s*$", out, re.S) or re.search(r"```\w*\n(.*?)```", out, re.S)
    got = (m.group(1) if m else out).rstrip().split("\n")
    w = want.rstrip().split("\n")
    steps = m1["spec_decode_num_drafts_total"] - m0["spec_decode_num_drafts_total"]
    acc = m1["spec_decode_num_accepted_tokens_total"] - m0["spec_decode_num_accepted_tokens_total"]
    drafted = m1["spec_decode_num_draft_tokens_total"] - m0["spec_decode_num_draft_tokens_total"]
    n = usage.get("completion_tokens", 0)
    if got == w:
        same = "as the task describes"
    elif not exact:
        kept = sum(o[2] - o[1] for o in difflib.SequenceMatcher(None, w, got, autojunk=False).get_opcodes() if o[0] == "equal")
        same = f"{kept} of the source's {len(w)} lines came back unchanged"
    else:
        ops = [o for o in difflib.SequenceMatcher(None, w, got, autojunk=False).get_opcodes() if o[0] != "equal"]
        differ = sum(max(o[2] - o[1], o[4] - o[3]) for o in ops)
        o = ops[0]
        same = (f"{differ} of {len(w)} lines differ, the first at line {o[1] + 1}: got "
                f"{got[o[3]][:50] if o[3] < len(got) else '<end>'!r}, want {w[o[1]][:50] if o[1] < len(w) else '<end>'!r}")
    # the first chunk can carry several tokens; the rate is over the whole answer after the first chunk's arrival
    print(f"{task.split(':')[0]} {len(w)} lines: prompt {usage.get('prompt_tokens', 0)} tok, answer {n} tok, "
          f"{1 + acc / max(steps, 1):.2f} tok/step of {drafted / max(steps, 1):.1f} drafted, decode "
          f"{n / max(t2 - t1, 1e-9):6.1f} tok/s, {(t2 - t1) / max(steps, 1) * 1e3:5.2f} ms/step, whole {n / (t2 - t0):6.1f} tok/s, "
          f"first token {(t1 - t0) * 1e3:.0f} ms; {same}", flush=True)


for _ in range(RUNS):
    run()
