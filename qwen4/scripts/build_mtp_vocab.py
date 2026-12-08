"""Build the pruned MTP draft vocabulary (HQ_MTP_VOCAB): the N most frequent token ids over an English prose sample,
Python source and a small multilingual/chat calibration set, plus every special and added token.

qwen4/data/mtp_vocab64k.pt was made this way (N=65536, 65562 ids with the specials) from wikitext-103 (150 MB of
text), 60 MB of Python from a vLLM venv and the calibration set weighted x20; it covers 99.6% of tokens of
held-out prose. The Python sample depends on the venv, so a rebuild matches it closely, not bit for bit.

    python build_mtp_vocab.py MODEL_DIR --wiki 'wikitext-103-raw-v1/*.parquet' --code-dir VENV/lib/python3.12/site-packages \
        [--calib DIR] [--n 65536] [--out mtp_vocab64k.pt]"""
import argparse, collections, glob, os, random
import torch
from transformers import AutoTokenizer
ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("--wiki", required=True); ap.add_argument("--code-dir", required=True)
ap.add_argument("--calib", default=""); ap.add_argument("--n", type=int, default=65536)
ap.add_argument("--out", default="mtp_vocab64k.pt")
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
cnt = collections.Counter()
def add(text, w=1):
    for i in range(0, len(text), 1_000_000):
        ids = tok(text[i:i + 1_000_000], add_special_tokens=False)["input_ids"]
        if w == 1:
            cnt.update(ids)
        else:
            for t in ids:
                cnt[t] += w
import pyarrow.parquet as pq
txt = []
for f in sorted(glob.glob(a.wiki)):
    txt += pq.read_table(f).column("text").to_pylist()
random.seed(0); random.shuffle(txt)
add("".join(txt)[:150_000_000]); print("wiki", len(cnt), flush=True)
files = glob.glob(os.path.join(a.code_dir, "**/*.py"), recursive=True); random.shuffle(files)
code, n = [], 0
for f in files:
    t = open(f, errors="ignore").read(); code.append(t); n += len(t)
    if n > 60_000_000:
        break
add("".join(code)); print("code", len(cnt), flush=True)
if a.calib:
    for f in glob.glob(os.path.join(a.calib, "**/*"), recursive=True):
        if os.path.isfile(f):
            add(open(f, errors="ignore").read(), 20)
    print("calib", len(cnt), flush=True)
special = set(tok.all_special_ids) | set(tok.added_tokens_decoder.keys())
ids = sorted({i for i, _ in cnt.most_common(a.n)} | {i for i in special if i < len(tok)})
torch.save(torch.tensor(ids, dtype=torch.int64), a.out)
print(f"wrote {a.out}: {len(ids)} ids")
