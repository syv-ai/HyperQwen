"""Collect W4 calibration Hessians using the server tokenizer and the eager conc recipe.

    HQ_HCOLLECT=/tmp/hess KVM=1000000000 MODE=conc MODEL=/models/q4-sm86-v2 bash qwen4/serve.sh --enforce-eager &
    python qwen4/scripts/w4_calibrate.py /tmp/hess CORPUS_DIR

Use a fresh collector and output directory for each run. Nonempty UTF-8 files are tokenized
individually in path order and packed into consecutive prefills. The reported count covers
corpus tokens submitted before the separate request that triggers the collector's save.
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request
from itertools import islice
from pathlib import Path

# _hcollect skips inputs below 64 rows. serve.sh allows 1024 batched tokens per prefill.
MIN_ROWS = 64
PREFILL_LIMIT = 1024


def request(base, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise SystemExit(f"{path}: HTTP {error.code}: {error.read(4096).decode('utf-8', 'replace')}") from error


def windows(tokens, limit):
    block = list(islice(tokens, limit))
    while block:
        following = list(islice(tokens, limit))
        if 0 < len(following) < MIN_ROWS:
            split = len(block) - (MIN_ROWS - len(following))
            following = block[split:] + following
            block = block[:split]
        if len(block) < MIN_ROWS:
            raise SystemExit("too few tokens to fill a collector prefill of at least 64 rows")
        yield block
        block = following


def calibrate(hdir, corpus):
    base = "http://127.0.0.1:" + os.environ.get("PORT", "8000")
    save, saved = hdir / "save", hdir / "saved"
    active = hdir / "active"

    def has_previous_run():
        markers = ("aborted", "save", "saved", "freeze.tmp")
        return (
            any((hdir / name).exists() for name in markers)
            or any(hdir.glob("*.pt"))
            or any(hdir.glob("rank-*.json"))
        )

    if active.exists() or has_previous_run():
        raise SystemExit("collector directory is already in use or contains a previous run")
    models = request(base, "/v1/models")["data"]
    limit = min(next(m["max_model_len"] for m in models if m["id"] == "qwen4") - 1, PREFILL_LIMIT)
    if limit < MIN_ROWS:
        raise SystemExit("server context is too small for a 64-token prefill and one output token")

    files_used = 0

    def corpus_tokens():
        nonlocal files_used
        for path in sorted(corpus.rglob("*.txt")):
            text = path.read_text(encoding="utf-8")
            if text:
                ids = request(base, "/tokenize", {"model": "qwen4", "prompt": text})["tokens"]
                if ids:
                    files_used += 1
                    yield from ids

    def prefill(ids):
        result = request(base, "/v1/completions", {"model": "qwen4", "prompt": ids, "max_tokens": 1, "temperature": 0})
        if result["usage"]["prompt_tokens"] != len(ids):
            raise SystemExit("server prompt-token count differs from the submitted token IDs")

    count = 0
    armed = False
    try:
        for block in windows(corpus_tokens(), limit):
            if not armed:
                active.touch(exist_ok=False)
                if has_previous_run():
                    active.unlink()
                    raise SystemExit("another calibration finished while the corpus was being tokenized")
                armed = True
            prefill(block)
            count += len(block)
        if count == 0:
            raise SystemExit("empty calibration corpus")
        print("calibration prompt tokens:", count, "from", files_used, "files")
        tmp = hdir / "freeze.tmp"
        tmp.write_text(str(count))
        tmp.replace(save)
        prefill(block[:MIN_ROWS])
        for _ in range(300):
            if saved.exists():
                print("wrote", saved.read_text(), "Hessians to", hdir)
                return
            time.sleep(1)
        raise SystemExit("collector did not acknowledge the save")
    finally:
        if armed:
            if saved.exists():
                active.unlink()
            else:
                active.replace(hdir / "aborted")
            save.unlink(missing_ok=True)


if __name__ == "__main__":
    calibrate(Path(sys.argv[1]), Path(sys.argv[2]))
