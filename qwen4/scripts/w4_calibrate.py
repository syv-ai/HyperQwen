"""Send a calibration corpus through a server started with HQ_HCOLLECT=<dir> and --enforce-eager (prefill only), then
make the collector write the accumulated input Hessians to <dir>.

    HQ_HCOLLECT=/tmp/hess KVM=1000000000 MODE=conc MODEL=/models/q4-sm86-v2 bash qwen4/serve.sh --enforce-eager &
    python qwen4/scripts/w4_calibrate.py /tmp/hess CORPUS_DIR      # CORPUS_DIR/**/*.txt, ~150k+ tokens

Each file is cut to 6000 characters (the conc server's context is 2048 tokens)."""
import glob, json, os, sys, time, urllib.request

hdir, corpus = sys.argv[1], sys.argv[2]
port = os.environ.get("PORT", "8000")
url = f"http://127.0.0.1:{port}/v1/completions"


def prefill(text):
    b = {"model": "qwen4", "prompt": text, "max_tokens": 1, "temperature": 0}
    r = urllib.request.urlopen(urllib.request.Request(url, json.dumps(b).encode(), {"Content-Type": "application/json"}),
                               timeout=600)
    return json.load(r)["usage"]["prompt_tokens"]


files = sorted(glob.glob(os.path.join(corpus, "**", "*.txt"), recursive=True))
n = 0
for f in files:
    t = open(f, errors="ignore").read()[:6000]
    if len(t) < 800:
        continue
    try:
        n += prefill(t)
    except Exception as e:  # too long for the context, etc.
        print("skip", f, str(e)[:80])
print("calibration prompt tokens:", n, "from", len(files), "files")
open(os.path.join(hdir, "save"), "w").write("1")
prefill(open(files[0], errors="ignore").read()[:3000])  # the collector saves on its next call
for _ in range(300):
    if os.path.exists(os.path.join(hdir, "saved")):
        print("wrote", open(os.path.join(hdir, "saved")).read(), "Hessians to", hdir)
        break
    time.sleep(1)
else:
    sys.exit("the collector did not save; is the server running with HQ_HCOLLECT and --enforce-eager?")
