"""add_vision.py CHECKPOINT [OUT]: the vision tower for VISION=1, without converting the checkpoint again.

The published checkpoint (syvai/Qwen4-35B-A3B-HyperQwen) is text-only: it has the tower's configuration and the
image processor's files, not its weights. This downloads only the tower, 0.9 GB of bf16 tensors that lie in one
byte range of one shard of the NVFP4 release (vision_manifest.json next to this script names the revision, the
range, its sha256 and every tensor in it), checks them, and writes OUT (default: CHECKPOINT-vision):
vision.safetensors, an index that names its tensors, and every other file of CHECKPOINT as a hard link (a symlink
where OUT is on another file system), so OUT takes 0.9 GB of disk. CHECKPOINT is not changed. OUT is what
`convert_q4.py --vision keep` writes; serve it with MODEL=OUT VISION=1.

  python qwen4/scripts/add_vision.py models/Qwen4-35B-A3B-HyperQwen
  docker compose run --rm qwen4 venv/bin/python qwen4/scripts/add_vision.py /models/Qwen4-35B-A3B-HyperQwen

RAW=<file> takes the range's bytes from a file instead of the Hub (they are checked the same way).
"""
import hashlib
import json
import math
import os
import sys
import tempfile
import time
import urllib.request

MANIFEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vision_manifest.json")
INDEX = "model.safetensors.index.json"


def load(path, mode="r"):
    with open(path, mode) as f:
        return json.load(f) if mode == "r" else f.read()


def fetch(man, dest):
    """The manifest's byte range of the release's shard, from the Hub into dest; returns its bytes."""
    url = f"https://huggingface.co/{man['repo']}/resolve/{man['revision']}/{man['file']}"
    size = man["last"] - man["first"] + 1
    headers = {"Range": f"bytes={man['first']}-{man['last']}", "User-Agent": "hyperqwen-add-vision"}
    if os.environ.get("HF_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['HF_TOKEN']}"
    print(f"[add_vision] {size / 1e9:.2f} GB from {man['repo']}@{man['revision'][:8]} {man['file']}", flush=True)
    t0, got = time.time(), 0
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r, \
            open(dest, "wb") as f:
        if r.status != 206:
            sys.exit(f"[add_vision] the Hub answered {r.status}, not with the byte range: stopped")
        while chunk := r.read(1 << 22):
            f.write(chunk)
            got += len(chunk)
            if got > size:
                sys.exit("[add_vision] the Hub sent more than the byte range: stopped")
    print(f"[add_vision] {got / 1e9:.2f} GB in {time.time() - t0:.0f} s", flush=True)
    return load(dest, "rb")


def tower(man, raw):
    """The tower's tensors from the range's bytes, checked against the manifest."""
    import torch

    size = man["last"] - man["first"] + 1
    if len(raw) != size:
        sys.exit(f"[add_vision] {len(raw)} bytes, the manifest's range has {size}")
    digest = hashlib.sha256(raw).hexdigest()
    if digest != man["sha256"]:
        sys.exit(f"[add_vision] sha256 {digest[:16]}..., the manifest's is {man['sha256'][:16]}...: stopped")
    buf = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16)
    vision, covered = {}, 0
    for name, t in man["tensors"].items():
        n = math.prod(t["shape"])
        assert name.startswith("model.visual.") and t["dtype"] == "BF16", (name, t["dtype"])
        assert t["end"] - t["start"] == 2 * n and t["start"] % 2 == 0, name
        x = buf[t["start"] // 2: t["end"] // 2].reshape(t["shape"])
        assert bool(torch.isfinite(x.float()).all()), f"{name}: not finite"
        vision[name] = x
        covered += 2 * n
    assert covered == size, f"the tensors cover {covered} of {size} bytes"
    return vision


def place(src, dst):
    """dst as a hard link to src, or a symlink where that cannot be."""
    try:
        os.link(src, dst)
    except OSError:
        os.symlink(src, dst)


def write(ckpt, out, vision):
    """OUT: the checkpoint's files linked, the tower and the index that names it. Returns the files linked."""
    from safetensors.torch import save_file

    index = load(os.path.join(ckpt, INDEX))
    os.makedirs(out)
    target = os.path.realpath(out)
    linked = 0
    for root, dirs, files in os.walk(ckpt):
        rel = os.path.relpath(root, ckpt)
        # Skip .cache/huggingface and our own output when OUT is under CHECKPOINT.
        dirs[:] = [d for d in dirs if not d.startswith(".") and os.path.realpath(os.path.join(root, d)) != target]
        os.makedirs(os.path.join(out, rel), exist_ok=True)
        for f in files:
            if rel == "." and (f == INDEX or f.startswith(".")):
                continue
            place(os.path.realpath(os.path.join(root, f)), os.path.join(out, rel, f))
            linked += 1
    save_file(vision, os.path.join(out, "vision.safetensors"), metadata={"format": "pt"})
    for name in vision:
        index["weight_map"][name] = "vision.safetensors"
    with open(os.path.join(out, INDEX), "w") as f:
        json.dump(index, f, indent=2)
    return linked


def main(argv):
    if len(argv) not in (1, 2) or argv[0].startswith("-"):
        sys.exit(__doc__)
    ckpt = argv[0].rstrip("/")
    out = argv[1].rstrip("/") if len(argv) == 2 else ckpt + "-vision"
    man = load(MANIFEST)
    if not os.path.isfile(os.path.join(ckpt, INDEX)):
        sys.exit(f"[add_vision] {ckpt}: no {INDEX}: not a checkpoint directory")
    wmap = load(os.path.join(ckpt, INDEX))["weight_map"]
    if any(k.startswith("model.visual.") for k in wmap):
        sys.exit(f"[add_vision] {ckpt} has a vision tower already: serve it with VISION=1 as it is")
    cfg = load(os.path.join(ckpt, "config.json"))
    missing = [f for f in ("preprocessor_config.json", "processor_config.json") if not os.path.exists(f"{ckpt}/{f}")]
    if "vision_config" not in cfg or missing:
        sys.exit(f"[add_vision] {ckpt} lacks what the tower needs besides its weights "
                 f"(vision_config in config.json: {'vision_config' in cfg}; missing: {missing})")
    if os.path.exists(out):
        sys.exit(f"[add_vision] {out} exists: give another OUT, or move it aside")
    if os.environ.get("RAW"):
        raw = load(os.environ["RAW"], "rb")
    else:
        parent = os.path.dirname(os.path.abspath(out))
        os.makedirs(parent, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent) as tmp:
            raw = fetch(man, os.path.join(tmp, "vision.download"))
    vision = tower(man, raw)
    del raw
    linked = write(ckpt, out, vision)
    gib = sum(x.numel() for x in vision.values()) * 2 / 2**30
    print(f"[add_vision] {out}: {len(vision)} tensors of the tower ({gib:.2f} GiB) in vision.safetensors, "
          f"{linked} files of {ckpt} linked. Serve it with MODEL={out} VISION=1")


if __name__ == "__main__":
    main(sys.argv[1:])
