#!/usr/bin/env bash
# Offline argument and routing checks for the Qwen4 profile.
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/single-user" "$tmp/venv/bin" "$tmp/target model" "$tmp/draft model"
cp "$repo/single-user/start_qwen4.sh" "$tmp/single-user/"
cp "$repo"/{launcher_common,resolve_api_key}.sh "$tmp/"
printf '%s\n' '{"model_type":"qwen4_exp","architectures":["Qwen4ExpForConditionalGeneration"]}' > "$tmp/target model/config.json"
printf 'fake\n' > "$tmp/target model/model.safetensors.index.json"
printf 'fake\n' > "$tmp/draft model/config.json"
printf 'fake\n' > "$tmp/draft model/model.safetensors"
cat > "$tmp/venv/bin/vllm" <<'STUB'
#!/usr/bin/env bash
printf '%s\n' "$@"
STUB
chmod +x "$tmp/venv/bin/vllm"
export QWEN4_MODEL="$tmp/target model" QWEN4_DRAFTER="$tmp/draft model" HOST=127.0.0.1
launch() { bash "$tmp/single-user/start_qwen4.sh" "$@"; }
export SPEC=dflash2  # A Qwen3.8 .env must not select a Qwen4 drafter.
unset QWEN4_SPEC QWEN4_MTP_TOKENS QWEN4_DECODE_GRAPH VISION MAX_LEN VLLM_API_KEY
launch > "$tmp/text"
QWEN4_SPEC=mtp VISION=1 REQ_METRICS=1 launch > "$tmp/mtp"
QWEN4_SPEC=dflash2 launch --seed 42 > "$tmp/dflash"
for mode in off mtp dflash2; do
  QWEN4_DECODE_GRAPH=1 QWEN4_SPEC=$mode QWEN4_MTP_TOKENS=2 launch > "$tmp/graph-$mode"
done
python3 - "$tmp" <<'PY'
import json
import os
import sys
from pathlib import Path

root = Path(sys.argv[1])
def args(name):
    a = (root / name).read_text().splitlines()
    assert a[:2] == ["serve", os.environ["QWEN4_MODEL"]]
    assert a[a.index("--served-model-name") + 1] == "qwen4-35b-a3b"
    assert a[a.index("--tensor-parallel-size") + 1] == "2"
    assert json.loads(a[a.index("--engram-config") + 1]) == {"disk_offload": True}
    return a

text = args("text")
assert "--language-model-only" in text and "--speculative-config" not in text
mtp = args("mtp")
assert "--language-model-only" not in mtp and "--limit-mm-per-prompt" in mtp
assert json.loads(mtp[mtp.index("--speculative-config") + 1])["method"] == "mtp"
assert "--per-request-spec-decode-metrics" in mtp
draft = args("dflash")
spec = json.loads(draft[draft.index("--speculative-config") + 1])
assert spec["method"] == "dflash" and spec["model"] == os.environ["QWEN4_DRAFTER"]
assert draft[-2:] == ["--seed", "42"]
assert json.loads(mtp[mtp.index("--speculative-config") + 1])["num_speculative_tokens"] == 3
for a in (text, mtp, draft):
    assert "--enforce-eager" in a and "--compilation-config" not in a
for mode in ("off", "mtp", "dflash2"):
    a = args("graph-" + mode)
    assert "--enforce-eager" not in a
    cfg = json.loads(a[a.index("--compilation-config") + 1])
    assert cfg == {"mode": 3, "cudagraph_mode": "FULL_DECODE_ONLY", "decode_cudagraph_capture_request_sizes": [1]}
    if mode == "mtp":
        assert json.loads(a[a.index("--speculative-config") + 1])["num_speculative_tokens"] == 2
PY
if QWEN4_DECODE_GRAPH=2 launch || QWEN4_SPEC=mtp QWEN4_MTP_TOKENS=0 launch; then
  echo "Invalid graph or MTP setting unexpectedly started" >&2
  exit 1
fi
if VISION=2 launch || QWEN4_SPEC=other launch || QWEN4_MODEL="$tmp/missing" launch || QWEN4_DRAFTER="$tmp/missing" QWEN4_SPEC=dflash2 launch; then
  echo "Invalid profile unexpectedly started" >&2
  exit 1
fi
printf '%s\n' '{"model_type":"qwen3_5"}' > "$tmp/target model/config.json"
if launch; then
  echo "Wrong model family unexpectedly started" >&2
  exit 1
fi
echo "Qwen4 profile checks passed"
