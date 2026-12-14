#!/usr/bin/env bash
# Run inside the unmodified Qwen4 image, with an empty writable /out mount.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
pkg=$(python -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("vllm").origin).parent)')
out=${1:-/out}/overlay
(cd "$pkg" && sha256sum --check "$here/base.sha256")
mkdir "$out"
while read -r hash file; do
    install -D -m 644 "$pkg/$file" "$out/$file"
done < "$here/base.sha256"
patch --batch --forward --fuzz=0 -d "$out" -p1 < "$here/overlay.patch"
cp "$here/wsl_stage.py" "$out/v1/hisparse/"
cxx=(g++ -std=c++17 -Wall -Wextra -Werror -O3 -I/usr/local/cuda/include -L/usr/local/cuda/lib64)
"${cxx[@]}" -fPIC -shared "$here/stage.cpp" -lcudart -o "$out/v1/hisparse/stage.so"
testbin=$(mktemp)
trap 'rm -f "$testbin"' EXIT
"${cxx[@]}" "$here/test_stage.cpp" -lcudart -o "$testbin"
"$testbin"
python -B "$here/test_overlay.py" "$out"
echo "Overlay ready at $out. The installed vLLM package was left unchanged."
