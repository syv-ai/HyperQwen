# Experimental WSL2 staging for HiSparse

Use this only to investigate a failed full-size `cudaHostAlloc` on WSL2. If the [standard host tier](../../docs/long-contexts.md) works, keep using it. This experiment targets the Qwen4 image below on a single NVIDIA GPU with one worker and a private HiSparse pool. It is outside the default patch series.

On one Windows 10 / WSL2 RTX 3090 machine, a 6 GiB mapped allocation failed with CUDA error 2 despite over 30 GiB free in Windows. The third of three 512 MiB allocations also failed. The guest reported `establish_gpadl` error -122. More guest RAM alone did not resolve it. This observation does not establish a general limit for WSL2.

## What changes

The KV backing is a page-aligned CPU tensor. GPU kernels read mapped windows instead of dereferencing that tensor. Each window holds 16,384 rows plus two int32 arrays. Windows are reused by stream and row width, with a combined ceiling of 680 MiB per process. Other CUDA allocations still consume memory.

For each miss batch the stream copies indices and counts or masks to a mapped window. A host callback gathers selected rows. The original plan or compact kernel then reads the window. The callback makes no CUDA calls. The job descriptors and buffers live until process exit so CUDA graph replay retains valid addresses. Block transfers use explicit copies with pool range checks. Pageable transfers may synchronize, and CPU gathering can slow long prompts.

The optional `HQ_WSL_RESIDENT_GRAPH=1` records a second graph only for descriptors that captured compact fetches. It skips those fetches only after an explicit positive `all_context_pages_resident` signal for the current step. Unknown or mixed residency and missing descriptors use the full graph. This option can consume extra VRAM outside the capture estimate. Leave it off while testing the staging path.

## Build and check without a GPU

From the repository root in WSL, with Docker available and the pinned image already cached, run

```bash
image=ghcr.io/syv-ai/hyperqwen-qwen4@sha256:e67f689b904fe730b16a98494c937b72ae4955b19809f0262994509ed923f9d7
exp="$PWD/qwen4/experimental/wsl_hisparse"
out=$(mktemp -d)
docker run --rm --network none --pull=never --entrypoint bash \
  -v "$exp:/exp:ro" -v "$out:/out" "$image" /exp/prepare.sh
```

This checks the five input hashes, patches copies, builds the native helper, runs the CPU gather and bounds tests, compiles the overlay Python files and runs the Python unit tests. It requires a new output directory. For another image review the host reads, cache layout, graph runner and worker contracts before changing the hashes.

## GPU smoke test

Use an idle GPU. In the same Bash session, build the per-file mounts and run the synthetic test. Adjust device passthrough for the local Docker setup. The example uses WSL's dxg device.

```bash
pkg=/app/venv/lib/python3.12/site-packages/vllm
mounts=()
while read -r file; do
  mounts+=(-v "$out/overlay/$file:$pkg/$file:ro")
done < <(cd "$out/overlay" && find . -type f -printf '%P\n')
docker run --rm --network none --pull=never --device=/dev/dxg \
  -v /usr/lib/wsl:/usr/lib/wsl:ro -v "$exp:/exp:ro" \
  "${mounts[@]}" --entrypoint bash "$image" -c \
  'export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH; exec python -B /exp/validate.py'
```

The smoke test addresses rows near the end of a 6 GiB host pool, exercises eager and replayed compact fetches, crosses a window boundary during prefill and checks a transfer round trip. It cannot establish end-to-end generation parity.

For an isolated serving trial add `"${mounts[@]}"` before the image in an existing working Qwen4 launch with `HOST_KV=6`, one GPU and the standard WSL mapped allocator selected. Keep the same weights, KV precision and sampling. Start a new process for each run. To revert, start the unmodified image without the mounts or experimental environment variable.

## Validation still needed

A prototype ran four streams on a 24 GiB RTX 3090 with 48 GiB host RAM, 32 GiB available to WSL and a 6 GiB host pool. It completed a 65,614-token retrieval request and four 32,880-token retrieval and arithmetic requests. The configured 524,288-token limit was not filled. The published overlay replaces prototype runtime hooks with explicit call sites. Its CPU tests do not verify GPU execution.

Before adopting this, compare against normal mapped storage at a pool size that fits both. Test alternating all-resident and spilled steps, replay after eviction, prefix hits, mixed lengths, concurrent requests and real long prompts. Compare greedy output, log probabilities, tool calls and executable tasks. Measure peak mapped memory, VRAM headroom, prefill, first token, decode per request and aggregate rate separately. Multi-GPU, shared pools, hot reload and sustained operation at full depth remain unvalidated.
