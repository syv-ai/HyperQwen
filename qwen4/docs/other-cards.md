# On other cards and shared cards

[← Qwen4-35B-A3B: setup](../README.md) · [Results](results.md) · [Long contexts](long-contexts.md) ·
[Serving](serving.md) · [Copies and edits](spec-lookup.md) · [Docker](docker.md) · **Other cards** ·
[Checkpoint](checkpoint.md) · [Stack](stack.md) · [Benchmarks](benchmarks.md) ·
[Tried and rejected](tried-and-rejected.md)

From the PR #499 field reports:

- If other processes hold memory on the card, vLLM's startup check can fail at the default
  `--gpu-memory-utilization` (an RTX 5090 with 1.9 GB in use: 28.84 of the required 28.85 GiB free). Pass a lower
  value; with `--kv-cache-memory` set it only matters for that check.
- At 96 streams about 470 MiB of a 24 GB card stay free. A desktop session or a second process on the card needs a
  lower `SEQS` and `KVM`.
- The first boot builds FlashInfer's sampling module (about 60 s, 3.2 GB of host memory at peak). In a container
  capped at 36 GB a first boot died there once without a traceback; with the module built and a 42 GB cap it was
  clean (RTX 4090 report). Since `LOW_RAM` the launcher reads the model's n-gram table from the disk when less
  than 42 GiB are free, and a first start then peaks at 5.8 GiB of host memory
  ([what it costs](serving.md#the-recipe)).
- FlashInfer compiles that module with the `nvcc` of `CUDA_HOME` or `CUDA_PATH`, else the first one on `PATH`, and
  passes `--compress-mode=size`. An `nvcc` that predates the option (Ubuntu's `nvidia-cuda-toolkit`, CUDA 12.4, in
  the WSL2 report; 12.8 has it) stops the first boot with `nvcc fatal : Unknown option '--compress-mode=size'`.
  When neither variable is set and the `nvcc` on `PATH` lacks the option, `serve.sh` compiles with the CUDA 13
  `nvcc` the torch wheel ships (`site-packages/nvidia/cu13`); the system toolkit still supplies `libcudart` for the
  link. The wheel's directory is not a whole toolkit: pointing `CUDA_HOME` at it on a machine without one fails at
  the link (`cannot find -lcudart`). After a failed build, remove `~/.cache/flashinfer/*/*/cached_ops/sampling`.
- A container image needs the CUDA 13 `libcurand-dev` beside `nvcc` and `cudart-dev`. Without it the first boot
  stops in the same build with `sampling.cuh:21:10: fatal error: curand.h: No such file or directory`: the torch
  wheel's `nvidia/cu13` has neither that header nor `libcudart` for the link. The Docker Desktop report built on
  `nvidia/cuda:13.0.3-base-ubuntu24.04` with `cuda-nvcc-13-0 cuda-cudart-dev-13-0 libcurand-dev-13-0
  build-essential patch`, ran `qwen4/install.sh` at build time and kept `HOME` on a volume for the compiled kernels.
  `qwen4/Dockerfile` is that recipe.
- WSL2: loading the checkpoint from a Windows drive (`/mnt/<drive>`) fills the WSL page cache and starved a 32 GB
  host; `autoMemoryReclaim=dropCache` in `.wslconfig` helped (same report).
- WSL2: `HOST_KV` stopped at its first request with `CUDA error: an illegal memory access was encountered`
  (issue #531). Fixed by `hisparse-host-alloc`: [long contexts](long-contexts.md).
- SM90, SM10x and SM12x: with the int8 GDN state the GDN prefill runs on the Triton kernel, not FlashInfer's
  (gdn-state-int8-prefill). `HQ_GDN_STATE_INT8=0` gives FlashInfer's prefill back, at the bf16 state's capacity.
