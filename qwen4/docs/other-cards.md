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

## Two cards on one host

`--tensor-parallel-size 2` at the end of the line splits the model over two cards ([setup](../README.md#two-gpus-on-one-host)).
The startup log then shows `tensor_parallel_size=2`, `Worker_TP0` and `Worker_TP1`. `KVM` is per card.

**Two RTX 5060 Ti 16 GB** (sm_120, 180 W, Docker on Windows with WSL2, issue #556), `MODE=mtp` in `.env`:

    MODE=mtp
    MML=153600
    SEQS=4
    KVM=1600000000
    SERVE_ARGS=--tensor-parallel-size=2 --gpu-memory-utilization=0.85 --enable-prefix-caching
    GPU_COUNT=all

`KVM=1600000000` on each card holds 170,514 tokens. WSL2 takes about 1.3 GiB of each card before vLLM starts, hence
the lower `--gpu-memory-utilization` (with `KVM` set it only matters for vLLM's startup check). QA 65/65; one stream
103 to 107 tok/s on prose, 180 on a short math answer; `demo_capture.py single`: chat 150, code 192, a module
188 and an edit 750 tok/s.

### Two RTX 3060 12 GB cards: Vision with DFlash2

For one image request at a time, prepare the [Vision checkpoint](serving.md#images) and set `MODEL` to it.
Set `DRAFT` if the DFlash2 checkpoint is outside the usual `models/` directory.
This run used tensor parallelism across both cards, managed MoE experts and CPU offload of the Vision weights.
Run this command from the repository root. The final option captures a decode graph for one request.

```sh
MODE=dflash VISION=1 K=7 ADAPT=0 LOOKUP=0 LOW_RAM=1 HQ_MOE_MANAGED=1 \
HQ_LM_SCREEN=0 HQ_DFLASH_SCREEN=0 PYTORCH_ALLOC_CONF=expandable_segments:True \
MML=4096 SEQS=1 KVM=300000000 VISION_IMAGES=1 VISION_MAX_PIXELS=1048576 WARMUP=0 \
bash qwen4/serve.sh --tensor-parallel-size 2 --disable-custom-all-reduce \
  --gpu-memory-utilization 0.96 --cpu-offload-gb 1 --cpu-offload-params visual \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1]}'
```

On two Italian document pages, the same command without the `--compilation-config` override selected
`FULL_AND_PIECEWISE` and gave 56.4 decode tok/s. With the override, decode reached 204.4 tok/s and mean
time per page fell from 20.45 to 5.88 s.
These are warm reads from two fresh engine starts per profile. All four starts returned the same JSON for each
page. The capture size of one was tested at concurrency one. [Measurements and test conditions](https://github.com/syv-ai/HyperQwen/issues/557#issuecomment-7653466577)
