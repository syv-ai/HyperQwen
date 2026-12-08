# Docker, and WSL2

## Qwen4 on two Ampere GPUs

The optional `qwen4` service serves `qwen4-35b-a3b`. This vLLM 0.34.0
profile uses the **Qwen4Exp** configuration in the
[palmfuture GPTQ INT4 checkpoint](https://huggingface.co/palmfuture/Qwen4-35B-A3B-GPTQ-Int4).
The official checkpoint uses the newer `qwen4_moe` configuration. Put the
weights on a local SSD. About 41 GB of the 66 GB checkpoint is the BF16
n-gram embedding table, which vLLM reads from disk during inference.

```bash
hf download palmfuture/Qwen4-35B-A3B-GPTQ-Int4 \
  --revision 47e73e1e30f5aaabe474689a6fe64eb87372781a \
  --local-dir "${MODELS_DIR:-./models}/Qwen4-35B-A3B-GPTQ-Int4"
GPU_COUNT=2 docker compose --profile qwen4 up -d qwen4
```

Give this service its own port if another server is running. Set `QWEN4_SPEC=off`
for ordinary decoding, `QWEN4_SPEC=mtp` for the native draft head, or `QWEN4_SPEC=dflash2`
for the [Qwen4 W4A16 drafter](https://huggingface.co/quant-mind/Qwen4-35B-A3B-DFlash2-W4A16).
For DFlash2, download revision `87659fe708be0abc9ac83b164f6ffe4a5639025a`
into `Qwen4-35B-A3B-DFlash2-W4A16` next to the target, as above. Review
the drafter's license note before redistributing its weights.
Place `QWEN4_SPEC`, `VISION`, `PORT` and `VLLM_API_KEY` in the Compose
`.env` file. The default serves text at 4096 tokens. `VISION=1` accepts
one image per request and defaults to 16384 tokens. Both modes use TP2
and one concurrent request. `MAX_LEN` overrides the context budget.

The Qwen4 launcher defaults to eager execution. Set `QWEN4_DECODE_GRAPH=1`
in the same `.env` file to capture decode CUDA graphs for one request.
The first start includes compilation and graph capture. With
`QWEN4_SPEC=mtp`, `QWEN4_MTP_TOKENS` selects 2 or 3 draft tokens (default 3).

### SM86-Fast with DFlash2 and Vision

The separate `qwen4-sm86-fast` service loads the SM86-Fast GPTQ checkpoint
with its quantized output head, the W4A16 DFlash2 drafter (7 tokens), TP2
and decode CUDA graphs. Use a fresh checkout and a local SSD. The optional
image pins the HyperQwen base by digest and verifies the SHA-256 of the
checkpoint author's head-loader patch during the build. The model weights
are downloaded separately. Review both model cards for provenance and license
terms. [Target](https://huggingface.co/quant-mind/Qwen4-35B-A3B-SM86-Fast/tree/0864e16f4bd65f5be0978c98f89f0bee08137732)
· [Drafter](https://huggingface.co/quant-mind/Qwen4-35B-A3B-DFlash2-W4A16/tree/87659fe708be0abc9ac83b164f6ffe4a5639025a)

```bash
hf download quant-mind/Qwen4-35B-A3B-SM86-Fast \
  --revision 0864e16f4bd65f5be0978c98f89f0bee08137732 \
  --local-dir "${MODELS_DIR:-./models}/Qwen4-35B-A3B-SM86-Fast"
hf download quant-mind/Qwen4-35B-A3B-DFlash2-W4A16 \
  --revision 87659fe708be0abc9ac83b164f6ffe4a5639025a \
  --local-dir "${MODELS_DIR:-./models}/Qwen4-35B-A3B-DFlash2-W4A16"
GPU_COUNT=2 docker compose build qwen4-sm86-fast
GPU_COUNT=2 docker compose up -d --no-build qwen4-sm86-fast
```

Use the Compose `.env` for the port and API key as above. Explicit values for
`VISION`, `QWEN4_MODEL`, `QWEN4_SPEC` and `QWEN4_DECODE_GRAPH` override the
image defaults. The default context is 16384 tokens, with one image and one
concurrent request. Client-side resizing changes prefill time and the detail
available to the model. Report the input resolution and distinguish decode
throughput from output tokens divided by the full request duration.

> **WSL2 + RTX 3090 checklist** — full path: [quickstart.md](quickstart.md).
> 1. `cp .env.example .env` and `make keygen` (never commit `.env`).
> 2. Keep `VLLM_WSL2_ENABLE_PIN_MEMORY=1` or the V2 runner aborts on UVA.
> 3. First boot takes 2–15 min after the ~20 GB model download (`prepare-1 Waiting` until it is done; `docker compose logs -f prepare`); follow the server with `make logs`.
> 4. Boot OOM? Fall back to `GPU_UTIL=0.93` in `.env`.
> 5. Exit 137 in prepare? Raise WSL memory (`memory=20GB`, `swap=8GB`), then `wsl --shutdown`.
> 6. Verify with `make doctor`. Stuck? See [gotchas.md](gotchas.md).


The container image (same stack, frozen) and an independent WSL2 reproduction with its memory caveats.
This page is about the Qwen3.8-27B image. The Qwen4 track needs a newer vLLM and has an image and a compose file
of its own (`qwen4/Dockerfile`, `qwen4/docker-compose.yml`): [Qwen4 quick start](../qwen4/README.md#quick-start).

[← back to the main README](../README.md)

The container image is the same stack, frozen: Python 3.12 venv, vLLM 0.34.0 pinned
(torch 2.14 / cu130 / Triton 3.8.0), every compatible patch in `patches/` applied
(`dflash2-backport.patch` is retired because DFlash2 is native since v0.28.0), and
`verify.sh --install` run at build time, KVarN preinstalled (its 0.31 port is
described in [vllm-0.31.md](vllm-0.31.md)), and the pth-flash-attn op library built
for sm80/86/89 (`pthfa/`, selected by `PTH_FA=1`, which is the default on `SPEC=mtp CTX=long` and `SPEC=dflash2 CTX=long` on a compute capability 8.6 GPU). Host prerequisites:
an NVIDIA driver that speaks CUDA 13 (≥ 580), Docker with the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
configured as a runtime. The 250 W power limit is a host setting
(`sudo nvidia-smi -pl 250`), the container cannot set it.

```bash
git clone https://github.com/syv-ai/HyperQwen && cd HyperQwen
cp .env.example .env                              # all knobs live in .env (gitignored)
# PowerShell: Copy-Item .env.example .env
echo "VLLM_API_KEY=$(openssl rand -hex 24)" >> .env   # skip only if the port stays on this machine (compose publishes on 127.0.0.1; add BIND=0.0.0.0 to serve other machines)
docker compose --profile single up -d               # or --profile batch
docker compose logs -f single
```

The example enables the repo's recommended single-user DFlash2 profile. On
Docker Desktop with WSL2, leave `VLLM_WSL2_ENABLE_PIN_MEMORY=1` enabled; it is
required by the V2 runner before model loading begins. The detailed failure
signature and other WSL2 workarounds are below.

**The image is prebuilt**: every push to `main` builds and pushes
`ghcr.io/syv-ai/hyperqwen:latest` (plus an immutable `sha-<7>` tag
per commit) from CI, with the Dockerfile's own patch application and
`verify.sh --install` as the gate — a patch that stops applying fails the
build and nothing is pushed. The first `up` pulls it (~9.5 GB,
`pull_policy: missing`); to pin a known
build, set `image: ghcr.io/syv-ai/hyperqwen:sha-<7>` in a compose
override. Building locally instead still works — `docker compose build` (or
`up --build`) produces the identical image (~20 minutes) — and the `prepare` service downloads
the model into `./models` and runs the same requantization scripts as above
(CPU only, idempotent, ~20 GB + a few minutes; `FAST_VARIANT=0` in `.env`
skips the ~1 GB fast-variant download), then the server starts. The first
start also does the torch.compile / CUDA-graph / FlashInfer-JIT work (2–3
minutes); that lands in the `qwen-cache` volume, so later starts take ~1
minute. `docker compose ps` shows the healthcheck (`/health`, 15-minute start
period). Measured in the container on the 3090: single-user 112.6 / 115.7 tok/s
(e2e / decode, default sampling), batch 950 tok/s on the 128/512 × 64 row, the
same KV pools as the venv install — no container tax; the only first-start
difference is gotcha 16 below.

- Modes are compose profiles: `single` runs `single-user/start_qwen.sh`, `batch`
  runs `batch/start_qwen.sh`. One GPU, so one at a time
  (`docker compose --profile single down` before `--profile batch up -d`).
- Every start-script knob works from `.env`, which is passed straight into the
  container: `CTX=long`, `KV=kvarn`, `SPEC=dflash2`, `PREFIX_CACHE=1`, `MAX_LEN=`,
  `MAX_SEQS=`, `SPEC_ATTN=0`, `EXTRA_ARGS=...` (`prepare` also fetches the DFlash2 drafter;
  `DFLASH2=0` skips it). The two chat-template steps have knobs of their own:
  `HARDEN_TEMPLATES=0` skips the array-argument hardening, `TRANSLATE_EFFORT=0`
  the effort-vocabulary translation (gotcha 58). `PORT` (default 18020) and
  `MODELS_DIR` (default `./models`, so a venv install and the container can
  share one download) are read by compose itself.
- `docker compose run --rm single verify` runs `verify.sh` inside the container
  (GPU, patches, model). The entrypoint runs the idempotent `prepare` and then
  `verify.sh --no-server` before every start — so a missing or half-prepared
  model heals itself, and a real FAIL refuses to serve (`PREPARE=0` / `VERIFY=0`
  skip the two steps).
  Single-mode startup verifies the same model it will serve: an explicit
  `MODEL` wins, otherwise the fast variant is selected when present. Batch
  keeps its base-model default. Verification accepts the base model's packed
  8-bit head and the fast variant's packed 4-bit head. The standalone `verify`
  command still defaults to the base model; set `MODEL` explicitly to check
  another directory.
- **Concurrent prepares are serialised.** Because the entrypoint calls `prepare`
  before every start, a booting container can race a `docker compose run --rm
  prepare`, or two containers can start together; `docker/prepare.sh` takes an
  exclusive `flock` on `<models dir>/.prepare.lock` and waits up to
  `PREPARE_LOCK_WAIT` seconds (default 600) for a holder before refusing. The
  lock sits beside the model dir rather than inside it, so `BASE_MODEL_DIR`
  cannot move it, and it is advisory — a leftover `.prepare.lock` file is inert
  and is not a marker.
- **More than one GPU:** `GPU_COUNT` in `.env` sets how many cards the
  container gets (default 1, which is whichever card the runtime enumerates
  first — GPU 0), and `EXTRA_ARGS="--tensor-parallel-size 2"` sets how many the
  engine uses. To pick *specific* cards on a mixed box, use `GPU_COUNT=all`
  plus `CUDA_VISIBLE_DEVICES=1,2`: the compose device reservation decides what
  is visible, so `NVIDIA_VISIBLE_DEVICES` in `.env` alone was not enough (#68),
  while `CUDA_VISIBLE_DEVICES` is read inside the container (gotcha 53
  recommends it for the same reason). Pin `KV_MEM` before
  benchmarking or trimming `MAX_LEN` on a TP box — the launcher skips the
  single-card pin under TP>1, and an unpinned pool moves with compile-cache
  state (README, "More than one GPU"; issues
  [#68](https://github.com/syv-ai/HyperQwen/issues/68),
  [#104](https://github.com/syv-ai/HyperQwen/issues/104)).
- Files that `prepare` writes to `./models` are root-owned: the container runs
  as root, like vLLM's own image.
- The image carries an nvcc (CUDA "base" + `cuda-nvcc`, not the 8 GB "devel"
  image) because FlashInfer JIT-compiles its fp8-KV attention kernel on first
  use (batch mode, `CTX=long` without `PTH_FA`) and Triton needs a C compiler for its launchers.
- The image also compiles `fa2/` (`fa2/install.sh`, optional, used by `FA2_FP8KV=1`) against its own torch
  with that nvcc: two libraries of a few MB each, built before `COPY . .` so an edit elsewhere does not
  recompile them. Unset `FA2_FP8KV`, the plugin it installs registers nothing.
- On WSL2 the batch default may fail vLLM's free-memory gate; put
  `GPU_UTIL=0.93` in `.env` (see the WSL2 notes below, an independent
  containerized reproduction that predates this compose file).
- **Linux: the GPU needs Docker CE plus the NVIDIA Container Toolkit, not the snap Docker.**
  A box with no `docker.service` and no `nvidia-ctk` (most likely Ubuntu's `snap install docker`)
  failed this way in #455, before anything in the image ran:
  `invoking the NVIDIA Container Runtime Hook directly (e.g. specifying the docker --gpus flag)
  is not supported`, after `Using requested mode 'cdi'` ([#455](https://github.com/syv-ai/HyperQwen/issues/455)).
  `snap list docker` tells you which Docker you have. Check GPU access before the first
  `up`: `sudo docker run --rm --gpus all ubuntu nvidia-smi` must list your cards. With Docker
  CE and the toolkit installed, `sudo nvidia-ctk runtime configure --runtime=docker &&
  sudo systemctl restart docker` sets it up. Or skip Docker: [install.md](install.md) is the
  venv path, and it reads the same `./models`.

### RTX 20-series (Turing, sm75)

A `turing` profile runs `start-turing.sh` (fp16 W4A16 + DFlash2, FlashInfer full CUDA graphs,
CUDA GDN prefill; [turing.md](turing.md) has the measurements). It is for cards without usable
bf16, such as two RTX 2080 Ti 22 GB.

```bash
echo 'GPU_COUNT=2' >> .env                 # the default hands the container one card
docker compose build turing                # the prebuilt :latest image predates these patches
docker compose --profile turing up -d
docker compose logs -f turing
```

- `prepare` downloads the same `Qwen3.8-27B-W4A16-AutoRound` checkpoint and the DFlash2 drafter that
  `start-turing.sh` expects, so `./models` is shared with the other profiles.
- The six `*-sm75`, `*-fp16` and `terminal-request-progress` patches are in `patches/series` and are
  applied at build time like the rest. The sm75 GDN kernel compiles once with the image's `nvcc`
  before CUDA graph capture; the FlashInfer sm75 kernels JIT on first use into the `/cache` volume.
- Watch prefill and decode speed from outside the container:
  `docker compose exec turing venv/bin/python scripts/watch_turing.py` (`--metrics` for the
  Prometheus view). The dashboard in [turing.md](turing.md) needs a Project Maya checkout, which
  the image does not carry; it falls back to a plain curses display.
- `turing-unlock` is a host kernel module and cannot be loaded from inside the container; with it
  loaded on the host the container's GPUs run unlocked (see [turing.md](turing.md#turing-unlock-faster-fp16-tensor-cores)).
- As with the other profiles, run one profile at a time per set of GPUs.

### Plain docker (no compose)

Compose is convenience, not a requirement — profiles, `.env` passing and the
separate `prepare` service, nothing the image needs. The same server, one
command, no checkout:

```bash
docker run -d --name qwen --gpus all --ipc=host -p 127.0.0.1:18020:18020 \
  -v qwen-models:/app/models -v qwen-cache:/cache \
  --restart unless-stopped ghcr.io/syv-ai/hyperqwen:latest
```

- The entrypoint runs the same idempotent `prepare` before serving, so the
  empty `qwen-models` volume fills itself on the first boot (~20 GB download +
  requantization) and later boots pay a state check measured in seconds.
- `batch` after the image name is the throughput mode (still one GPU, one mode
  at a time — `docker rm -f qwen` first).
- Knobs that compose forwards from `.env` become `-e` flags:
  `-e VLLM_API_KEY=...`, `-e SPEC=dflash2 -e PREFIX_CACHE=1`,
  `-e GPU_UTIL=0.93` on WSL2, `-e EXTRA_ARGS=...`.
- To share one model download with a venv install or a compose checkout,
  bind-mount that directory instead of the named volume:
  `-v /path/to/models:/app/models`.
- `docker logs -f qwen` follows the boot; port and health endpoint are the
  same as compose (`curl localhost:18020/health`).

### WSL2 notes

An independent WSL2 reproduction at `e81fa39` used kernel
`6.6.87.2-microsoft-standard-WSL2`, Ubuntu 24.04, NVIDIA driver 591.86,
Docker Engine 29.2.0 / Compose 5.0.2, and one RTX 3090 exposed to the
container. All six launch configurations passed authenticated API/chat and
GPU-isolation checks with zero failed benchmark requests. The full failure
signatures and earlier five-profile matrix are in [issue #1](https://github.com/syv-ai/HyperQwen/issues/1).

| profile | measured cache | representative output throughput |
|---|---:|---:|
| `single-long` | 159,326 tokens, fixed as described below | 95.39 tok/s greedy, C1 |
| `single-fast` | 93,791 tokens | 114.17 tok/s greedy, C1 |
| `single-huge` | 320,000 cold / 327,272 warm | 79.84 / 81.66 tok/s, C1 sampled |
| `batch` | 201,832 tokens | 1,041.99 / 1,038.25 tok/s, C64 |
| `batch`, `KV=int4pth` | 437,414 tokens | 1,043.84 / 1,044.06 tok/s, C64 |
| `batch`, `KV=kvarn` | 334,183 cold / 350,192 warm | 843.72 / 852.42 tok/s, C64 |

Five WSL-specific behaviors are worth accounting for, and the first is a
hard abort rather than a tuning question:

1. **`SPEC=dflash2` needs `VLLM_WSL2_ENABLE_PIN_MEMORY=1` in `.env`, on every
   `CTX` profile.** The DFlash2 drafter forces vLLM's V2 model runner, which
   allocates UVA buffers before the weights load; vLLM leaves pinned memory off by
   default under WSL2, so the container dies at `RuntimeError: UVA is not
   available` before anything model-shaped appears in the log. The buffers work
   fine on the paravirt driver. Check the spelling — `VLLM_WSL_PIN_MEMORY` is not
   a vLLM variable and reads as a silent no-op; a venv that survived an upgrade on
   hand-applied patches can hide this until it is rebuilt from a stock wheel
   ([#25](https://github.com/syv-ai/HyperQwen/issues/25)).
2. **The ordinary batch default may fail vLLM's startup free-memory gate.**
   On an otherwise clean card, WSL reported 22.75/24.0 GiB free, less than
   the 23.33 GiB requested by `GPU_UTIL=0.972` (the 0.28 default; 0.29 ships
   0.95, which asks for 22.80). Launching with
   `GPU_UTIL=0.93 bash batch/start_qwen.sh` retained a 201,832-token FP8
   pool, preserving the 150k context contract and expected C64 throughput.
   Keep the shipped default on native Linux; 0.93 is a WSL fallback.
3. **Cold and cached starts can profile different activation peaks.** A warm
   start may turn the difference into extra KV pages and leave less transient
   headroom than the cold start. For a deterministic service, compile once
   from a cold cache, record vLLM's conservative
   `Replace gpu_memory_utilization config with --kv-cache-memory=...`
   recommendation, verify that the resulting token pool exceeds
   `MAX_LEN`, and pass that machine/profile-specific byte value through
   `EXTRA_ARGS` on later starts. Stress concurrent prefill or
   `prompt_logprobs` before promoting it. Do not copy a byte value from a
   different card or profile.
4. **`expandable_segments` crashes Marlin repack under the paravirt driver, and
   the start scripts now turn it off for you on WSL.** They detect WSL from
   `/proc/sys/kernel/osrelease` (or `WSL_DISTRO_NAME`) and default to
   `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`, printing a line saying so;
   native Linux keeps `:True`, where gotcha 3 applies. Set the variable explicitly
   in `.env` (Docker) or the environment (venv) to override either way.

   This is the most reported failure on Windows
   ([#2](https://github.com/syv-ai/HyperQwen/issues/2),
   [#26](https://github.com/syv-ai/HyperQwen/issues/26)), and it is worth
   knowing all of its faces, because none of them says "allocator". Same CUDA VMM
   rejection inside `process_weights_after_loading` / `gptq_marlin_repack`, four
   different messages:

   | signature | reported on |
   |---|---|
   | `RuntimeError: CUDA driver error: device not ready` | driver 610.74, 610.62, 610.57 (WSL 2.1.5, 2.7.11, 2.7.12) |
   | `RuntimeError: CUDA driver error: out of memory` | driver 591.86 — **not** a real OOM: same failure at `GPU_UTIL` 0.75 and 0.90 with 23 GiB free for a 16 GiB model, and `:False` fixes it at 0.93 |
   | `torch_call_dispatcher("aten::empty", ...) API call failed`, `ops.h:631` | driver 610.62 |
   | `dxgkio_make_resident: Ioctl failed: -12` in `dmesg` | alongside all of the above |

   Driver 591.86 does reproduce it, contrary to what this note said before —
   thanks to @willy92wins for the counter-example. It is not driver-version-gated,
   so the default is now WSL-gated instead.

5. **Two more things the venv path needs on WSL2 that the container does not.**
   Both from @willy92wins in
   [#2](https://github.com/syv-ai/HyperQwen/issues/2):

   - **`nvcc` is not on `PATH`, and the error blames permissions.** Inductor
     shells out to a bare `nvcc` and dies with
     `PermissionError: [Errno 13] Permission denied: 'nvcc'`. It is not a
     permissions problem: `nvcc` is not on `PATH` at all, but WSL inherits the
     Windows `PATH`, which contains ACL-restricted directories, and `execvp`
     reports EACCES rather than ENOENT when the search hits one. The venv already
     ships one — prepend
     `venv/lib/python3.12/site-packages/nvidia/cu13/bin` to `PATH`. The image
     installs `cuda-nvcc` system-wide, which is why Docker never sees this.
   - **The default fp8 KV cache makes FlashInfer JIT-compile its e4m3 prefill
     kernel**, and that ninja build can fail here. `EXTRA_ARGS="--kv-cache-dtype
     auto"` sidesteps it — `EXTRA_ARGS` is last on the command line, so it wins
     over `KV_ARGS`.

6. **Windows host memory can kill the CPU-only prepare step.** An exit 137 while
   `prepare/quant_lm_head.py` is running, with little VRAM in use, is WSL/Docker
   host-memory pressure rather than a GPU OOM. Give WSL enough memory and swap in
   `%USERPROFILE%\\.wslconfig`, for example:

   ```ini
   [wsl2]
   memory=20GB
   swap=8GB
   processors=8
   ```

   Run `wsl --shutdown` after changing the file, then restart Docker Desktop.
   If the first preparation still exceeds the available host memory, set
   `FAST_VARIANT=0` in `.env` to skip the optional ~1 GB fast-variant download;
   this reduces the first-boot footprint but does not change the base model.

   Keep Linux venv files on WSL's native filesystem when the checkout is under
   `/mnt/c`. Some Ubuntu/DrvFs combinations fail during `python3 -m venv venv`
   with an `ensurepip` or `Operation not permitted` error. Create the venv under
   `$HOME` and link it into the checkout instead:

   ```bash
   python3 -m venv "$HOME/qwen38-venv"
   ln -s "$HOME/qwen38-venv" venv
   ```

   The model directory may remain on the Windows-mounted checkout; only the
   Linux venv needs native WSL storage. This workaround is for the manual WSL
   venv path. The prebuilt Docker image already contains its own venv.
