# Docker

[← Qwen4-35B-A3B: setup](../README.md) · [Results](results.md) · [Long contexts](long-contexts.md) ·
[Serving](serving.md) · [Copies and edits](spec-lookup.md) · **Docker** · [Other cards](other-cards.md) ·
[Checkpoint](checkpoint.md) · [Stack](stack.md) · [Benchmarks](benchmarks.md) ·
[Tried and rejected](tried-and-rejected.md)

`docker compose` is run in `qwen4/`, where `docker-compose.yml` is. From the top of the checkout the same
commands take `-f qwen4/docker-compose.yml`; CI resolves the file both ways and compares what comes out.

The host needs Docker with the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html),
and nothing else:

```bash
git clone https://github.com/syv-ai/HyperQwen && cd HyperQwen/qwen4
docker compose up -d        # MODE=conc: many requests at once
docker compose logs -f
```

`MODE=mtp` in front of the `up` line serves one user with the fastest single answer, `MODE=dflash` the fastest in
code, edits and worked math (it fetches the drafter too), and `MODE=agent` one coding agent or chat app with
98,304 tokens of context. A card runs one mode at a time: `up` with another `MODE`
replaces the container. The first `up` gets the image, fetches the checkpoint into `models/` at the top of the
checkout and compiles the kernels into a volume; a later start does none of the three.

The fetch is 43 GB and writes one line a minute to the log with what it has (`... 12.3 of 43.3 GB`). Until the
server answers, `docker compose ps` says `health: starting`. A fetch that is stopped keeps the files that are whole
and starts the others again, so let the first one run. `MODELS_DIR=/data/models` in `qwen4/.env` keeps the
checkpoint in another directory of the host.

The image is `ghcr.io/syv-ai/hyperqwen-qwen4`, built from `qwen4/Dockerfile` by CI on every push to `main`. Where
it cannot be pulled, compose builds it (`up -d --build` builds it in any case). Without compose, from the top of
the checkout:

```bash
docker build -f qwen4/Dockerfile -t hyperqwen-qwen4 .
docker run --init --gpus all --ipc host -p 127.0.0.1:8000:8000 -v "$PWD/models:/models" \
  -v hyperqwen-qwen4-cache:/cache -e MODE=mtp hyperqwen-qwen4
```

The knobs under [Serving](serving.md) are environment variables of the container. With compose they go in front
of the `up` line, as `MODE` does, or into `qwen4/.env`; a variable that the compose file does not list under
`environment` reaches the container only from `qwen4/.env`. What is given in front lasts until the next `up`:
an `up` without it starts the server without it, so a mode, a key or `BIND` that should stay goes into
`qwen4/.env`. With `docker run` each is `-e NAME=value`. Arguments for `vllm serve` follow `serve` after the image
name (`... hyperqwen-qwen4 serve --max-num-batched-tokens 4096`), and with compose they are `SERVE_ARGS`
(`SERVE_ARGS="--gpu-memory-utilization 0.85"`).

With `MODEL=/models/<directory>` the container serves the checkpoint in that directory of the mount as it is and
asks the Hub nothing: one you converted yourself, or one you copied to a machine without network. Without `MODEL`
the first start needs the Hub even when the files are there, because it checks them against the Hub's list for
the pinned revision; a start after that needs no network.

Compose gives the container the first card, as its device 0. For another one put `GPU_COUNT=all` and
`CUDA_VISIBLE_DEVICES=<index>` into `qwen4/.env`. A `CUDA_VISIBLE_DEVICES` of the shell is not passed on: it
numbers the host's cards.

### Browser clients

The pinned vLLM allows no cross-origin browser requests by default. If a page calls the API directly
from another origin, copy the page's `location.origin` (scheme, host and port, without a path or trailing
slash). Replace the example origin below with that value in `qwen4/.env`.

```dotenv
SERVE_ARGS=--allowed-origins '["https://ui.example.org"]'
```

Keep the single quotes around the JSON array so Compose passes the double quotes through. If you already
set `SERVE_ARGS`, append the option to the same line. Run `docker compose up -d qwen4` again, keeping your
usual mode and settings. Without Compose, pass `--allowed-origins '["https://ui.example.org"]'` after
`serve` in the Docker command or at the end of the `serve.sh` command.

In the browser's Network tab, check the `OPTIONS` request for a JSON POST. A successful preflight should
return `Access-Control-Allow-Origin` with that exact origin. The POST still needs the configured API key.
Keep shared keys out of browser code. A server-side client can call the API without changing CORS.

### Image checks

**How this was tested** (2026-12-08). The Dockerfile's steps ran one by one on the 3090 box, and what they made was
started there from its entrypoint in all three modes. It fetched the checkpoint and the drafter at their pinned
revisions, compiled its kernels with the image's own toolkit (11 minutes to the first `/health` in `MODE=mtp`, 8 in
`MODE=dflash`, 4 in `MODE=conc`; a later start takes 3 and fetches and compiles nothing), and in each mode gave the
tokens and logprobs of the venv install's saved runs (`repeat_check.py` with `COMPARE=`) and QA 65/65. Rates were
the venv's within 3%: 96 streams 2790 tok/s against 2838-2844 the same day, one stream 192, `MODE=mtp` prose /
math / code 229 / 388 / 402 against 230 / 397 / 406. That box is itself a container and cannot run a Docker
daemon, so the image ran there unpacked, under [udocker](https://github.com/indigo-dc/udocker). CI builds the
image and resolves the compose file (`docker compose config`) on every pull request; `docker run --gpus all` and
`docker compose up` are what we have not run ourselves. Testers did: one ran the same package list under Docker
Desktop with the WSL2 backend ([On other cards and shared cards](other-cards.md)), one built the
image and started it with compose on two A4000s, with `MODEL` and `DRAFT` given and so without the fetch (PR #499).

The fetch changed after that: it takes the list of files from the Hub, writes the revision into its mark and ends
on a stop. It ran on the same box against the real Hub, outside a container. Stopped after 45 s, the entrypoint
ended one second after the signal, with 14 of the 38 files whole. A start without the Hub refused the directory.
The next start removed the eight partial files, fetched the rest in 6.5 minutes and left the 13 weight files byte
for byte those of the checkpoint the numbers here were measured with, and a start after that asked the Hub nothing.
`qwen4/bench/test_docker_entrypoint.sh` takes the same paths against a stub Hub in every image build. Not run yet:
that fetch inside a container under a Docker daemon.

## Next to a venv install

Both installs keep the checkpoint in `models/` at the top of the checkout, under the same name, so one download
serves either. What Docker fetched usually belongs to root: the venv serves it as it is (skip the `hf download`),
and `sudo chown -R $USER models` comes first if `hf download` is to write there. To make the checkpoint yourself
from the NVFP4 release, see
[Checkpoint](checkpoint.md).

## Updating

The patches are applied to the venv's vLLM, and `apply.sh` refuses a venv that carries another
series. After a `git pull` that changes `qwen4/patches/`, make the venv again (remove `venv-qwen4`, rerun
`install.sh`), or with Docker `docker compose pull` (`build` where the image is built locally) and `up -d`
again, with what was in front of it the first time. The checkpoint stays as it is unless the converter changed:
an image that pins another revision of it fetches what changed at its next start.

A venv made before 2026-12-11 also lacks the patched JSON encoder ([Stack](stack.md)). It gets it with

    uv pip install --python venv-qwen4/bin/python meteorjson==3.13.0 meteorjson-orjson==0.1.0

and the image has it from its next pull.
