# Qwen3.8-27B

The Qwen3.8-27B side of HyperQwen: vLLM 0.34.0 with a patch series, a one-time model preparation, and launchers
for five setups on one 24 GB card. What it serves and how fast is in the [main README](../README.md#models); the
guides are in [docs/](../docs/README.md).

Everything runs from this directory:

```bash
git clone https://github.com/syv-ai/HyperQwen && cd HyperQwen/qwen3.8
cp .env.example .env                      # PowerShell: Copy-Item .env.example .env
docker compose --profile single up -d     # one or a few people chatting
docker compose --profile batch  up -d     # API backend, many concurrent requests
```

[Quickstart](../docs/quickstart.md) · [Which setup do I want?](../docs/setups.md) ·
[Install into a venv](../docs/install.md) · [Docker details](../docs/docker.md)

## What is where

| | |
| --- | --- |
| **Serving** | |
| `docker-compose.yml` · `Dockerfile` · `docker/` · `.env.example` · `Makefile` | the container: the image, its entrypoint, every knob in `.env`, `make` shortcuts |
| [`single-user/`](single-user/) · [`batch/`](batch/) | the two serving modes: launchers, a README with every knob and the benchmark tables, systemd units |
| `start-turing.sh` · [`opt-170hx/`](opt-170hx/) | launchers for Turing cards (RTX 2080 Ti 22 GB) and for the CMP 170HX |
| `launcher_common.sh` · `resolve_config.sh` · `resolve_api_key.sh` | what the launchers share |
| `verify.sh` | checks an install, a model directory and a running server |
| **What the server is built from** | |
| [`patches/`](patches/) · [`PATCHES.md`](PATCHES.md) | the vLLM patch series and its index |
| [`kvarn/`](kvarn/) · [`lsa/`](lsa/) · [`fa2/`](fa2/) · [`pthfa/`](pthfa/) · [`xgrammar/`](xgrammar/) | components with an `install.sh` of their own: the KVarN KV cache, latent sparse attention, the fp8-KV and int8 attention kernels, a source build of xgrammar |
| [`prepare/`](prepare/) | one-time model preparation: requantized embeddings and heads, the draft vocabulary, the fetch scripts |
| [`drafter/`](drafter/) | how the fast variant and the drafters were made |
| **Measuring and maintaining** | |
| [`bench/`](bench/) | tests, benchmarks, reproducers |
| `scripts/` | `hq-doctor.sh`, patch export, pin bump, the tools for porting the series to a new vLLM, the Turing launcher's monitors |
| [`experimental/`](experimental/) | SM75 work that is not part of the series |

Local state sits here too and is ignored by git: `.env`, `models/`, `venv/`, `api_key.txt`, `qwen.log`, `logs/`.

## Coming from an older checkout

Until December 2026 these files were at the top of the repository. `git pull` moves the tracked files; what you
made yourself stays where it was, and the launchers and the compose file now look for it here. Once, from the top
of the checkout:

```bash
mv .env api_key.txt qwen3.8/ 2>/dev/null     # your settings and your key, whichever exist
ln -s ../models qwen3.8/models               # the models stay where they are
ln -s ../venv qwen3.8/venv                   # a venv install only
```

- The links keep `models/` and `venv/` in place: a venv does not survive a move (its scripts hold absolute
  paths), and the Qwen4 checkpoint, if you have one, is in the same `models/`. Moving `models/` instead is fine
  when it holds Qwen3.8-27B only.
- Docker without links (Windows): put `MODELS_DIR=../models` into `qwen3.8/.env`, or move the folder.
- Then work from `qwen3.8/`: `cd qwen3.8 && docker compose --profile single up -d`, `bash single-user/start_qwen.sh`,
  `bash verify.sh`.
- A systemd unit copied from `single-user/` or `batch/` names the old path: copy the unit again
  (`cp single-user/qwen-serving.service ~/.config/systemd/user/ && systemctl --user daemon-reload`).
- The Qwen4 track did not move: `qwen4/`, `venv-qwen4/` and its checkpoint in `models/` are where they were.
