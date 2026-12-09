# SPDX-License-Identifier: Apache-2.0
"""CPU test for auth-deny-default's VLLM_METRICS_UNGUARDED opt-in (#472), on the installed, patched vLLM.

/metrics needs the key by default; VLLM_METRICS_UNGUARDED=1 adds it, and only it, to the paths that
answer without one. Drives the middleware with raw ASGI calls: no server, no GPU.

    venv/bin/python bench/test_metrics_unguarded.py
"""
import asyncio
import os
import sys

import importlib.util
from pathlib import Path

# Load the middleware by path: importing vllm itself pulls in torch and the whole engine.
_VLLM = Path(importlib.util.find_spec("vllm").origin).parent
_spec = importlib.util.spec_from_file_location(
    "hq_authenticate", _VLLM / "entrypoints/serve/middleware/authenticate.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
AuthenticationMiddleware = _mod.AuthenticationMiddleware

FAILS = 0


def check(want, got, what):
    global FAILS
    ok = want == got
    print(f"  {'PASS' if ok else 'FAIL'}  {what} -> {got}" + ("" if ok else f" (want {want})"))
    FAILS += not ok


async def app(scope, receive, send):
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"ok"})


def status(mw, path, key=None):
    headers = [(b"authorization", f"Bearer {key}".encode())] if key else []
    scope = {"type": "http", "method": "GET", "path": path, "root_path": "", "headers": headers,
             "query_string": b""}
    seen = []

    async def receive():
        return {"type": "http.request", "body": b""}

    async def send(message):
        if message["type"] == "http.response.start":
            seen.append(message["status"])

    asyncio.run(mw(scope, receive, send))
    return seen[0]


def middleware(env):
    os.environ.pop("VLLM_METRICS_UNGUARDED", None)
    if env is not None:
        os.environ["VLLM_METRICS_UNGUARDED"] = env
    return AuthenticationMiddleware(app, tokens=["k"])


for env, metrics_open in [(None, False), ("0", False), ("true", False), ("1", True)]:
    print(f"== VLLM_METRICS_UNGUARDED={env if env is not None else '(unset)'}")
    mw = middleware(env)
    check(200 if metrics_open else 401, status(mw, "/metrics"), "/metrics without the key")
    check(200 if metrics_open else 401, status(mw, "/metrics/"), "/metrics/ without the key")
    check(200, status(mw, "/metrics", key="k"), "/metrics with the key")
    check(401, status(mw, "/metrics", key="wrong"), "/metrics with a wrong key") if not metrics_open else None
    check(401, status(mw, "/tokenize"), "/tokenize without the key")
    check(401, status(mw, "/v1/chat/completions"), "/v1/chat/completions without the key")
    check(200, status(mw, "/health"), "/health without the key")

print()
if FAILS:
    print(f"{FAILS} checks FAILED")
    sys.exit(1)
print("all checks passed")
