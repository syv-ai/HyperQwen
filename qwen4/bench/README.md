# Qwen4 demo capture

The [demo guide](demo/README.md) describes the recordings. Batch throughput counts tokens received in
the measurement window, including tokens from requests sent during warm-up. Latency uses requests sent
after warm-up, even if they finish after the window. Time per output token also needs at least two tokens.
An empty latency sample gives JSON `null` and displays as `n/a`. Receiving no completion tokens at all is
an invalid recording.

| Script | Needs | Exit codes | Purpose |
|---|---|---|---|
| `demo_capture.py batch N D OUT_DIR` | Server and aiohttp | 0 on success, 2 if no tokens arrived | Record the batch and write `batch.json`. |
| `test_demo_capture.py` | Python standard library | 0 on pass, 1 on failure | Replay scripted streams and check the window, latency and saved recording. |
