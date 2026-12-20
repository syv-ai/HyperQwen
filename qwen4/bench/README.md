# Qwen4 tests

See [Benchmarks](../docs/benchmarks.md) for the full list of tools and experiments.

| Test | Requirements | Exit status |
|---|---|---|
| `python qwen4/bench/test_verify_fp32_workspace.py` | CPU and the patched Qwen4 vLLM environment | 0 on success, nonzero on failure |
