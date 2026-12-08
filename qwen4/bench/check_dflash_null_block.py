"""Replay a sampled Qwen4 DFlash2 regression on an idle server (MODE=dflash, K=7).

Run with the server's PORT and VLLM_API_KEY. The failing reference profile is
Ampere TP2, 272-token cache blocks, BF16 GDN, CUDA graphs and context 32768.
"""

import json
import os
import sys
import urllib.request


def main():
    url = f"http://127.0.0.1:{os.getenv('PORT', '8000')}"
    headers = {"Content-Type": "application/json"}
    if key := os.getenv("VLLM_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"

    def request(path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url + path, data=data, headers=headers)
        with urllib.request.urlopen(req, timeout=60) as response:
            return response.read()

    def draft_count():
        return sum(
            float(line.rsplit(" ", 1)[1])
            for line in request("/metrics").decode().splitlines()
            if line.startswith("vllm:spec_decode_num_drafts_total{")
        )

    before = draft_count()
    prompt = (
        " audit" * 2290
        + "\nReturn a Markdown table with total_amount = 592.52 (qty × price)."
    )
    response = json.loads(
        request(
            "/v1/chat/completions",
            {
                "model": "qwen4",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 20,
                "repetition_penalty": 1.0,
                "seed": 17,
                "max_tokens": 16,
                "return_token_ids": True,
            },
        )
    )
    ids = response["choices"][0].get("token_ids") or []
    if (
        draft_count() <= before
        or len(ids) != 16
        or response["usage"]["prompt_tokens"] <= 2048
    ):
        print(
            "Invalid run: expected active drafting beyond the window and 16 output token IDs"
        )
        return 2
    if any(ids[i : i + 8] == [0] * 8 for i in range(len(ids) - 7)):
        print("FAIL: eight consecutive exclamation-mark tokens")
        return 1
    print("PASS: no exclamation-mark run in the sampled output")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, KeyError, ValueError, IndexError) as error:
        print(f"Cannot complete the replay: {error}", file=sys.stderr)
        sys.exit(2)
