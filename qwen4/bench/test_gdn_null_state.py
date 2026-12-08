"""Check GDN prefill state writes on the installed Qwen4 track (CUDA)."""

import torch


def main():
    if not torch.cuda.is_available():
        print("SKIP: CUDA is unavailable")
        return

    from vllm.model_executor.layers.mamba.ops.scatter_states import scatter_states
    from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

    # Each logical state shares its backing block with other cache groups.
    # Include a gap between rows, as in the packed serving layout.
    backing = torch.full((4, 2, 1031), 7, device="cuda", dtype=torch.bfloat16)
    state = backing[:, 0]
    for dtype in (torch.int32, torch.int64):
        backing.fill_(7)
        slots = torch.tensor([2, NULL_BLOCK_ID, 1], device="cuda", dtype=dtype)
        src = torch.empty_like(state[:3], dtype=torch.float32)
        src[0].fill_(11)
        src[1].fill_(float("nan"))
        src[2].fill_(13)
        expected = backing.clone()
        expected[2, 0].fill_(11)
        expected[1, 0].fill_(13)
        scatter_states(state, src, slots)
        torch.testing.assert_close(backing, expected, rtol=0, atol=0)

    print("GDN state scatter preserves the null block and writes both live rows")


if __name__ == "__main__":
    main()
