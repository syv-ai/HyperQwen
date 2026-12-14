// CPU-only tests for the actual host callback and transfer bounds.
#include <cassert>
#include "stage.cpp"

int main() {
    const char input[] = "aabbccdd";
    char out[] = "............";
    int32_t ids[] = {2, 1, 0, 1, 3, 3};
    int32_t limits[] = {2, 3, 0, 0, 0, 0};
    Job job{input, out, ids, limits, 4, 2, 2, 3, 0};
    gather(&job);
    assert(std::memcmp(out, "ccbb..bbdddd", 12) == 0);

    // Negative padding, out-of-range rows, duplicate IDs and clipped counts.
    ids[0] = -1;
    ids[1] = 4;
    limits[0] = 5;
    limits[1] = -1;
    gather(&job);
    assert(std::memcmp(out, "\0\0\0\0aabbdddd", 12) == 0);

    job.plan = 1;
    limits[0] = limits[1] = 0;
    limits[3] = limits[5] = 1;
    std::memset(out, '.', 12);
    gather(&job);
    assert(std::memcmp(out, "......bb..dd", 12) == 0);

    uintptr_t src = 1023, dst = 2048;
    uint64_t bytes = 2;
    assert(dma(nullptr, &src, &dst, &bytes, 1, 512, 1024) == -1);
    assert(dma(nullptr, &dst, &src, &bytes, 1, 512, 1024) == -1);
    assert(dma(nullptr, &src, &src, &bytes, 1, 512, 1024) == -1);
    assert(dma(nullptr, &dst, &dst, &bytes, 1, 512, 1024) == -1);
    bytes = 0;
    assert(dma(nullptr, &src, &dst, &bytes, 1, 512, 1024) == 0);
}
