// Stream-ordered host staging. The callback must not call any CUDA API.
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstring>

// Keep this layout in sync with Job in wsl_stage.py. CUDA graphs retain a
// pointer to this record. Its fields must be immutable after submission.
struct Job {
    const char *source;
    char *stage;
    int32_t *indices, *limits;
    int64_t source_rows;
    int row_bytes, n, k, plan;
};

static void CUDART_CB gather(void *payload) {
    const auto &j = *static_cast<const Job *>(payload);
    for (int i = 0; i < j.n; ++i) {
        const int count = j.plan ? j.k : j.limits[i];
        for (int c = 0; c < j.k && c < count; ++c) {
            const int pos = i * j.k + c;
            if (j.plan && !j.limits[pos]) continue;
            const int row = j.indices[pos];
            char *dst = j.stage + int64_t(pos) * j.row_bytes;
            if (row >= 0 && row < j.source_rows) {
                std::memcpy(dst, j.source + int64_t(row) * j.row_bytes, j.row_bytes);
            } else {
                std::memset(dst, 0, j.row_bytes);
            }
        }
    }
}

extern "C" int stage_async(cudaStream_t stream, Job *j, const int32_t *index,
                           const int32_t *counts) {
    auto err = cudaMemcpyAsync(j->indices, index, j->n * j->k * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return err;
    const int limits = j->n * (j->plan ? j->k : 1);
    err = cudaMemcpyAsync(j->limits, counts, limits * sizeof(int32_t),
                          cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return err;
    return cudaLaunchHostFunc(stream, gather, j);
}

// Each descriptor must have exactly one endpoint in the pageable pool.
// CUDA may synchronize while staging a pageable copy.
extern "C" int dma(cudaStream_t stream, const uintptr_t *src, const uintptr_t *dst,
                   const uint64_t *bytes, int n, uintptr_t lo, uintptr_t hi) {
    for (int i = 0; i < n; ++i) {
        if (!bytes[i]) continue;
        const bool src_host = src[i] >= lo && src[i] < hi;
        const bool dst_host = dst[i] >= lo && dst[i] < hi;
        if (src_host == dst_host || bytes[i] > hi - (src_host ? src[i] : dst[i]))
            return -1;
        const auto kind = src_host ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
        auto err = cudaMemcpyAsync(reinterpret_cast<void *>(dst[i]),
                                   reinterpret_cast<const void *>(src[i]),
                                   bytes[i], kind, stream);
        if (err != cudaSuccess) return err;
    }
    return 0;
}
