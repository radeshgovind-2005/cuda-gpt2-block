// Extra checks used by every program that judges an output (the tests,
// block_forward and, later, the bench). Added in PR 0.5 to close holes in the
// starter kit's harness; see docs/designs/cuda-gpt2-block.md, "Harness hardening".
#pragma once
#include <cmath>
#include <cstddef>
#include <cuda_runtime.h>

// Fill a device buffer with NaN (all bits set is a NaN for float). A kernel
// that never runs, or writes nothing, then leaves NaN behind instead of an
// old correct answer.
inline void fill_nan_device(float* d, size_t n) {
    cudaMemset(d, 0xFF, n * sizeof(float));
}

// Number of NaN or Inf values. The kit's check_tensor lets NaN through.
inline size_t count_nonfinite(const float* h, size_t n) {
    size_t bad = 0;
    for (size_t i = 0; i < n; i++)
        if (!std::isfinite(h[i])) bad++;
    return bad;
}

// Wait for the GPU and report whether a kernel raised an error while it ran.
// Launch errors are not seen here: the kit's launchers already clear them,
// so those are caught by the NaN fill instead.
inline bool sync_ok() {
    return cudaDeviceSynchronize() == cudaSuccess;
}
