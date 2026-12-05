// Softmax forward: numerically-stable row-wise softmax. Sized in the
// standalone test below to match one attention head's score-matrix row
// shape (rows = B*NH*T, C = T) so the benchmark number is representative
// of what this op costs inside the actual attention computation.

#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"
#include "project_ext.h"


// v1: one thread per row (rows = B*NH*T = 4096, C = T = 128). Same three
// passes as softmax_forward_cpu:
// 1) find the row max, 2) e = exp(x - max), store it and add it to the sum,
// 3) divide by the sum. Subtracting the max keeps exp() from overflowing.
// Like LayerNorm v1, neighbouring threads read rows C floats apart, so a
// warp's loads are not coalesced; v2 (one warp per row) fixes that.
__global__ static void softmax_forward_kernel(float* out, const float* inp, int rows, int C) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* x = inp + r * C;
    float* y = out + r * C;

    float maxv = x[0];
    for (int c = 1; c < C; c++) maxv = fmaxf(maxv, x[c]);

    float sum = 0.0f;
    for (int c = 0; c < C; c++) {
        const float e = expf(x[c] - maxv);
        y[c] = e;
        sum += e;
    }
    for (int c = 0; c < C; c++) y[c] /= sum;
}

// Launch settings per version, in one place: the launcher and
// softmax_kernel_info (used by the bench for occupancy) both read them.
static constexpr int V1_BLOCK = 128;

[[noreturn]] static void unknown_version(int version) {
    std::cerr << "softmax_forward: unknown version " << version << std::endl;
    std::exit(1);
}

void softmax_forward_stream(const int version, float* d_out, const float* d_inp, const int rows, const int C,
                        cudaStream_t stream) {
    switch (version) {
        case 1: {
            const int block = V1_BLOCK;
            const int grid = (rows + block - 1) / block;
            softmax_forward_kernel<<<grid, block, 0, stream>>>(d_out, d_inp, rows, C);
            break;
        }
        default:
            unknown_version(version);
    }
    CUDA_CHECK(cudaGetLastError());
}

// The required launcher (project.h): unchanged signature, default stream.
void softmax_forward(const int version, float* d_out, const float* d_inp, const int rows, const int C) {
    softmax_forward_stream(version, d_out, d_inp, rows, C, 0);
}

void softmax_kernel_info(int version, const void** func, int* block, size_t* smem) {
    switch (version) {
        case 1: *func = reinterpret_cast<const void*>(softmax_forward_kernel); *block = V1_BLOCK; *smem = 0; return;
        default: unknown_version(version);
    }
}
