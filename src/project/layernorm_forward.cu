// LayerNorm forward: per-row (rows = B*T) over C channels, affine
// weight/bias.


#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"

__global__ static void layernorm_forward_kernel(float* out, const float* inp,
                                           const float* weight, const float* bias,
                                           int rows, int C, float eps) {
    // v1: one thread per row (rows = B*T = 1024, so only 1024 threads run).
    // Each thread does the same three passes over its row as
    // layernorm_forward_cpu, in the same order, so the rounding matches:
    // 1) mean, 2) variance around that mean (two-pass), 3) normalize.
    // Weak point (fixed in v2): neighbouring threads read rows C floats
    // apart, so a warp's loads are not coalesced (32 different cache lines).
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* x = inp + r * C;
    float* y = out + r * C;

    float mean = 0.0f;
    for (int c = 0; c < C; c++) mean += x[c];
    mean /= static_cast<float>(C);

    float var = 0.0f;
    for (int c = 0; c < C; c++) {
        const float d = x[c] - mean;
        var += d * d;
    }
    var /= static_cast<float>(C);

    const float rstd = 1.0f / sqrtf(var + eps);
    for (int c = 0; c < C; c++)
        y[c] = (x[c] - mean) * rstd * weight[c] + bias[c];
}



void layernorm_forward(const int version, float* d_out, const float* d_inp,
                        const float* d_weight, const float* d_bias,
                        const int rows, const int C, const float eps) {
    switch (version) {
        case 1: {
            int block = 128;
            int grid = (rows + block - 1) / block;
            layernorm_forward_kernel<<<grid, block>>>(d_out, d_inp, d_weight, d_bias, rows, C, eps);
            break;
        }

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}

