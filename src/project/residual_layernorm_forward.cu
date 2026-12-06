// Fused residual + LayerNorm (PR 11, pipeline variant 3).
//
// The pipeline does   resid1 = x + attn_proj_out;   ln2_out = LayerNorm(resid1).
// Unfused, that is two kernels: residual reads 2 tensors and writes 1, then
// LayerNorm reads resid1 back and writes 1 (5 tensor passes, 2 launches).
// Fused, one kernel reads x and attn_proj_out once, writes resid1 (still
// needed by the last residual of the block) and normalizes the sum while it
// is still in registers: 4 tensor passes, 1 launch.
// This is map fusion (Lecture 03, slide 14): the residual is an element-wise
// map whose output feeds the LayerNorm straight from registers.

#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"
#include "project_ext.h"

// Sum over the 32 lanes of a warp (butterfly: every lane ends with the sum).
// Same helper as layernorm v2.
__device__ __forceinline__ static float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset /= 2)
        v += __shfl_xor_sync(0xffffffff, v, offset);
    return v;
}

// v1: layernorm v2's layout (one warp per row, 8 rows per block of 256,
// lane l handles columns l, l+32, ...), with the residual add in front.
// Rounding matches the unfused chain: the sum is rounded to float and stored,
// then the same two-pass mean / variance runs on those stored values.
static constexpr int MAX_PER_LANE = 8;  // supports C <= 256
__global__ static void fused_resid_ln_kernel(float* resid_out, float* ln_out,
                                             const float* a, const float* b,
                                             const float* weight, const float* bias,
                                             int rows, int C, float eps) {
    const int lane = threadIdx.x % 32;
    const int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (r >= rows) return;  // whole warp leaves together (same r)
    const size_t row = static_cast<size_t>(r) * C;
    const int per_lane = C / 32;

    float v[MAX_PER_LANE];
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < MAX_PER_LANE; k++) {
        if (k < per_lane) {
            const int c = lane + 32 * k;
            v[k] = a[row + c] + b[row + c];  // the residual add
            resid_out[row + c] = v[k];       // resid1 is needed later in the block
            sum += v[k];
        }
    }
    const float mean = warp_sum(sum) / static_cast<float>(C);

    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < MAX_PER_LANE; k++) {
        if (k < per_lane) { const float d = v[k] - mean; sq += d * d; }
    }
    const float rstd = 1.0f / sqrtf(warp_sum(sq) / static_cast<float>(C) + eps);

#pragma unroll
    for (int k = 0; k < MAX_PER_LANE; k++) {
        if (k < per_lane) {
            const int c = lane + 32 * k;
            ln_out[row + c] = (v[k] - mean) * rstd * weight[c] + bias[c];
        }
    }
}

static constexpr int V1_BLOCK = 256;  // 8 warps = 8 rows per block

[[noreturn]] static void unknown_version(int version) {
    std::cerr << "residual_layernorm_forward: unknown version " << version << std::endl;
    std::exit(1);
}

void residual_layernorm_forward_stream(const int version, float* d_resid_out, float* d_ln_out,
                                       const float* d_a, const float* d_b,
                                       const float* d_weight, const float* d_bias,
                                       const int rows, const int C, const float eps,
                                       cudaStream_t stream) {
    switch (version) {
        case 1: {
            if (C % 32 != 0 || C > 32 * MAX_PER_LANE) {
                std::cerr << "residual_layernorm v1 needs C % 32 == 0 and C <= " << 32 * MAX_PER_LANE << std::endl;
                std::exit(1);
            }
            const int rows_per_block = V1_BLOCK / 32;
            const int grid = (rows + rows_per_block - 1) / rows_per_block;
            fused_resid_ln_kernel<<<grid, V1_BLOCK, 0, stream>>>(
                d_resid_out, d_ln_out, d_a, d_b, d_weight, d_bias, rows, C, eps);
            break;
        }
        default:
            unknown_version(version);
    }
    CUDA_CHECK(cudaGetLastError());
}

void residual_layernorm_forward(const int version, float* d_resid_out, float* d_ln_out,
                                const float* d_a, const float* d_b,
                                const float* d_weight, const float* d_bias,
                                const int rows, const int C, const float eps) {
    residual_layernorm_forward_stream(version, d_resid_out, d_ln_out, d_a, d_b, d_weight, d_bias,
                                      rows, C, eps, 0);
}
