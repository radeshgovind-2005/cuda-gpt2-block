// LayerNorm forward: per-row (rows = B*T) over C channels, affine
// weight/bias.


#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"
#include "project_ext.h"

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

// Sum of v over the 32 lanes of a warp. Butterfly (xor) pattern: after 5
// steps every lane holds the full sum, so no broadcast is needed.
__device__ __forceinline__ static float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset /= 2)
        v += __shfl_xor_sync(0xffffffff, v, offset);
    return v;
}

// v2: one warp (32 threads) per row. Block 256 = 8 warps = 8 rows.
// Lane l reads x[l], x[l+32], x[l+64], ... so the 32 lanes read 32
// consecutive floats each step: coalesced (v1 read 32 different rows).
// The row (C/32 = 8 values per lane at C = 256) stays in registers, so the
// input is read from memory once. Mean and variance are reduced across the
// warp with shuffles (registers only, no shared memory, no __syncthreads).
// Still two-pass like the reference: mean first, then sum of (x - mean)^2.
static constexpr int V2_MAX_PER_LANE = 8;  // supports C <= 256
__global__ static void layernorm_forward_kernel2(float* out, const float* inp,
                                                 const float* weight, const float* bias,
                                                 int rows, int C, float eps) {
    const int lane = threadIdx.x % 32;
    const int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (r >= rows) return;  // whole warp leaves together (same r)
    const float* x = inp + static_cast<size_t>(r) * C;
    float* y = out + static_cast<size_t>(r) * C;
    const int per_lane = C / 32;

    float v[V2_MAX_PER_LANE];
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < V2_MAX_PER_LANE; k++) {
        if (k < per_lane) { v[k] = x[lane + 32 * k]; sum += v[k]; }
    }
    const float mean = warp_sum(sum) / static_cast<float>(C);

    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < V2_MAX_PER_LANE; k++) {
        if (k < per_lane) { const float d = v[k] - mean; sq += d * d; }
    }
    const float rstd = 1.0f / sqrtf(warp_sum(sq) / static_cast<float>(C) + eps);

#pragma unroll
    for (int k = 0; k < V2_MAX_PER_LANE; k++) {
        if (k < per_lane) {
            const int c = lane + 32 * k;
            y[c] = (v[k] - mean) * rstd * weight[c] + bias[c];
        }
    }
}

// v3: one block per row, one thread per value (block = C = 256 threads,
// 8 warps). Each warp reduces with shuffles, then the 8 warp sums meet in
// shared memory, which needs __syncthreads(). The question it answers: is a
// whole block per row worth the extra synchronisation at C = 256? (Only
// 1024 blocks of 256 threads, and two block-wide barriers per reduction.)
__device__ __forceinline__ static float block_sum(float v, float* shared /* [32] */) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    v = warp_sum(v);
    if (lane == 0) shared[warp] = v;
    __syncthreads();
    float total = 0.0f;
    for (int w = 0; w < static_cast<int>(blockDim.x / 32); w++) total += shared[w];
    __syncthreads();  // shared[] is reused by the next call
    return total;
}

__global__ static void layernorm_forward_kernel3(float* out, const float* inp,
                                                 const float* weight, const float* bias,
                                                 int rows, int C, float eps) {
    __shared__ float shared[32];
    const int r = blockIdx.x;
    const int c = threadIdx.x;
    const float xv = inp[static_cast<size_t>(r) * C + c];
    const float mean = block_sum(xv, shared) / static_cast<float>(C);
    const float d = xv - mean;
    const float rstd = 1.0f / sqrtf(block_sum(d * d, shared) / static_cast<float>(C) + eps);
    out[static_cast<size_t>(r) * C + c] = d * rstd * weight[c] + bias[c];
}

// Launch settings per version, in one place: the launcher and
// layernorm_kernel_info (used by the bench for occupancy) both read them.
static constexpr int V1_BLOCK = 128;
static constexpr int V2_BLOCK = 256;  // 8 warps = 8 rows per block
// V3 block = C (one thread per value)

[[noreturn]] static void unknown_version(int version) {
    std::cerr << "layernorm_forward: unknown version " << version << std::endl;
    std::exit(1);
}

void layernorm_forward_stream(const int version, float* d_out, const float* d_inp,
                               const float* d_weight, const float* d_bias,
                               const int rows, const int C, const float eps,
                        cudaStream_t stream) {
    switch (version) {
        case 1: {
            const int block = V1_BLOCK;
            const int grid = (rows + block - 1) / block;
            layernorm_forward_kernel<<<grid, block, 0, stream>>>(d_out, d_inp, d_weight, d_bias, rows, C, eps);
            break;
        }
        case 2: {
            if (C % 32 != 0 || C > 32 * V2_MAX_PER_LANE) {
                std::cerr << "layernorm v2 needs C % 32 == 0 and C <= " << 32 * V2_MAX_PER_LANE << std::endl;
                std::exit(1);
            }
            const int block = V2_BLOCK;
            const int rows_per_block = block / 32;
            const int grid = (rows + rows_per_block - 1) / rows_per_block;
            layernorm_forward_kernel2<<<grid, block, 0, stream>>>(d_out, d_inp, d_weight, d_bias, rows, C, eps);
            break;
        }
        case 3: {
            if (C % 32 != 0 || C > 1024) {
                std::cerr << "layernorm v3 needs C % 32 == 0 and C <= 1024" << std::endl;
                std::exit(1);
            }
            layernorm_forward_kernel3<<<rows, C, 0, stream>>>(d_out, d_inp, d_weight, d_bias, rows, C, eps);
            break;
        }
        default:
            unknown_version(version);
    }
    CUDA_CHECK(cudaGetLastError());
}

// The required launcher (project.h): unchanged signature, default stream.
void layernorm_forward(const int version, float* d_out, const float* d_inp,
                        const float* d_weight, const float* d_bias,
                        const int rows, const int C, const float eps) {
    layernorm_forward_stream(version, d_out, d_inp, d_weight, d_bias, rows, C, eps, 0);
}

void layernorm_kernel_info(int version, const void** func, int* block, size_t* smem) {
    switch (version) {
        case 1: *func = reinterpret_cast<const void*>(layernorm_forward_kernel); *block = V1_BLOCK; *smem = 0; return;
        case 2: *func = reinterpret_cast<const void*>(layernorm_forward_kernel2); *block = V2_BLOCK; *smem = 0; return;
        case 3: *func = reinterpret_cast<const void*>(layernorm_forward_kernel3); *block = 256; *smem = 0; return;  // block = C in the tests
        default: unknown_version(version);
    }
}
