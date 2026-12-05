// Softmax forward: numerically-stable row-wise softmax. Sized in the
// standalone test below to match one attention head's score-matrix row
// shape (rows = B*NH*T, C = T) so the benchmark number is representative
// of what this op costs inside the actual attention computation.

#include <cuda_runtime.h>
#include <cmath>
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

__device__ __forceinline__ static float warp_max(float v) {
    for (int offset = 16; offset > 0; offset /= 2)
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, offset));
    return v;
}
__device__ __forceinline__ static float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset /= 2)
        v += __shfl_xor_sync(0xffffffff, v, offset);
    return v;
}

// v2: one warp per row (C = T = 128, so 4 values per lane). Block 256 =
// 8 rows. Same idea as LayerNorm v2: lanes read neighbouring floats
// (coalesced), the row stays in registers (read once, written once), and
// max and sum are reduced with warp shuffles. Still three steps: max,
// exp + sum, divide; but steps 2 and 3 work on registers, not memory.
static constexpr int V2_MAX_PER_LANE = 8;  // supports C <= 256
__global__ static void softmax_forward_kernel2(float* out, const float* inp, int rows, int C) {
    const int lane = threadIdx.x % 32;
    const int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (r >= rows) return;
    const float* x = inp + static_cast<size_t>(r) * C;
    float* y = out + static_cast<size_t>(r) * C;
    const int per_lane = C / 32;

    float v[V2_MAX_PER_LANE];
    float maxv = -INFINITY;
#pragma unroll
    for (int k = 0; k < V2_MAX_PER_LANE; k++)
        if (k < per_lane) { v[k] = x[lane + 32 * k]; maxv = fmaxf(maxv, v[k]); }
    maxv = warp_max(maxv);

    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < V2_MAX_PER_LANE; k++)
        if (k < per_lane) { v[k] = expf(v[k] - maxv); sum += v[k]; }
    const float inv = 1.0f / warp_sum(sum);

#pragma unroll
    for (int k = 0; k < V2_MAX_PER_LANE; k++)
        if (k < per_lane) y[lane + 32 * k] = v[k] * inv;
}

// v3: online softmax (Milakov & Gimelshein, 2018), one warp per row.
// One read pass keeps a running max m and a running sum s of exp(x - m).
// When a larger value arrives, the old sum is rescaled: s = s*exp(m_old -
// m_new) + exp(x - m_new). Then lanes merge their (m, s) pairs with the same
// rule, and a second pass writes exp(x - m) / s.
// It needs no registers for the row, so it works for any C; the price is
// reading the input twice (once to reduce, once to write).
__global__ static void softmax_forward_kernel3(float* out, const float* inp, int rows, int C) {
    const int lane = threadIdx.x % 32;
    const int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (r >= rows) return;
    const float* x = inp + static_cast<size_t>(r) * C;
    float* y = out + static_cast<size_t>(r) * C;

    float m = -INFINITY, s = 0.0f;
    for (int c = lane; c < C; c += 32) {
        const float xv = x[c];
        const float m_new = fmaxf(m, xv);
        s = s * expf(m - m_new) + expf(xv - m_new);
        m = m_new;
    }
    // Merge (m, s) across the warp.
    for (int offset = 16; offset > 0; offset /= 2) {
        const float m_o = __shfl_xor_sync(0xffffffff, m, offset);
        const float s_o = __shfl_xor_sync(0xffffffff, s, offset);
        const float m_new = fmaxf(m, m_o);
        s = s * expf(m - m_new) + s_o * expf(m_o - m_new);
        m = m_new;
    }
    const float inv = 1.0f / s;
    for (int c = lane; c < C; c += 32) y[c] = expf(x[c] - m) * inv;
}

// Launch settings per version, in one place: the launcher and
// softmax_kernel_info (used by the bench for occupancy) both read them.
static constexpr int V1_BLOCK = 128;
static constexpr int V2_BLOCK = 256;  // 8 warps = 8 rows per block
static constexpr int V3_BLOCK = 256;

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
        case 2: {
            if (C % 32 != 0 || C > 32 * V2_MAX_PER_LANE) {
                std::cerr << "softmax v2 needs C % 32 == 0 and C <= " << 32 * V2_MAX_PER_LANE << std::endl;
                std::exit(1);
            }
            const int grid = (rows + V2_BLOCK / 32 - 1) / (V2_BLOCK / 32);
            softmax_forward_kernel2<<<grid, V2_BLOCK, 0, stream>>>(d_out, d_inp, rows, C);
            break;
        }
        case 3: {
            const int grid = (rows + V3_BLOCK / 32 - 1) / (V3_BLOCK / 32);
            softmax_forward_kernel3<<<grid, V3_BLOCK, 0, stream>>>(d_out, d_inp, rows, C);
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
        case 2: *func = reinterpret_cast<const void*>(softmax_forward_kernel2); *block = V2_BLOCK; *smem = 0; return;
        case 3: *func = reinterpret_cast<const void*>(softmax_forward_kernel3); *block = V3_BLOCK; *smem = 0; return;
        default: unknown_version(version);
    }
}
