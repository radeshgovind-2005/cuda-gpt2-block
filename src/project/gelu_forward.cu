
#include <cuda_runtime.h>
#include <cstdlib>
#include <cassert>
#include <cstdint>
#include <iostream>
#include "project.h"
#include "project_ext.h"

// v1: one thread per element. Thread i computes out[i] from inp[i] only, so
// threads never need to talk to each other. Neighbouring threads read
// neighbouring floats, so each warp's loads and stores are coalesced.
// Formula and constants are copied from gelu_forward_cpu (tanh approximation),
// so the GPU and CPU results differ only by float rounding in tanhf.
__global__ static void gelu_forward_kernel(float* out, const float* inp, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {  // the last block can have threads past the end of the array
        constexpr float sqrt_2_over_pi = 0.7978845608028654f;
        const float x = inp[i];
        const float cube = 0.044715f * x * x * x;
        out[i] = 0.5f * x * (1.0f + tanhf(sqrt_2_over_pi * (x + cube)));
    }
}

// The GELU formula for one value (same constants as gelu_forward_cpu).
__device__ __forceinline__ static float gelu_one(float x) {
    constexpr float sqrt_2_over_pi = 0.7978845608028654f;
    const float cube = 0.044715f * x * x * x;
    return 0.5f * x * (1.0f + tanhf(sqrt_2_over_pi * (x + cube)));
}

// v2: float4 loads/stores + grid-stride loop.
// - float4: each thread moves 16 bytes per load instead of 4, so the GPU
//   issues 4x fewer load/store instructions for the same data (LDG.E.128).
//   Needs 16-byte-aligned pointers; cudaMalloc gives 256-byte alignment.
// - grid-stride: a fixed number of blocks (enough to fill every SM) loops
//   over the array, instead of one thread per element.
// - tail: if N is not a multiple of 4, the last N % 4 values are done one by
//   one. (The test's N = 2^20 has no tail.)
__global__ static void gelu_forward_kernel2(float* out, const float* inp, int N) {
    const int n4 = N / 4;
    const float4* in4 = reinterpret_cast<const float4*>(inp);
    float4* out4 = reinterpret_cast<float4*>(out);
    const int start = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = start; i < n4; i += stride) {
        float4 v = in4[i];
        v.x = gelu_one(v.x); v.y = gelu_one(v.y); v.z = gelu_one(v.z); v.w = gelu_one(v.w);
        out4[i] = v;
    }
    for (int i = 4 * n4 + start; i < N; i += stride) out[i] = gelu_one(inp[i]);
}

// Launch settings per version, in one place: the launcher and
// gelu_kernel_info (used by the bench for occupancy) both read them.
static constexpr int V1_BLOCK = 256;
static constexpr int V2_BLOCK = 256;

// Grid for grid-stride kernels: enough blocks to fill every SM
// (blocks_per_sm resident blocks each), but never more than the work needs.
static int stride_grid(int work_items, int block, int blocks_per_sm) {
    static int sms = 0;
    if (sms == 0) cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    const int needed = (work_items + block - 1) / block;
    const int full = sms * blocks_per_sm;
    return needed < full ? (needed > 0 ? needed : 1) : full;
}

[[noreturn]] static void unknown_version(int version) {
    std::cerr << "gelu_forward: unknown version " << version << std::endl;
    std::exit(1);
}

void gelu_forward_stream(const int version, float* d_out, const float* d_inp, const int N,
                        cudaStream_t stream) {
    switch (version) {
        case 1: {
            const int block = V1_BLOCK;
            const int grid = (N + block - 1) / block;
            gelu_forward_kernel<<<grid, block, 0, stream>>>(d_out, d_inp, N);
            break;
        }
        case 2: {
#ifdef CHECK
            assert(reinterpret_cast<uintptr_t>(d_out) % 16 == 0 && reinterpret_cast<uintptr_t>(d_inp) % 16 == 0);
#endif
            const int block = V2_BLOCK;
            const int grid = stride_grid(N / 4, block, 1536 / block);
            gelu_forward_kernel2<<<grid, block, 0, stream>>>(d_out, d_inp, N);
            break;
        }
        default:
            unknown_version(version);
    }
    CUDA_CHECK(cudaGetLastError());
}

// The required launcher (project.h): unchanged signature, default stream.
void gelu_forward(const int version, float* d_out, const float* d_inp, const int N) {
    gelu_forward_stream(version, d_out, d_inp, N, 0);
}

void gelu_kernel_info(int version, const void** func, int* block, size_t* smem) {
    switch (version) {
        case 1: *func = reinterpret_cast<const void*>(gelu_forward_kernel); *block = V1_BLOCK; *smem = 0; return;
        case 2: *func = reinterpret_cast<const void*>(gelu_forward_kernel2); *block = V2_BLOCK; *smem = 0; return;
        default: unknown_version(version);
    }
}
