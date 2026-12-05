
#include <cuda_runtime.h>
#include <cstdlib>
#include <cassert>
#include <cstdint>
#include <iostream>
#include "project.h"
#include "project_ext.h"

// v1: one thread per element, out[i] = a[i] + b[i]. Same layout as GELU v1:
// coalesced loads of a and b, one coalesced store. There is almost no math,
// so this kernel is limited by memory traffic (12 bytes moved per element).
__global__ static void residual_forward_kernel(float* out, const float* a, const float* b, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = a[i] + b[i];
}

// v2: float4 loads/stores + grid-stride loop, same scheme as GELU v2
// (see gelu_forward.cu): 2 x LDG.E.128 + 1 x STG.E.128 per 4 elements,
// and a scalar tail for N % 4.
__global__ static void residual_forward_kernel2(float* out, const float* a, const float* b, int N) {
    const int n4 = N / 4;
    const float4* a4 = reinterpret_cast<const float4*>(a);
    const float4* b4 = reinterpret_cast<const float4*>(b);
    float4* out4 = reinterpret_cast<float4*>(out);
    const int start = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = start; i < n4; i += stride) {
        const float4 x = a4[i], y = b4[i];
        out4[i] = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
    }
    for (int i = 4 * n4 + start; i < N; i += stride) out[i] = a[i] + b[i];
}

// Launch settings per version, in one place: the launcher and
// residual_kernel_info (used by the bench for occupancy) both read them.
static constexpr int V1_BLOCK = 256;
static constexpr int V2_BLOCK = 256;

// Grid for grid-stride kernels: enough blocks to fill every SM, no more
// than the work needs. (Same helper as in gelu_forward.cu.)
static int stride_grid(int work_items, int block, int blocks_per_sm) {
    static int sms = 0;
    if (sms == 0) cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    const int needed = (work_items + block - 1) / block;
    const int full = sms * blocks_per_sm;
    return needed < full ? (needed > 0 ? needed : 1) : full;
}

[[noreturn]] static void unknown_version(int version) {
    std::cerr << "residual_forward: unknown version " << version << std::endl;
    std::exit(1);
}

void residual_forward_stream(const int version, float* d_out, const float* d_a, const float* d_b, const int N,
                        cudaStream_t stream) {
    switch (version) {
        case 1: {
            const int block = V1_BLOCK;
            const int grid = (N + block - 1) / block;
            residual_forward_kernel<<<grid, block, 0, stream>>>(d_out, d_a, d_b, N);
            break;
        }
        case 2: {
#ifdef CHECK
            assert(reinterpret_cast<uintptr_t>(d_out) % 16 == 0 && reinterpret_cast<uintptr_t>(d_a) % 16 == 0 &&
                   reinterpret_cast<uintptr_t>(d_b) % 16 == 0);
#endif
            const int block = V2_BLOCK;
            const int grid = stride_grid(N / 4, block, 1536 / block);
            residual_forward_kernel2<<<grid, block, 0, stream>>>(d_out, d_a, d_b, N);
            break;
        }
        default:
            unknown_version(version);
    }
    CUDA_CHECK(cudaGetLastError());
}

// The required launcher (project.h): unchanged signature, default stream.
void residual_forward(const int version, float* d_out, const float* d_a, const float* d_b, const int N) {
    residual_forward_stream(version, d_out, d_a, d_b, N, 0);
}

void residual_kernel_info(int version, const void** func, int* block, size_t* smem) {
    switch (version) {
        case 1: *func = reinterpret_cast<const void*>(residual_forward_kernel); *block = V1_BLOCK; *smem = 0; return;
        case 2: *func = reinterpret_cast<const void*>(residual_forward_kernel2); *block = V2_BLOCK; *smem = 0; return;
        default: unknown_version(version);
    }
}
