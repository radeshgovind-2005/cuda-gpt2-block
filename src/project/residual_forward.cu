
#include <cuda_runtime.h>
#include <cstdlib>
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

// Launch settings per version, in one place: the launcher and
// residual_kernel_info (used by the bench for occupancy) both read them.
static constexpr int V1_BLOCK = 256;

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
        default: unknown_version(version);
    }
}
