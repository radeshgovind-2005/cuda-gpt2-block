
#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"

// v1: one thread per element, out[i] = a[i] + b[i]. Same layout as GELU v1:
// coalesced loads of a and b, one coalesced store. There is almost no math,
// so this kernel is limited by memory traffic (12 bytes moved per element).
__global__ static void residual_forward_kernel(float* out, const float* a, const float* b, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = a[i] + b[i];
}


void residual_forward(const int version, float* d_out, const float* d_a, const float* d_b, const int N) {
    constexpr int block = 256; // TODO: test with other values
    const int grid = (N + block - 1) / block;

    switch (version) {
        case 1:
            residual_forward_kernel<<<grid, block>>>(d_out, d_a, d_b, N);
            break;

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());

}
