
#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"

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

void gelu_forward(const int version, float* d_out, const float* d_inp, const int N) {
    constexpr int block = 256; // TODO: test with other values
    const int grid = (N + block - 1) / block;

    switch (version) {
        case 1:
            gelu_forward_kernel<<<grid, block>>>(d_out, d_inp, N);
            break;

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}
