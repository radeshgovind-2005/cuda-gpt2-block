
#include <cuda_runtime.h>
#include <cstdlib>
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

// Launch settings per version, in one place: the launcher and
// gelu_kernel_info (used by the bench for occupancy) both read them.
static constexpr int V1_BLOCK = 256;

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
        default: unknown_version(version);
    }
}
