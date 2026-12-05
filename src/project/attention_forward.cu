// Attention forward: causal multi-head scaled-dot-product self-attention
// core (GPT-2 style), operating on already-projected Q/K/V (the QKV
// projection itself is a cuBLAS linear layer -- see
// common/cublas_linear.cu -- not part of this kernel).
//
// q, k, v, out: [B, T, NH, HS] contiguous (== [B, T, C] with C = NH*HS).
//
// This is the centerpiece kernel of the project

#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"
#include "project_ext.h"

#define MAX_T 256  // must be >= the T used at launch; bump if you need a longer sequence

__global__ static void attention_forward_kernel(float* out, const float* q, const float* k,
                                           const float* v, int B, int T, int NH, int HS) {
    // v1: one thread per (b, h, t) query row: B*NH*T = 4096 threads.
    // Each thread does exactly what attention_forward_cpu does for one row:
    // 1) scores[t2] = dot(q_t, k_t2) / sqrt(HS) for every t2 <= t (causal),
    // 2) softmax over those scores (max, exp + sum, divide),
    // 3) out_t = sum over t2 of scores[t2] * v_t2.
    // Weak points (v2 targets them): scores[] (1 KB per thread) is indexed
    // with a runtime value, so it lives in slow "local" memory, not registers;
    // every thread re-reads the same K and V rows from global memory; and
    // threads with small t finish early while large-t threads keep working.
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * NH * T) return;
    const int t = idx % T;
    const int h = (idx / T) % NH;
    const int b = idx / (T * NH);
    const int C = NH * HS;
    const float scale = 1.0f / sqrtf(static_cast<float>(HS));

    // Row (b, t), head h starts at ((b*T + t) * C + h*HS) in q, k, v and out.
    const float* qt = q + (static_cast<size_t>(b) * T + t) * C + h * HS;
    float scores[MAX_T];

    float maxv = -1e30f;
    for (int t2 = 0; t2 <= t; t2++) {
        const float* kt2 = k + (static_cast<size_t>(b) * T + t2) * C + h * HS;
        float dot = 0.0f;
        for (int s = 0; s < HS; s++) dot += qt[s] * kt2[s];
        dot *= scale;
        scores[t2] = dot;
        maxv = fmaxf(maxv, dot);
    }
    float sum = 0.0f;
    for (int t2 = 0; t2 <= t; t2++) {
        const float e = expf(scores[t2] - maxv);
        scores[t2] = e;
        sum += e;
    }
    for (int t2 = 0; t2 <= t; t2++) scores[t2] /= sum;

    float* ot = out + (static_cast<size_t>(b) * T + t) * C + h * HS;
    for (int s = 0; s < HS; s++) {
        float acc = 0.0f;
        for (int t2 = 0; t2 <= t; t2++)
            acc += scores[t2] * v[(static_cast<size_t>(b) * T + t2) * C + h * HS + s];
        ot[s] = acc;
    }
}

// Launch settings per version, in one place: the launcher and
// attention_kernel_info (used by the bench for occupancy) both read them.
static constexpr int V1_BLOCK = 128;

[[noreturn]] static void unknown_version(int version) {
    std::cerr << "attention_forward: unknown version " << version << std::endl;
    std::exit(1);
}

void attention_forward_stream(const int version, float* d_out, const float* d_q, const float* d_k,
                               const float* d_v, const int B, const int T, const int NH, const int HS,
                        cudaStream_t stream) {
    if (T > MAX_T) {
        std::cerr << "attention_forward: T=" << T << " exceeds MAX_T=" << MAX_T
                  << ", bump MAX_T in attention_forward.cu" << std::endl;
        std::exit(1);
    }
    switch (version) {
        case 1: {
            const int block = V1_BLOCK;
            const int grid = (B * NH * T + block - 1) / block;
            attention_forward_kernel<<<grid, block, 0, stream>>>(d_out, d_q, d_k, d_v, B, T, NH, HS);
            break;
        }
        default:
            unknown_version(version);
    }
    CUDA_CHECK(cudaGetLastError());
}

// The required launcher (project.h): unchanged signature, default stream.
void attention_forward(const int version, float* d_out, const float* d_q, const float* d_k,
                        const float* d_v, const int B, const int T, const int NH, const int HS) {
    attention_forward_stream(version, d_out, d_q, d_k, d_v, B, T, NH, HS, 0);
}

void attention_kernel_info(int version, const void** func, int* block, size_t* smem) {
    switch (version) {
        case 1: *func = reinterpret_cast<const void*>(attention_forward_kernel); *block = V1_BLOCK; *smem = 0; return;
        default: unknown_version(version);
    }
}
