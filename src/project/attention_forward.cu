// Attention forward: causal multi-head scaled-dot-product self-attention
// core (GPT-2 style), operating on already-projected Q/K/V (the QKV
// projection itself is a cuBLAS linear layer -- see
// common/cublas_linear.cu -- not part of this kernel).
//
// q, k, v, out: [B, T, NH, HS] contiguous (== [B, T, C] with C = NH*HS).
//
// This is the centerpiece kernel of the project

#include <cuda_runtime.h>
#include <cmath>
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

// v2/v3: tiled attention with shared memory. One block per
// (query tile of TILE rows, head h, batch b); 4 threads per query row, each
// owning 16 of the 64 head dimensions (dims part, part+4, part+8, ...: the
// interleaving makes the 4 threads hit 4 different shared-memory banks).
//
// Why: in v1 every thread re-read every K and V row it needed straight from
// global memory, and scores[] lived in slow local memory. Here a block loads
// one tile of K (TILE x 64 floats) into shared memory once, and all TILE
// query rows of the block reuse it, so global K/V traffic drops by ~TILE x.
// Scores live in shared memory (TILE x (T+1) floats; the +1 pads rows so the
// 8 rows a warp touches fall in different banks).
//
// Steps:
//  1) for each key tile up to the diagonal (later tiles are all masked by
//     causality and are skipped): load K tile -> each row's 4 threads compute
//     partial dot products and combine them with 2 warp shuffles -> scores.
//  2) softmax per row (4 threads per row, shuffles for max and sum).
//  3) for the same key tiles: load V tile -> accumulate p * v in registers.
// v2 = TILE 32 (128 threads), v3 = TILE 16 (64 threads); the PR measures both.
static constexpr int TILED_HS = 64;
template <int TILE>
__global__ static void attention_forward_kernel_tiled(float* out, const float* q, const float* k,
                                                      const float* v, int B, int T, int NH) {
    constexpr int HS = TILED_HS;
    constexpr int PER = HS / 4;  // 16 dims per thread
    extern __shared__ float smem[];
    float* Ks = smem;                 // [TILE][HS]
    float* Vs = Ks + TILE * HS;       // [TILE][HS]
    float* S = Vs + TILE * HS;        // [TILE][T + 1]
    const int ldS = T + 1;

    const int qt = blockIdx.x, h = blockIdx.y, b = blockIdx.z;
    const int tid = threadIdx.x, row = tid / 4, part = tid % 4;
    const int nthreads = TILE * 4;
    const int C = NH * HS;
    const int qi = qt * TILE + row;  // this thread's query position
    const float scale = 1.0f / sqrtf(static_cast<float>(HS));
    const size_t base = static_cast<size_t>(b) * T * C + h * HS;  // (b, t=0, h, d=0)

    float qr[PER];
#pragma unroll
    for (int s = 0; s < PER; s++) qr[s] = q[base + static_cast<size_t>(qi) * C + part + 4 * s];

    // 1) scores
    for (int kt = 0; kt <= qt; kt++) {
        for (int i = tid; i < TILE * HS; i += nthreads)  // coalesced: i -> (key j, dim d)
            Ks[i] = k[base + static_cast<size_t>(kt * TILE + i / HS) * C + i % HS];
        __syncthreads();
        for (int j = 0; j < TILE; j++) {
            float dot = 0.0f;
#pragma unroll
            for (int s = 0; s < PER; s++) dot += qr[s] * Ks[j * HS + part + 4 * s];
            dot += __shfl_xor_sync(0xffffffff, dot, 1);  // combine the 4 parts
            dot += __shfl_xor_sync(0xffffffff, dot, 2);
            const int kj = kt * TILE + j;
            if (part == 0) S[row * ldS + kj] = (kj <= qi) ? dot * scale : -INFINITY;
        }
        __syncthreads();  // Ks is overwritten next iteration
    }

    // 2) softmax over columns 0..qi of this row (the 4 threads share the row)
    const int ncols = (qt + 1) * TILE;
    float m = -INFINITY;
    for (int c = part; c < ncols; c += 4) m = fmaxf(m, S[row * ldS + c]);
    m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
    float sum = 0.0f;
    for (int c = part; c < ncols; c += 4) {
        const float e = (c <= qi) ? expf(S[row * ldS + c] - m) : 0.0f;
        S[row * ldS + c] = e;
        sum += e;
    }
    sum += __shfl_xor_sync(0xffffffff, sum, 1);
    sum += __shfl_xor_sync(0xffffffff, sum, 2);
    const float inv = 1.0f / sum;

    // 3) out = P x V, one V tile at a time
    float acc[PER];
#pragma unroll
    for (int s = 0; s < PER; s++) acc[s] = 0.0f;
    for (int kt = 0; kt <= qt; kt++) {
        __syncthreads();  // previous Vs fully used; also makes S writes visible
        for (int i = tid; i < TILE * HS; i += nthreads)
            Vs[i] = v[base + static_cast<size_t>(kt * TILE + i / HS) * C + i % HS];
        __syncthreads();
        for (int j = 0; j < TILE; j++) {
            const float p = S[row * ldS + kt * TILE + j];
#pragma unroll
            for (int s = 0; s < PER; s++) acc[s] += p * Vs[j * HS + part + 4 * s];
        }
    }
#pragma unroll
    for (int s = 0; s < PER; s++) out[base + static_cast<size_t>(qi) * C + part + 4 * s] = acc[s] * inv;
}

template <int TILE>
static size_t tiled_smem_bytes(int T) {
    return sizeof(float) * (2 * TILE * TILED_HS + TILE * (T + 1));
}

template <int TILE>
static void launch_tiled(float* d_out, const float* d_q, const float* d_k, const float* d_v,
                         int B, int T, int NH, int HS, cudaStream_t stream) {
    if (HS != TILED_HS || T % TILE != 0 || tiled_smem_bytes<TILE>(T) > 48 * 1024) {
        std::cerr << "attention tiled: needs HS == 64, T % " << TILE << " == 0 and <= 48 KB shared memory"
                  << std::endl;
        std::exit(1);
    }
    const dim3 grid(T / TILE, NH, B);
    attention_forward_kernel_tiled<TILE><<<grid, TILE * 4, tiled_smem_bytes<TILE>(T), stream>>>(
        d_out, d_q, d_k, d_v, B, T, NH);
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
        case 2:
            launch_tiled<32>(d_out, d_q, d_k, d_v, B, T, NH, HS, stream);
            break;
        case 3:
            launch_tiled<16>(d_out, d_q, d_k, d_v, B, T, NH, HS, stream);
            break;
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
        // Shared memory depends on T; reported for the tests' T = 128.
        case 2: *func = reinterpret_cast<const void*>(attention_forward_kernel_tiled<32>); *block = 128; *smem = tiled_smem_bytes<32>(128); return;
        case 3: *func = reinterpret_cast<const void*>(attention_forward_kernel_tiled<16>); *block = 64; *smem = tiled_smem_bytes<16>(128); return;
        default: unknown_version(version);
    }
}
