// Extensions to the kit's project.h (added in PR 0.6). project.h is unchanged.
//
// *_forward_stream: the same launcher with a trailing CUDA stream, so the
//   pipeline can use other streams or CUDA Graph capture (Phase 2). The
//   required *_forward launchers call these with stream 0.
// *_kernel_info: the kernel and launch settings a version uses, so the bench
//   can compute theoretical occupancy without copying launch settings.
#pragma once
#include <cstddef>
#include <cuda_runtime.h>

void gelu_forward_stream(int version, float* d_out, const float* d_inp, int N, cudaStream_t stream);

void residual_forward_stream(int version, float* d_out, const float* d_a, const float* d_b, int N,
                             cudaStream_t stream);

void layernorm_forward_stream(int version, float* d_out, const float* d_inp,
                              const float* d_weight, const float* d_bias,
                              int rows, int C, float eps, cudaStream_t stream);

void softmax_forward_stream(int version, float* d_out, const float* d_inp, int rows, int C,
                            cudaStream_t stream);

void attention_forward_stream(int version, float* d_out, const float* d_q, const float* d_k,
                              const float* d_v, int B, int T, int NH, int HS, cudaStream_t stream);

void gelu_kernel_info(int version, const void** func, int* block, size_t* smem);
void residual_kernel_info(int version, const void** func, int* block, size_t* smem);
void layernorm_kernel_info(int version, const void** func, int* block, size_t* smem);
void softmax_kernel_info(int version, const void** func, int* block, size_t* smem);
void attention_kernel_info(int version, const void** func, int* block, size_t* smem);

// Fused residual + LayerNorm (added in PR 11, pipeline variant 3):
//   resid_out = a + b;   ln_out = LayerNorm(resid_out) with weight, bias.
// Both outputs are written: the block needs resid_out again for its last
// residual. Same result as residual_forward then layernorm_forward.
void residual_layernorm_forward(int version, float* d_resid_out, float* d_ln_out,
                                const float* d_a, const float* d_b,
                                const float* d_weight, const float* d_bias,
                                int rows, int C, float eps);
void residual_layernorm_forward_stream(int version, float* d_resid_out, float* d_ln_out,
                                       const float* d_a, const float* d_b,
                                       const float* d_weight, const float* d_bias,
                                       int rows, int C, float eps, cudaStream_t stream);
