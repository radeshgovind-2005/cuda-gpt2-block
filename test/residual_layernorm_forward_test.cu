// Test for the fused residual + LayerNorm kernel (PR 11). Not a starter-kit
// test: it follows the kit's test layout and the PR 0.5 hardening (NaN fill,
// non-finite count, sync check). The oracle is the kit's CPU chain:
// residual_forward_cpu, then layernorm_forward_cpu on its output.

#include <cstdio>
#include <gtest/gtest.h>

#include "project.h"
#include "project_ext.h"
#include "rng.h"
#include "reference.h"
#include "check_ext.h"

static void residual_layernorm_forward_test(const int version) {
    constexpr int B = 8, T = 128, C = 256; // the pipeline's sizes
    constexpr int rows = B * T;
    constexpr int N = rows * C;
    constexpr float eps = 1e-5f;
    // Keep the test inputs reproducible; the fixed seed is intentional.
    std::srand(1234); // NOLINT(cert-msc51-cpp)

    auto* h_a = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_b = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_w = static_cast<float*>(std::malloc(C * sizeof(float)));
    auto* h_bias = static_cast<float*>(std::malloc(C * sizeof(float)));
    auto* h_resid = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_ln = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_ref_resid = static_cast<float*>(std::malloc(N * sizeof(float)));
    auto* h_ref_ln = static_cast<float*>(std::malloc(N * sizeof(float)));
    fill_random(h_a, N, -1.0f, 1.0f);
    fill_random(h_b, N, -1.0f, 1.0f);
    fill_random(h_w, C, 0.5f, 1.5f);
    fill_random(h_bias, C, -0.5f, 0.5f);
    residual_forward_cpu(h_ref_resid, h_a, h_b, N);
    layernorm_forward_cpu(h_ref_ln, h_ref_resid, h_w, h_bias, rows, C, eps);

    float *d_a, *d_b, *d_w, *d_bias, *d_resid, *d_ln;
    CUDA_CHECK(cudaMalloc(&d_a, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w, C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bias, C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_resid, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ln, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_a, h_a, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, N * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w, C * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias, h_bias, C * sizeof(float), cudaMemcpyHostToDevice));

    // Both outputs are checked: a kernel that skips either write must FAIL.
    fill_nan_device(d_resid, N);
    fill_nan_device(d_ln, N);
    residual_layernorm_forward(version, d_resid, d_ln, d_a, d_b, d_w, d_bias, rows, C, eps);
    EXPECT_TRUE(sync_ok());
    CUDA_CHECK(cudaMemcpy(h_resid, d_resid, N * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ln, d_ln, N * sizeof(float), cudaMemcpyDeviceToHost));
    EXPECT_EQ(count_nonfinite(h_resid, N), 0u);
    EXPECT_EQ(count_nonfinite(h_ln, N), 0u);
    EXPECT_TRUE(check_tensor(h_resid, h_ref_resid, N, 1e-4f, "residual_layernorm_forward (resid)"));
    EXPECT_TRUE(check_tensor(h_ln, h_ref_ln, N, 1e-3f, "residual_layernorm_forward (ln)"));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    constexpr int reps = 100;
    cudaEventRecord(start);
    for (int i = 0; i < reps; i++)
        residual_layernorm_forward(version, d_resid, d_ln, d_a, d_b, d_w, d_bias, rows, C, eps);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    printf("version %d: %.4f ms/launch (avg over %d)\n", version, ms / static_cast<float>(reps), reps);

    std::free(h_a); std::free(h_b); std::free(h_w); std::free(h_bias);
    std::free(h_resid); std::free(h_ln); std::free(h_ref_resid); std::free(h_ref_ln);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_w); cudaFree(d_bias); cudaFree(d_resid); cudaFree(d_ln);
}

TEST(ResidualLayernormForward, V1) {
    constexpr auto version = 1;
    residual_layernorm_forward_test(version);
}
