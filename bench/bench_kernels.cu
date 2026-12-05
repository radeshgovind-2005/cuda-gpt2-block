// Kernel benchmark (PR 0.6). Times one op/version and prints CSV rows.
//
// Usage: bench_kernels <op> <version> [cpu|warm|cold|all] [K] [R]
//   op: gelu | residual | layernorm | softmax | attention | copy
//   defaults: all, K = 11 samples, R = 100 launches per warm sample
//
// Gate: before any timing, the GPU output is checked exactly as the tests do
// (NaN fill, sync, non-finite count, check_tensor at the test's tolerance).
// If it fails, the bench prints FAIL and writes no rows.
//
// stdout: CSV rows only (sha,node,date,op,version,mode,R,K,median_ms,min_ms,max_ms,bytes,gbps)
// stderr: human-readable info (sizes, occupancy, FLOP rate).
//
// "copy" is a calibration op, not a project kernel: out[i] = inp[i] on
// 1 GiB (cold) or 4 MiB (warm). Its GB/s must match results/ceilings.csv,
// which checks this program's timing and byte arithmetic.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <functional>
#include <string>
#include <vector>
#include <unistd.h>
#include <cuda_runtime.h>

#include "project.h"
#include "project_ext.h"
#include "check_ext.h"
#include "reference.h"
#include "rng.h"

// ---------------------------------------------------------------------------
// One op = host data + CPU reference + GPU launch + byte count.
struct Op {
    std::string name;
    size_t n_out = 0;                // floats checked
    float tol = 0;
    double bytes = 0;                // minimum bytes moved per launch
    double flops = 0;                // 0 = not reported
    float* d_out = nullptr;
    std::vector<float> h_ref;
    std::function<void()> cpu;       // runs the CPU reference into h_ref
    std::function<void(int)> gpu;    // launches version v on stream 0
    std::function<void(int, const void**, int*, size_t*)> info;  // may be empty
    std::string sizes;
};

static float* to_device(const std::vector<float>& h) {
    float* d;
    cudaMalloc(&d, h.size() * sizeof(float));
    cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice);
    return d;
}
static std::vector<float> rnd(size_t n, float lo, float hi) {
    std::vector<float> v(n);
    fill_random(v.data(), static_cast<int>(n), lo, hi);
    return v;
}

// Calibration kernel for the "copy" op: the same float4 grid-stride copy as
// tools/probe/ceilings.cu, so the two GB/s numbers must agree.
__global__ static void copy_kernel(float4* out, const float4* inp, size_t n4) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n4; i += size_t(gridDim.x) * blockDim.x)
        out[i] = inp[i];
}

// Sizes, seed and input ranges copy the matching test/*_test.cu file.
// Fills op in place: the lambdas capture &op, so op must not move afterwards.
static void make_op(Op& op, const std::string& name, bool warm_copy) {
    std::srand(1234);  // NOLINT(cert-msc51-cpp): same seed as the tests
    op.name = name;
    if (name == "gelu") {
        const int N = 1 << 20;
        auto inp = rnd(N, -3.0f, 3.0f);
        float* d_inp = to_device(inp);
        cudaMalloc(&op.d_out, N * sizeof(float));
        op.n_out = N; op.tol = 1e-3f; op.bytes = 4.0 * (N + N);
        op.h_ref.resize(N);
        op.cpu = [=, &op]() { gelu_forward_cpu(op.h_ref.data(), inp.data(), N); };
        op.gpu = [=, &op](int v) { gelu_forward(v, op.d_out, d_inp, N); };
        op.info = gelu_kernel_info;
        op.sizes = "N=" + std::to_string(N);
    } else if (name == "residual") {
        const int N = 1 << 20;
        auto a = rnd(N, -2.0f, 2.0f), b = rnd(N, -2.0f, 2.0f);
        float *d_a = to_device(a), *d_b = to_device(b);
        cudaMalloc(&op.d_out, N * sizeof(float));
        op.n_out = N; op.tol = 1e-4f; op.bytes = 4.0 * (2.0 * N + N);
        op.h_ref.resize(N);
        op.cpu = [=, &op]() { residual_forward_cpu(op.h_ref.data(), a.data(), b.data(), N); };
        op.gpu = [=, &op](int v) { residual_forward(v, op.d_out, d_a, d_b, N); };
        op.info = residual_kernel_info;
        op.sizes = "N=" + std::to_string(N);
    } else if (name == "layernorm") {
        const int B = 8, T = 128, C = 256, rows = B * T, N = rows * C;
        const float eps = 1e-5f;
        auto inp = rnd(N, -2.0f, 2.0f), w = rnd(C, 0.5f, 1.5f), bi = rnd(C, -0.5f, 0.5f);
        float *d_inp = to_device(inp), *d_w = to_device(w), *d_b = to_device(bi);
        cudaMalloc(&op.d_out, N * sizeof(float));
        op.n_out = N; op.tol = 1e-3f; op.bytes = 4.0 * (2.0 * rows * C + 2.0 * C);
        op.h_ref.resize(N);
        op.cpu = [=, &op]() { layernorm_forward_cpu(op.h_ref.data(), inp.data(), w.data(), bi.data(), rows, C, eps); };
        op.gpu = [=, &op](int v) { layernorm_forward(v, op.d_out, d_inp, d_w, d_b, rows, C, eps); };
        op.info = layernorm_kernel_info;
        op.sizes = "rows=" + std::to_string(rows) + " C=" + std::to_string(C);
    } else if (name == "softmax") {
        const int B = 8, T = 128, NH = 4, rows = B * NH * T, C = T, N = rows * C;
        auto inp = rnd(N, -3.0f, 3.0f);
        float* d_inp = to_device(inp);
        cudaMalloc(&op.d_out, N * sizeof(float));
        op.n_out = N; op.tol = 1e-3f; op.bytes = 4.0 * (2.0 * rows * C);
        op.h_ref.resize(N);
        op.cpu = [=, &op]() { softmax_forward_cpu(op.h_ref.data(), inp.data(), rows, C); };
        op.gpu = [=, &op](int v) { softmax_forward(v, op.d_out, d_inp, rows, C); };
        op.info = softmax_kernel_info;
        op.sizes = "rows=" + std::to_string(rows) + " C=" + std::to_string(C);
    } else if (name == "attention") {
        const int B = 8, T = 128, NH = 4, HS = 64, C = NH * HS, N = B * T * C;
        auto q = rnd(N, -1.0f, 1.0f), k = rnd(N, -1.0f, 1.0f), vv = rnd(N, -1.0f, 1.0f);
        float *d_q = to_device(q), *d_k = to_device(k), *d_v = to_device(vv);
        cudaMalloc(&op.d_out, N * sizeof(float));
        op.n_out = N; op.tol = 1e-3f; op.bytes = 4.0 * (3.0 * B * T * C + 1.0 * B * T * C);
        op.flops = 4.0 * B * NH * HS * (T * (T + 1) / 2.0);
        op.h_ref.resize(N);
        op.cpu = [=, &op]() { attention_forward_cpu(op.h_ref.data(), q.data(), k.data(), vv.data(), B, T, NH, HS); };
        op.gpu = [=, &op](int v) { attention_forward(v, op.d_out, d_q, d_k, d_v, B, T, NH, HS); };
        op.info = attention_kernel_info;
        op.sizes = "B=" + std::to_string(B) + " T=" + std::to_string(T) + " NH=" + std::to_string(NH) + " HS=" + std::to_string(HS);
    } else if (name == "copy") {
        const size_t N = warm_copy ? (size_t(4) << 20) / 4 : (size_t(1) << 30) / 4;
        auto inp = rnd(N, -1.0f, 1.0f);
        float* d_inp = to_device(inp);
        cudaMalloc(&op.d_out, N * sizeof(float));
        op.n_out = N; op.tol = 1e-6f; op.bytes = 4.0 * (2.0 * N);
        op.h_ref.resize(N);
        op.cpu = [=, &op]() { std::copy(inp.begin(), inp.end(), op.h_ref.begin()); };
        op.gpu = [=, &op](int) {
            copy_kernel<<<58 * 8, 256>>>(reinterpret_cast<float4*>(op.d_out), reinterpret_cast<const float4*>(d_inp), N / 4);
        };
        op.sizes = "N=" + std::to_string(N) + (warm_copy ? " (4 MiB, warm)" : " (1 GiB, cold)");
    } else {
        std::fprintf(stderr, "unknown op %s\n", name.c_str());
        std::exit(2);
    }
}

// ---------------------------------------------------------------------------
// Timing helpers. Every sample list gives median, min, max.
struct Stats { double med, min, max; };
static Stats stats(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return {v[v.size() / 2], v.front(), v.back()};
}

__global__ static void scratch_write(float* p, size_t n, float val) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        p[i] = val;
}

static std::string header_info() {
    std::string sha = "unknown";
    std::ifstream f("GIT_SHA");
    if (f) std::getline(f, sha);
    char host[256] = {0};
    gethostname(host, sizeof(host) - 1);
    char date[32];
    std::time_t now = std::time(nullptr);
    std::strftime(date, sizeof(date), "%Y-%m-%dT%H:%M:%S", std::localtime(&now));
    return sha + "," + host + "," + date;
}

static void row(const std::string& prefix, const Op& op, int version, const char* mode,
                int R, int K, Stats s) {
    const double gbps = op.bytes / (s.med * 1e6);
    std::printf("%s,%s,%d,%s,%d,%d,%.6f,%.6f,%.6f,%.0f,%.2f\n", prefix.c_str(), op.name.c_str(),
                version, mode, R, K, s.med, s.min, s.max, op.bytes, gbps);
    std::fprintf(stderr, "  %-5s median %.4f ms  [min %.4f, max %.4f]  %.1f GB/s", mode, s.med, s.min, s.max, gbps);
    if (op.flops > 0) std::fprintf(stderr, "  %.1f GFLOP/s", op.flops / (s.med * 1e6));
    std::fprintf(stderr, "\n");
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <op> <version> [cpu|warm|cold|all] [K] [R]\n", argv[0]);
        return 2;
    }
    const std::string name = argv[1];
    const int version = std::atoi(argv[2]);
    const std::string mode = argc > 3 ? argv[3] : "all";
    const int K = argc > 4 ? std::atoi(argv[4]) : 11;
    const int R = argc > 5 ? std::atoi(argv[5]) : 100;
    if (mode != "cpu" && mode != "warm" && mode != "cold" && mode != "all") {
        std::fprintf(stderr, "mode must be cpu|warm|cold|all\n");
        return 2;
    }
    // copy: warm uses 4 MiB (fits in L2), cold uses 1 GiB, so pick one.
    if (name == "copy" && mode == "all") {
        std::fprintf(stderr, "copy: give warm or cold\n");
        return 2;
    }
    const std::string prefix = header_info();
    Op op;
    make_op(op, name, mode == "warm");
    std::fprintf(stderr, "bench %s v%d  %s  K=%d R=%d\n", name.c_str(), version, op.sizes.c_str(), K, R);

    // Gate: the same check as the tests.
    op.cpu();
    fill_nan_device(op.d_out, op.n_out);
    op.gpu(version);
    std::vector<float> h_out(op.n_out);
    const bool synced = sync_ok();
    cudaMemcpy(h_out.data(), op.d_out, op.n_out * sizeof(float), cudaMemcpyDeviceToHost);
    const size_t bad = count_nonfinite(h_out.data(), op.n_out);
    // check_tensor prints its PASS/FAIL line to stdout; send it to stderr so
    // stdout stays pure CSV.
    std::fflush(stdout);
    const int saved_stdout = dup(1);
    dup2(2, 1);
    const bool ok = synced && bad == 0 &&
        check_tensor(h_out.data(), op.h_ref.data(), static_cast<int>(op.n_out), op.tol, name.c_str());
    std::fflush(stdout);
    dup2(saved_stdout, 1);
    close(saved_stdout);
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s v%d did not pass the gate (sync %s, %zu non-finite); no rows written\n",
                     name.c_str(), version, synced ? "ok" : "error", bad);
        return 1;
    }

    // Theoretical occupancy (replaces nvprof's achieved occupancy).
    if (op.info) {
        const void* func; int block; size_t smem;
        op.info(version, &func, &block, &smem);
        int per_sm = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, func, block, smem);
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, 0);
        cudaFuncAttributes attr;
        cudaFuncGetAttributes(&attr, func);
        std::fprintf(stderr, "  occupancy: block %d, %d blocks/SM, %d of %d threads/SM (%.0f%%), %d regs, %zu B local\n",
                     block, per_sm, per_sm * block, prop.maxThreadsPerMultiProcessor,
                     100.0 * per_sm * block / prop.maxThreadsPerMultiProcessor, attr.numRegs, attr.localSizeBytes);
    }

    if (mode == "cpu" || mode == "all") {
        std::vector<double> s;
        for (int i = 0; i < K; i++) {
            auto t0 = std::chrono::steady_clock::now();
            op.cpu();
            auto t1 = std::chrono::steady_clock::now();
            s.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        row(prefix, op, version, "cpu", 1, K, stats(s));
    }

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);

    if (mode == "warm" || mode == "all") {
        std::vector<double> s;
        for (int i = 0; i < K; i++) {
            cudaEventRecord(e0);
            for (int r = 0; r < R; r++) op.gpu(version);
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms; cudaEventElapsedTime(&ms, e0, e1);
            s.push_back(ms / R);
        }
        row(prefix, op, version, "warm", R, K, stats(s));
    }

    if (mode == "cold" || mode == "all") {
        // 96 MB = 2x the 48 MB L2: writing it pushes the op's data out of L2.
        const size_t n_scratch = (size_t(96) << 20) / 4;
        float* scratch;
        cudaMalloc(&scratch, n_scratch * sizeof(float));
        std::vector<double> s;
        for (int i = 0; i < K; i++) {
            scratch_write<<<58 * 16, 256>>>(scratch, n_scratch, float(i));
            cudaEventRecord(e0);
            op.gpu(version);
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms; cudaEventElapsedTime(&ms, e0, e1);
            s.push_back(ms);
        }
        row(prefix, op, version, "cold", 1, K, stats(s));
        cudaFree(scratch);
    }

    if (!sync_ok()) {
        std::fprintf(stderr, "FAIL: CUDA error during timing\n");
        return 1;
    }
    return 0;
}
