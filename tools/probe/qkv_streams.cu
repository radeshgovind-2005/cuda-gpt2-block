// QKV projection alone, three ways (PR 12). The pipeline number says whether
// variant 4 is faster; this probe says why, by timing only the QKV step:
//
//   fused     one GEMM [1024 x 256] x [256 x 768]^T  (variants 0, 1, 3; without their copies)
//   fused+copies  the same GEMM, then the three strided copies that split it
//             into Q, K, V (as cudaMemcpy2DAsync on the main stream; the
//             pipeline uses the synchronous-API cudaMemcpy2D on stream 0)
//   serial    three GEMMs [1024 x 256] x [256 x 256]^T, one stream   (variant 2)
//   streams   the same three GEMMs on three non-blocking streams,
//             fork/join with events                                   (variant 4)
//
// If the three GEMMs really run at the same time, "streams" is close to one
// third of "serial" (or to "fused"). If each GEMM already fills the GPU, it
// stays close to "serial".
//
// Each number: R = 200 back-to-back repetitions timed with events on the main
// stream, K = 11 such runs; median, min, max of the per-repetition time in us.
// Usage: qkv_streams <git-sha> <out.csv>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <functional>
#include <vector>
#include <unistd.h>
#include <cuda_runtime.h>
#include "linear_forward.h"

#define CB(call) do { cublasStatus_t st_ = (call); if (st_ != CUBLAS_STATUS_SUCCESS) { \
    std::fprintf(stderr, "cuBLAS status %d at %s:%d\n", (int)st_, __FILE__, __LINE__); \
    std::exit(1); } } while (0)
#define CK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); \
    std::exit(1); } } while (0)

static const int ROWS = 1024, C = 256, K = 11, R = 200;

int main(int argc, char **argv) {
    if (argc != 3) { std::fprintf(stderr, "usage: %s <git-sha> <out.csv>\n", argv[0]); return 2; }
    const char *sha = argv[1];
    FILE *csv = std::fopen(argv[2], "a");
    if (!csv) { std::perror(argv[2]); return 1; }
    std::fseek(csv, 0, SEEK_END);
    if (std::ftell(csv) == 0) std::fprintf(csv, "sha,node,date,config,unit,R,K,median,min,max\n");
    char node[64] = "?";
    gethostname(node, sizeof node);
    char date[32];
    std::time_t now = std::time(nullptr);
    std::strftime(date, sizeof date, "%Y-%m-%dT%H:%M:%S", std::gmtime(&now));

    float *x, *w, *qkv, *q, *k, *v;
    CK(cudaMalloc(&x, ROWS * C * sizeof(float)));
    CK(cudaMalloc(&w, 3 * C * C * sizeof(float)));
    CK(cudaMalloc(&qkv, ROWS * 3 * C * sizeof(float)));
    CK(cudaMalloc(&q, ROWS * C * sizeof(float)));
    CK(cudaMalloc(&k, ROWS * C * sizeof(float)));
    CK(cudaMalloc(&v, ROWS * C * sizeof(float)));
    CK(cudaMemset(x, 0, ROWS * C * sizeof(float)));  // values do not change GEMM time
    CK(cudaMemset(w, 0, 3 * C * C * sizeof(float)));

    cudaStream_t s[3];
    cublasHandle_t h[3];
    for (int i = 0; i < 3; i++) {
        CK(cudaStreamCreateWithFlags(&s[i], cudaStreamNonBlocking));
        CB(cublasCreate(&h[i]));
        CB(cublasSetStream(h[i], s[i]));
    }
    cudaEvent_t fork, done[2], t0, t1;
    CK(cudaEventCreateWithFlags(&fork, cudaEventDisableTiming));
    for (auto &ev: done) CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));

    float *out[3] = {q, k, v};
    auto fused = [&] { linear_forward_cublas(h[0], qkv, x, w, ROWS, C, 3 * C); };
    auto fused_copies = [&] {
        fused();
        for (int i = 0; i < 3; i++)
            CK(cudaMemcpy2DAsync(out[i], C * sizeof(float), qkv + i * C, 3 * C * sizeof(float),
                                 C * sizeof(float), ROWS, cudaMemcpyDeviceToDevice, s[0]));
    };
    auto serial = [&] {
        for (int i = 0; i < 3; i++) linear_forward_cublas(h[0], out[i], x, w + i * C * C, ROWS, C, C);
    };
    auto streams = [&] {
        CK(cudaEventRecord(fork, s[0]));
        CK(cudaStreamWaitEvent(s[1], fork, 0));
        CK(cudaStreamWaitEvent(s[2], fork, 0));
        for (int i = 0; i < 3; i++) linear_forward_cublas(h[i], out[i], x, w + i * C * C, ROWS, C, C);
        CK(cudaEventRecord(done[0], s[1]));
        CK(cudaEventRecord(done[1], s[2]));
        CK(cudaStreamWaitEvent(s[0], done[0], 0));
        CK(cudaStreamWaitEvent(s[0], done[1], 0));
    };

    struct Config { const char *name; std::function<void()> run; };
    const Config configs[] = {{"qkv_fused_1gemm", fused}, {"qkv_fused_copies", fused_copies},
                              {"qkv_serial_3gemm", serial},
                              {"qkv_streams_3gemm", streams}};
    for (const Config &cfg: configs) {
        for (int i = 0; i < 10; i++) cfg.run();  // warm-up: cuBLAS init, L2
        CK(cudaDeviceSynchronize());
        std::vector<float> us(K);
        for (int r = 0; r < K; r++) {
            CK(cudaEventRecord(t0, s[0]));
            for (int i = 0; i < R; i++) cfg.run();
            CK(cudaEventRecord(t1, s[0]));
            CK(cudaEventSynchronize(t1));
            float ms;
            CK(cudaEventElapsedTime(&ms, t0, t1));
            us[r] = 1000.f * ms / R;
        }
        CK(cudaDeviceSynchronize());
        std::sort(us.begin(), us.end());
        std::printf("%-18s %8.2f us  [%.2f, %.2f]  (R=%d, K=%d)\n", cfg.name, us[K / 2], us[0], us[K - 1], R, K);
        std::fprintf(csv, "%s,%s,%s,%s,us,%d,%d,%.3f,%.3f,%.3f\n", sha, node, date, cfg.name, R, K,
                     us[K / 2], us[0], us[K - 1]);
    }
    std::fclose(csv);
    return 0;
}
