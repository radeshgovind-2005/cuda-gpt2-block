// Re-measures the hardware limits that every kernel is compared against
// (design doc, Technical Plan section 5). Same idea as probe.cu (session 1),
// but each number is now K = 11 repeats with median, min and max, written
// as CSV rows.
//
// Usage: ceilings <git-sha> <out.csv>
//   dram_copy   copy 1 GiB (much bigger than the 48 MiB L2): DRAM bandwidth, GB/s
//   l2_copy     copy 4 MiB again and again (fits in L2): L2 bandwidth, GB/s
//   launch      back-to-back empty kernel: launch cost, us per launch
//   evict_write the 96 MB write the bench uses to empty L2 before a cold run, ms
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>
#include <unistd.h>
#include <cuda_runtime.h>

#define CK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); \
    std::exit(1); } } while (0)

static const int K = 11;

// Grid-stride copy: each thread copies float4s until the array ends.
__global__ void copy_kernel(const float4* __restrict__ in, float4* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x)
        out[i] = in[i];
}

// Grid-stride write of one value: used to fill (and so evict) L2.
__global__ void write_kernel(float4* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x)
        out[i] = make_float4(1.f, 1.f, 1.f, 1.f);
}

__global__ void empty_kernel() {}

struct Stats { double median, min, max; };

static Stats stats(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return {v[v.size() / 2], v.front(), v.back()};
}

// Times one batch of work K times with cudaEvents; returns ms per batch.
template <typename F>
static std::vector<double> time_k(F batch) {
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    batch();  // warm-up, untimed
    CK(cudaDeviceSynchronize());
    std::vector<double> ms;
    for (int k = 0; k < K; k++) {
        CK(cudaEventRecord(e0));
        batch();
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float t = 0;
        CK(cudaEventElapsedTime(&t, e0, e1));
        ms.push_back(t);
    }
    CK(cudaGetLastError());
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    return ms;
}

int main(int argc, char** argv) {
    if (argc != 3) { std::fprintf(stderr, "usage: %s <git-sha> <out.csv>\n", argv[0]); return 2; }
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    const int grid = p.multiProcessorCount * 8, block = 256;

    char node[256] = "unknown";
    gethostname(node, sizeof node);
    char date[32];
    std::time_t now = std::time(nullptr);
    std::strftime(date, sizeof date, "%Y-%m-%dT%H:%M:%S", std::localtime(&now));

    FILE* f = std::fopen(argv[2], "w");
    if (!f) { std::perror(argv[2]); return 1; }
    std::fprintf(f, "sha,node,date,metric,unit,K,median,min,max\n");
    auto row = [&](const char* metric, const char* unit, Stats s) {
        std::fprintf(f, "%s,%s,%s,%s,%s,%d,%.3f,%.3f,%.3f\n",
                     argv[1], node, date, metric, unit, K, s.median, s.min, s.max);
        std::printf("%-12s %8.3f %s  [min %.3f, max %.3f]\n", metric, s.median, unit, s.min, s.max);
    };

    // Copies: bytes moved = read + write = 2 x size.
    struct { const char* name; size_t bytes; int reps; } copies[] = {
        {"dram_copy", (size_t)1 << 30, 5},
        {"l2_copy", (size_t)4 << 20, 1000},
    };
    for (auto& c : copies) {
        size_t n = c.bytes / sizeof(float4);
        float4 *a, *b;
        CK(cudaMalloc(&a, c.bytes));
        CK(cudaMalloc(&b, c.bytes));
        CK(cudaMemset(a, 0, c.bytes));
        auto ms = time_k([&] { for (int r = 0; r < c.reps; r++) copy_kernel<<<grid, block>>>(a, b, n); });
        std::vector<double> gbps;
        for (double t : ms) gbps.push_back(2.0 * c.bytes * c.reps / (t * 1e6));  // bytes / (ms * 1e6) = GB/s
        row(c.name, "GB/s", stats(gbps));
        CK(cudaFree(a));
        CK(cudaFree(b));
    }

    // Launch cost: many empty launches back to back, us per launch.
    const int launches = 10000;
    auto ms = time_k([&] { for (int r = 0; r < launches; r++) empty_kernel<<<1, 32>>>(); });
    std::vector<double> us;
    for (double t : ms) us.push_back(t * 1e3 / launches);
    row("launch", "us", stats(us));

    // Cost of the 96 MB L2-eviction write (one launch per sample).
    const size_t evict_bytes = (size_t)96 << 20;
    float4* scratch;
    CK(cudaMalloc(&scratch, evict_bytes));
    row("evict_write", "ms", stats(time_k([&] { write_kernel<<<grid, block>>>(scratch, evict_bytes / sizeof(float4)); })));
    CK(cudaFree(scratch));

    std::fclose(f);
    return 0;
}
