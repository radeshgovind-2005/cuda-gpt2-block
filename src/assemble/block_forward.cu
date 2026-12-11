// Pipeline for one pre-LN transformer block, GPT-2/llm.c style
// (causal self-attention, not a bidirectional/BERT-style encoder):
//
//   LN1 -> QKV projection (cuBLAS) -> attention -> output projection (cuBLAS)
//       -> residual add -> LN2 -> FFN (linear -> GELU -> linear, cuBLAS + gelu kernel)
//       -> residual add
//
// This links against the kernel launcher functions declared in
// project.h. Once you've implemented and validated your optimized kernels
// individually, swap them in here by changing the version argument.
//
// Usage: block_forward [version] [gpu|cpu] [pipeline-variant]
//   version  kernel version passed to every launcher (default 1)
//   pipeline-variant (added in Phase 2, default 0): a row of VARIANTS below.
//            0 = the kit's pipeline with every op at `version`. For >= 1 the
//            per-op versions come from the table and `version` is ignored.
//   gpu      (default) time the GPU forward pass, then check its output
//            against the CPU reference chain (the check is not timed)
//   cpu      time the CPU reference chain only (the baseline for speedups)

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include "project.h"
#include "reference.h"
#include "rng.h"
#include "linear_forward.h"
#include "check_ext.h"
#include "project_ext.h"

// cuBLAS calls in this file return a status, not a cudaError_t (PR 12 review).
#define CUBLAS_OK(call) do { \
    cublasStatus_t st_ = (call); \
    if (st_ != CUBLAS_STATUS_SUCCESS) { \
        std::cerr << "cuBLAS error " << __FILE__ << ":" << __LINE__ << ": status " \
                  << static_cast<int>(st_) << std::endl; \
        std::exit(1); \
    } \
} while (0)

// Model sizes (the assignment's reference model).
static constexpr int B = 8, T = 128, C = 256, NH = 4, HS = C / NH, FFN = 4 * C;
static constexpr int ROWS = B * T;
static constexpr float EPS = 1e-5f;

// Number of timed GPU forward passes (after one untimed warm-up pass,
// which absorbs one-off costs such as cuBLAS initialization).
static constexpr int GPU_REPS = 10;

// Input and weights, shared by the GPU and CPU pipelines.
namespace {
struct Params {
    float *x;
    float *ln1_w, *ln1_b, *qkv_w, *attn_proj_w;
    float *ln2_w, *ln2_b, *ffn1_w, *ffn2_w;
};
}

static float *to_device(const float *h, std::size_t n) {
    float *d;
    CUDA_CHECK(cudaMalloc(&d, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d, h, n * sizeof(float), cudaMemcpyHostToDevice));
    return d;
}

static float *device_alloc(std::size_t n) {
    float *d;
    CUDA_CHECK(cudaMalloc(&d, n * sizeof(float)));
    return d;
}

static float *host_alloc(std::size_t n) {
    return static_cast<float*>(std::malloc(n * sizeof(float)));
}

// ----------------------------------------------------------------------
// Random, untrained input + weights. This checks the pipeline *computes
// the right thing*, not that it produces meaningful text; the same
// values are used on the GPU path and the CPU reference chain so the two
// are directly comparable.
// ----------------------------------------------------------------------
static Params make_host_params() {
    Params h{
        host_alloc(ROWS * C),
        host_alloc(C),
        host_alloc(C),
        host_alloc(3 * C * C),
        host_alloc(C * C),
        host_alloc(C),
        host_alloc(C),
        host_alloc(FFN * C),
        host_alloc(C * FFN)
    };

    fill_random(h.x, ROWS * C, -1.0f, 1.0f);
    fill_random(h.ln1_w, C, 0.8f, 1.2f);
    fill_random(h.ln1_b, C, -0.1f, 0.1f);
    fill_random(h.qkv_w, 3 * C * C, -0.1f, 0.1f);
    fill_random(h.attn_proj_w, C * C, -0.1f, 0.1f);
    fill_random(h.ln2_w, C, 0.8f, 1.2f);
    fill_random(h.ln2_b, C, -0.1f, 0.1f);
    fill_random(h.ffn1_w, FFN * C, -0.1f, 0.1f);
    fill_random(h.ffn2_w, C * FFN, -0.1f, 0.1f);
    return h;
}

static void free_host_params(const Params &h) {
    std::free(h.x);
    std::free(h.ln1_w);
    std::free(h.ln1_b);
    std::free(h.qkv_w);
    std::free(h.attn_proj_w);
    std::free(h.ln2_w);
    std::free(h.ln2_b);
    std::free(h.ffn1_w);
    std::free(h.ffn2_w);
}

// ----------------------------------------------------------------------
// GPU pipeline
// ----------------------------------------------------------------------

// Intermediate device buffers of the GPU forward pass.
namespace {
struct GpuBuffers {
    float *ln1_out, *qkv, *q, *k, *v, *attn_out, *attn_proj_out;
    float *resid1, *ln2_out, *ffn1_out, *gelu_out, *ffn2_out, *resid2;
};
}

static GpuBuffers make_gpu_buffers() {
    GpuBuffers b{
        device_alloc(ROWS * C),
        device_alloc(ROWS * 3 * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C),
        device_alloc(ROWS * FFN),
        device_alloc(ROWS * FFN),
        device_alloc(ROWS * C),
        device_alloc(ROWS * C)
    };
    return b;
}

static void free_gpu_buffers(const GpuBuffers &b) {
    float *all[] = {
        b.ln1_out, b.qkv, b.q, b.k, b.v, b.attn_out, b.attn_proj_out,
        b.resid1, b.ln2_out, b.ffn1_out, b.gelu_out, b.ffn2_out, b.resid2
    };
    for (float *p: all) CUDA_CHECK(cudaFree(p));
}

// ----------------------------------------------------------------------
// Pipeline variants (Phase 2). Each row names its base row and adds one
// change, so each speedup is measured against its base. See the design doc,
// "Pipeline variants". Per-op versions for row 1 come from the bench
// (results/kernels.csv, warm median) at the end of Phase 3.
// ----------------------------------------------------------------------
namespace {
struct Variant {
    int base;                        // row this one is compared with (-1: none)
    int v_ln, v_attn, v_resid, v_gelu;
    bool qkv_sliced;                 // Q, K, V as three GEMMs (no qkv buffer, no copies)
    bool fuse_resid_ln;              // first residual + LN2 as one kernel (PR 11)
    bool qkv_streams;                // Q, K, V GEMMs on three streams (PR 12; needs qkv_sliced)
    bool graph;                      // replay the pass from a CUDA Graph (PR 13)
    const char *name;
};
}
static const Variant VARIANTS[] = {
    // base  ln attn resid gelu  sliced fused  streams graph  name
    {-1,     0, 0,   0,    0,    false, false, false,  false, "kit pipeline, all ops at <version>"},
    { 0,     2, 2,   1,    2,    false, false, false,  false, "best version per op"},
    { 1,     2, 2,   1,    2,    true,  false, false,  false, "QKV as three sliced GEMMs"},
    // Base 1, not 2: variant 2 was slower than 1 (PR 10), and the design's
    // rule says variant 3 builds on the faster of the two.
    { 1,     2, 2,   1,    2,    false, true,  false,  false, "fused residual + LayerNorm"},
    // Streams need three separate GEMMs to overlap, so variant 4 turns on
    // slicing and streams together (variant 3 did not slice). Design doc,
    // "Pipeline variants", row 4.
    { 3,     2, 2,   1,    2,    true,  true,  true,   false, "Q, K, V GEMMs on three streams"},
    // Variant 4's pass, captured once into a CUDA Graph and replayed with one
    // cudaGraphLaunch per pass. Kept even if slower (design doc, row 5).
    { 4,     2, 2,   1,    2,    true,  true,  true,   true,  "variant 4 replayed from a CUDA Graph"},
};
static constexpr int N_VARIANTS = sizeof(VARIANTS) / sizeof(VARIANTS[0]);

// The settings one run uses: row 0 takes every op version from `version`.
static Variant resolve_variant(int variant, int version) {
    Variant p = VARIANTS[variant];
    // Streams overlap the three sliced GEMMs. Without slicing, the legacy-stream
    // cudaMemcpy2D copies would not be ordered with a non-blocking s0.
    if (p.qkv_streams && !p.qkv_sliced) {
        std::cerr << "variant " << variant << ": qkv_streams needs qkv_sliced" << std::endl;
        std::exit(1);
    }
    // Capture on the legacy default stream is invalid (CUDA Programming Guide
    // 11.8, 3.2.7.6.3.2), so a graph needs the non-blocking streams of PR 12.
    if (p.graph && !p.qkv_streams) {
        std::cerr << "variant " << variant << ": graph needs qkv_streams" << std::endl;
        std::exit(1);
    }
    if (variant == 0) p.v_ln = p.v_attn = p.v_resid = p.v_gelu = version;
    return p;
}

// Where the work of one pass goes (PR 12). Without streams, s0 is the
// legacy default stream (0) and h0 the only cuBLAS handle, so variants 0-3
// run exactly as before. With streams, s0/s1/s2 are non-blocking streams
// (they do not wait for the legacy default stream), each with its own
// cuBLAS handle, and three events fork K and V off s0 and join them back.
namespace {
struct Exec {
    cudaStream_t s0, s1, s2;
    cublasHandle_t h0, h1, h2;
    cudaEvent_t fork, k_done, v_done;
    bool streams;
    void *ws[3];  // cuBLAS workspaces we own (PR 13), with streams; else null
};
}

// cuBLAS docs ("CUDA Graphs Support"): a handle without a user workspace
// allocates one each time it is captured into a new graph, so the docs
// recommend giving it one with cublasSetWorkspace, at least 4 MiB. Variants 4
// and 5 both get them (PR 13 review), so the two differ only by the graph.
static constexpr size_t CUBLAS_WS_BYTES = 4u << 20;

static Exec make_exec(bool streams) {
    Exec e{};
    e.streams = streams;
    CUBLAS_OK(cublasCreate(&e.h0));
    if (!streams) return e;  // s0 = 0, the legacy default stream
    cudaStream_t *ss[] = {&e.s0, &e.s1, &e.s2};
    for (cudaStream_t *s: ss) CUDA_CHECK(cudaStreamCreateWithFlags(s, cudaStreamNonBlocking));
    CUBLAS_OK(cublasCreate(&e.h1));
    CUBLAS_OK(cublasCreate(&e.h2));
    CUBLAS_OK(cublasSetStream(e.h0, e.s0));
    CUBLAS_OK(cublasSetStream(e.h1, e.s1));
    CUBLAS_OK(cublasSetStream(e.h2, e.s2));
    {
        // After cublasSetStream, which resets the workspace (cuBLAS docs, cublasSetStream).
        cublasHandle_t hs[] = {e.h0, e.h1, e.h2};
        for (int i = 0; i < 3; i++) {
            CUDA_CHECK(cudaMalloc(&e.ws[i], CUBLAS_WS_BYTES));
            CUBLAS_OK(cublasSetWorkspace(hs[i], e.ws[i], CUBLAS_WS_BYTES));
        }
    }
    // Events used only for ordering, not timing: DisableTiming makes them cheaper.
    cudaEvent_t *es[] = {&e.fork, &e.k_done, &e.v_done};
    for (cudaEvent_t *ev: es) CUDA_CHECK(cudaEventCreateWithFlags(ev, cudaEventDisableTiming));
    return e;
}

static void free_exec(const Exec &e) {
    CUBLAS_OK(cublasDestroy(e.h0));
    if (!e.streams) return;
    CUBLAS_OK(cublasDestroy(e.h1));
    CUBLAS_OK(cublasDestroy(e.h2));
    cudaStream_t ss[] = {e.s0, e.s1, e.s2};
    for (cudaStream_t s: ss) CUDA_CHECK(cudaStreamDestroy(s));
    cudaEvent_t es[] = {e.fork, e.k_done, e.v_done};
    for (cudaEvent_t ev: es) CUDA_CHECK(cudaEventDestroy(ev));
    for (void *w: e.ws) if (w) CUDA_CHECK(cudaFree(w));
}

// One forward pass on the GPU. Input and weights in `d` (device
// pointers); result left in b.resid2. Every op is queued on e.s0 except the
// K and V GEMMs when streams are on. Does not end with a synchronization:
// callers must synchronize before reading the result.
static void gpu_forward(const Variant &p, const Exec &e, const Params &d, const GpuBuffers &b) {
    const cudaStream_t s0 = e.s0;
    layernorm_forward_stream(p.v_ln, b.ln1_out, d.x, d.ln1_w, d.ln1_b, ROWS, C, EPS, s0);
    if (p.qkv_sliced) {
        // qkv_w is [3C, C] row-major: rows 0..C-1 make Q, C..2C-1 make K,
        // 2C..3C-1 make V. Each slice is itself a [C, C] weight matrix, so
        // three GEMMs write Q, K and V straight into their own buffers.
        // With streams: fork after LN1 (s1, s2 wait for ln1_out), Q on s0,
        // K on s1, V on s2, then s0 waits for both before attention.
        if (p.qkv_streams) {
            CUDA_CHECK(cudaEventRecord(e.fork, s0));
            CUDA_CHECK(cudaStreamWaitEvent(e.s1, e.fork, 0));
            CUDA_CHECK(cudaStreamWaitEvent(e.s2, e.fork, 0));
        }
        const cublasHandle_t hk = p.qkv_streams ? e.h1 : e.h0;
        const cublasHandle_t hv = p.qkv_streams ? e.h2 : e.h0;
        linear_forward_cublas(e.h0, b.q, b.ln1_out, d.qkv_w + 0 * C * C, ROWS, C, C);
        linear_forward_cublas(hk,   b.k, b.ln1_out, d.qkv_w + 1 * C * C, ROWS, C, C);
        linear_forward_cublas(hv,   b.v, b.ln1_out, d.qkv_w + 2 * C * C, ROWS, C, C);
        if (p.qkv_streams) {
            CUDA_CHECK(cudaEventRecord(e.k_done, e.s1));
            CUDA_CHECK(cudaEventRecord(e.v_done, e.s2));
            CUDA_CHECK(cudaStreamWaitEvent(s0, e.k_done, 0));
            CUDA_CHECK(cudaStreamWaitEvent(s0, e.v_done, 0));
        }
    } else {
    linear_forward_cublas(e.h0, b.qkv, b.ln1_out, d.qkv_w, ROWS, C, 3 * C);

    // b.qkv is [ROWS, 3*C] (Q, K, V concatenated per row); attention_forward
    // expects each of Q/K/V as its own contiguous [ROWS, C] buffer, so pull
    // the three C-wide column slices out with a strided 2D device-to-device
    // copy (src pitch 3*C floats/row, dst pitch C floats/row).
    CUDA_CHECK(cudaMemcpy2D(b.q, C * sizeof(float), b.qkv + 0 * C, 3 * C * sizeof(float),
                            C * sizeof(float), ROWS, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy2D(b.k, C * sizeof(float), b.qkv + 1 * C, 3 * C * sizeof(float),
                            C * sizeof(float), ROWS, cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy2D(b.v, C * sizeof(float), b.qkv + 2 * C, 3 * C * sizeof(float),
                            C * sizeof(float), ROWS, cudaMemcpyDeviceToDevice));
    }

    attention_forward_stream(p.v_attn, b.attn_out, b.q, b.k, b.v, B, T, NH, HS, s0);
    linear_forward_cublas(e.h0, b.attn_proj_out, b.attn_out, d.attn_proj_w, ROWS, C, C);
    if (p.fuse_resid_ln) {
        // One kernel writes both resid1 (needed by the last residual) and
        // ln2_out, so resid1 is not read back from memory for the LayerNorm.
        residual_layernorm_forward_stream(1, b.resid1, b.ln2_out, d.x, b.attn_proj_out,
                                          d.ln2_w, d.ln2_b, ROWS, C, EPS, s0);
    } else {
        residual_forward_stream(p.v_resid, b.resid1, d.x, b.attn_proj_out, ROWS * C, s0);
        layernorm_forward_stream(p.v_ln, b.ln2_out, b.resid1, d.ln2_w, d.ln2_b, ROWS, C, EPS, s0);
    }
    linear_forward_cublas(e.h0, b.ffn1_out, b.ln2_out, d.ffn1_w, ROWS, C, FFN);
    gelu_forward_stream(p.v_gelu, b.gelu_out, b.ffn1_out, ROWS * FFN, s0);
    linear_forward_cublas(e.h0, b.ffn2_out, b.gelu_out, d.ffn2_w, ROWS, FFN, C);
    residual_forward_stream(p.v_resid, b.resid2, b.resid1, b.ffn2_out, ROWS * C, s0);
}

// Copies the inputs to the device, times the GPU forward pass and copies
// the result back into `out` (ROWS*C floats). The timed region is the
// forward pass only (device input -> device output): allocation, the
// host<->device transfers and the warm-up pass are excluded.
static void run_gpu(int version, int variant, bool show_variant, const Params &h, float *out) {
    const Variant p = resolve_variant(variant, version);
    Params d{
        to_device(h.x, ROWS * C),
        to_device(h.ln1_w, C),
        to_device(h.ln1_b, C),
        to_device(h.qkv_w, 3 * C * C),
        to_device(h.attn_proj_w, C * C),
        to_device(h.ln2_w, C),
        to_device(h.ln2_b, C),
        to_device(h.ffn1_w, FFN * C),
        to_device(h.ffn2_w, C * FFN)
    };
    GpuBuffers b = make_gpu_buffers();

    // Streams, handles and events are created here, outside the timed region.
    const Exec e = make_exec(p.qkv_streams);

    // Warm-up (untimed).
    gpu_forward(p, e, d, b);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Graph (PR 13): record one pass on s0 into a graph instead of running it.
    // The fork/join events become edges, so K and V still run beside Q.
    // Capture, instantiation and the first launch (which uploads the graph)
    // are one-off costs: measured here, printed on their own line, untimed.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    if (p.graph) {
        const auto g0 = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaStreamBeginCapture(e.s0, cudaStreamCaptureModeGlobal));
        gpu_forward(p, e, d, b);
        CUDA_CHECK(cudaStreamEndCapture(e.s0, &graph));
        CUDA_CHECK(cudaGraphInstantiateWithFlags(&graph_exec, graph, 0));
        const auto g1 = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaGraphLaunch(graph_exec, e.s0));
        CUDA_CHECK(cudaStreamSynchronize(e.s0));
        const auto g2 = std::chrono::steady_clock::now();
        size_t nodes = 0;
        CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &nodes));
        // What the graph holds: kernel nodes vs anything else (memset, event, ...).
        cudaGraphNode_t list[64];
        size_t n_list = 64, n_kernel = 0, n_memset = 0, n_other = 0;
        CUDA_CHECK(cudaGraphGetNodes(graph, list, &n_list));
        for (size_t i = 0; i < n_list; i++) {
            cudaGraphNodeType t;
            CUDA_CHECK(cudaGraphNodeGetType(list[i], &t));
            if (t == cudaGraphNodeTypeKernel) n_kernel++;
            else if (t == cudaGraphNodeTypeMemset) n_memset++;
            else n_other++;
        }
        // The first launch includes running one pass (~0.26 ms), not only the upload.
        printf("graph: %zu nodes (%zu kernel, %zu memset, %zu other); capture + instantiate %.3f ms, "
               "first launch incl. one pass %.3f ms (once, untimed)\n", nodes, n_kernel, n_memset, n_other,
               std::chrono::duration<double, std::milli>(g1 - g0).count(),
               std::chrono::duration<double, std::milli>(g2 - g1).count());
    }
    // The warm-up already wrote resid2. Fill it with NaN so the check below
    // judges the timed passes, not the warm-up (PR 0.5). The fill runs on the
    // legacy default stream, which a non-blocking s0 does not wait for, so
    // wait for it here.
    fill_nan_device(b.resid2, ROWS * C);
    CUDA_CHECK(cudaDeviceSynchronize());

    // The timing events go on s0: every pass starts there and joins back there.
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start, e.s0));
    // Host time to enqueue the passes (PR 13): the CPU returns from each
    // launch before the GPU has run it, so this is the CPU's share alone. If it
    // is much smaller than the GPU time, launch cost is hidden behind the GPU.
    const auto host_t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < GPU_REPS; i++) {
        if (p.graph) CUDA_CHECK(cudaGraphLaunch(graph_exec, e.s0));
        else gpu_forward(p, e, d, b);
    }
    const auto host_t1 = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaEventRecord(stop, e.s0));
    CUDA_CHECK(cudaEventSynchronize(stop));
    if (!sync_ok()) {
        printf("[block_forward (end-to-end)] FAIL  (CUDA error during the timed passes)\n");
        std::exit(1);
    }
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    if (show_variant)  // three-argument form
        printf("GPU (version %d, variant %d: %s; ln v%d attn v%d resid v%d gelu v%d%s%s%s%s): %.4f ms/forward pass (avg over %d)\n",
               version, variant, p.name, p.v_ln, p.v_attn, p.v_resid, p.v_gelu, p.qkv_sliced ? ", sliced QKV" : "",
               p.fuse_resid_ln ? ", fused resid+LN2" : "", p.qkv_streams ? ", 3 streams" : "",
               p.graph ? ", CUDA Graph" : "", ms / GPU_REPS, GPU_REPS);
    else               // the kit's two-argument form prints exactly the kit's line
        printf("GPU (version %d): %.4f ms/forward pass (avg over %d)\n", version, ms / GPU_REPS, GPU_REPS);
    if (show_variant)
        printf("host: %.2f us/pass to enqueue (avg over %d)\n",
               std::chrono::duration<double, std::micro>(host_t1 - host_t0).count() / GPU_REPS, GPU_REPS);

    CUDA_CHECK(cudaMemcpy(out, b.resid2, ROWS * C * sizeof(float), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    if (p.graph) {
        CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }
    free_exec(e);
    free_gpu_buffers(b);
    float *params[] = {
        d.x, d.ln1_w, d.ln1_b, d.qkv_w, d.attn_proj_w,
        d.ln2_w, d.ln2_b, d.ffn1_w, d.ffn2_w
    };
    for (float *p: params) CUDA_CHECK(cudaFree(p));
}

// ----------------------------------------------------------------------
// CPU reference chain: same ops, same order, same weights (reference.h),
// used both as the correctness oracle for the GPU pipeline and as the
// CPU baseline. Result written to `out` (ROWS*C floats).
// ----------------------------------------------------------------------
static void cpu_forward(const Params &h, float *out) {
    float *ln1_out = host_alloc(ROWS * C);
    float *qkv = host_alloc(ROWS * 3 * C);
    float *q = host_alloc(ROWS * C);
    float *k = host_alloc(ROWS * C);
    float *v = host_alloc(ROWS * C);
    float *attn_out = host_alloc(ROWS * C);
    float *attn_proj_out = host_alloc(ROWS * C);
    float *resid1 = host_alloc(ROWS * C);
    float *ln2_out = host_alloc(ROWS * C);
    float *ffn1_out = host_alloc(ROWS * FFN);
    float *gelu_out = host_alloc(ROWS * FFN);
    float *ffn2_out = host_alloc(ROWS * C);

    layernorm_forward_cpu(ln1_out, h.x, h.ln1_w, h.ln1_b, ROWS, C, EPS);
    linear_forward_cpu(qkv, ln1_out, h.qkv_w, ROWS, C, 3 * C);
    for (int r = 0; r < ROWS; r++) {
        std::copy_n(qkv + r * 3 * C + 0 * C, C, q + r * C);
        std::copy_n(qkv + r * 3 * C + 1 * C, C, k + r * C);
        std::copy_n(qkv + r * 3 * C + 2 * C, C, v + r * C);
    }
    attention_forward_cpu(attn_out, q, k, v, B, T, NH, HS);
    linear_forward_cpu(attn_proj_out, attn_out, h.attn_proj_w, ROWS, C, C);
    residual_forward_cpu(resid1, h.x, attn_proj_out, ROWS * C);
    layernorm_forward_cpu(ln2_out, resid1, h.ln2_w, h.ln2_b, ROWS, C, EPS);
    linear_forward_cpu(ffn1_out, ln2_out, h.ffn1_w, ROWS, C, FFN);
    gelu_forward_cpu(gelu_out, ffn1_out, ROWS * FFN);
    linear_forward_cpu(ffn2_out, gelu_out, h.ffn2_w, ROWS, FFN, C);
    residual_forward_cpu(out, resid1, ffn2_out, ROWS * C);

    float *all[] = {
        ln1_out, qkv, q, k, v, attn_out, attn_proj_out,
        resid1, ln2_out, ffn1_out, gelu_out, ffn2_out
    };
    for (float *p: all) std::free(p);
}

static void usage(const char *prog) {
    std::cerr << "Usage: " << prog << " [version] [gpu|cpu] [pipeline-variant 0.." << N_VARIANTS - 1 << "]" << std::endl;
    std::exit(1);
}

int main(int argc, char **argv) {
    if (argc > 4) usage(argv[0]);
    const int version = (argc > 1) ? std::stoi(argv[1]) : 1;
    std::string device = (argc > 2) ? argv[2] : "gpu";
    std::transform(device.begin(), device.end(), device.begin(), ::tolower);
    if (device != "gpu" && device != "cpu") usage(argv[0]);
    const int variant = (argc > 3) ? std::stoi(argv[3]) : 0;
    if (variant < 0 || variant >= N_VARIANTS) usage(argv[0]);
    if (variant >= 1 && argc > 1)
        std::cerr << "note: variant " << variant << " sets its own per-op versions; version " << version
                  << " is ignored" << std::endl;

    // Keep the pipeline inputs reproducible; the fixed seed is intentional.
    std::srand(1234); // NOLINT(cert-msc51-cpp)
    Params h = make_host_params();
    float *ref_out = host_alloc(ROWS * C);
    int ok = 1;

    if (device == "cpu") {
        auto t0 = std::chrono::steady_clock::now();
        cpu_forward(h, ref_out);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        printf("CPU: %.4f ms/forward pass\n", ms);
    }
    else {
        float *gpu_out = host_alloc(ROWS * C);
        run_gpu(version, variant, argc > 3, h, gpu_out);

        // Correctness check against the CPU reference (untimed).
        // Looser tolerance than the per-kernel tests (1e-3/1e-4): floating-point
        // error compounds across ~10 chained ops here, so some growth in max
        // abs diff is expected and NOT itself a bug. If this fails by orders
        // of magnitude more than that, suspect the QKV split first.
        cpu_forward(h, ref_out);
        const size_t bad = count_nonfinite(gpu_out, ROWS * C);
        if (bad != 0)
            printf("[block_forward (end-to-end)] FAIL  (%zu non-finite values in the output)\n", bad);
        ok = bad == 0 && check_tensor(gpu_out, ref_out, ROWS * C, 2e-2f, "block_forward (end-to-end)");
        std::free(gpu_out);
    }

    std::free(ref_out);
    free_host_params(h);
    return ok ? 0 : 1;
}
