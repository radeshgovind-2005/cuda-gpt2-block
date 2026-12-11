# Prior art: who has already done this, and what to study

* **Date:** 2026-12-04
* **How this was made:** 4 research agents searched the web in parallel, one per topic: reference implementations, reductions/LayerNorm/softmax, attention, and pipeline/profiling/hardware. Each listed only sources it actually opened.
  * "Not verified" means the agent could not read the full text (for example a PDF that failed to load, or a page that returned 403).
  * Check anything you cite in the report yourself.

---

## 0. The one thing to know first: llm.c

The starter kit is almost certainly derived from **Andrej Karpathy's llm.c** (https://github.com/karpathy/llm.c). Its `dev/cuda/` folder has the **same kernels, with the same names and numbered versions**, each checked against a CPU reference:

| llm.c file | Versions (what they do) | Maps to |
|---|---|---|
| `gelu_forward.cu` | v1 naive, v2 packed 128-bit loads | PR 1, PR 5 |
| `residual_forward.cu` | v1 naive, v2 packed 128-bit loads | PR 1, PR 5 |
| `layernorm_forward.cu` | v1 thread/row; v2 separate mean/var/normalize kernels; v3 warp/row (cooperative groups); v4 single-pass E[x²]-E[x]²; v5 block/row; v6 optimized | PR 2, PR 6 |
| `softmax_forward.cu` | v1 naive; v2 parallel over row; v3 warp shuffle; v4 warp+shared; v5-v6 online; v7-v8 large C | PR 3, PR 7 |
| `attention_forward.cu` | v1 naive; v2 tiled "flash" (**~3x slower than v1**); v3 cuBLAS + softmax (~20x faster than v1); v4 fused causal online softmax; v5-v6 fp16; v10-v11 cuDNN | PR 4, PR 8 |
| `fused_residual_forward.cu` | residual + LayerNorm fused, 6 versions | PR 11 (fusion) |
| `train_gpt2_fp32.cu` | whole fp32 GPT-2 with cuBLAS + custom kernels | Stage 3 |

**What this means for you:**
* **It is the best study material that exists for this project.** It is also an **academic-integrity risk.** Your instructor almost certainly knows it.
* Rule of thumb:
  1. Write your version first.
  2. Then compare against llm.c.
  3. Cite it in the report for every idea you took.
  4. Never paste code from it.
* Your report can **reproduce and explain** llm.c's measured results on the L4. For example, its tiled attention v2 was slower than the naive v1. Explaining *why* on your GPU is exactly the kind of analysis that is graded.
* Community profiling of llm.c kernels on A100 (Nsight, with explanations): https://github.com/karpathy/llm.c/discussions/331. It found LayerNorm forward at only ~33% memory utilization, and fused residual+LayerNorm worth ~2x. This shows how to write the analysis.

---

## 1. Start-here path for a CUDA beginner (in order)

1. **Lecture 08** (course), then GPU MODE lectures 3-5 (CUDA basics). https://github.com/gpu-mode/lectures
2. **Mark Harris, "Optimizing Parallel Reduction in CUDA"** (NVIDIA). https://developer.download.nvidia.com/assets/cuda/files/reduction.pdf. This is the same deck as the course's Optimization Example.
3. **Luitjens, "Faster Parallel Reductions on Kepler"** (NVIDIA blog): warp shuffle reduction + block reduction. https://developer.nvidia.com/blog/faster-parallel-reductions-kepler/
4. **"CUDA Pro Tip: Vectorized Memory Access"** (NVIDIA blog): float4. https://developer.nvidia.com/blog/cuda-pro-tip-increase-performance-with-vectorized-memory-access/
5. **Milakov & Gimelshein, "Online normalizer calculation for softmax"** (NVIDIA, 2018). https://arxiv.org/abs/1805.02867
6. **Simon Boehm, "How to Optimize a CUDA Matmul Kernel"**: the clearest explanation of shared-memory tiling, in fp32. https://siboehm.com/articles/22/CUDA-MMM
7. **flash-attention-minimal** (~100-line fp32 educational FlashAttention, no causal mask). https://github.com/tspeterkim/flash-attention-minimal. Near-complete for the tiling idea, so study it, don't copy it.
8. **Horace He, "Making Deep Learning Go Brrrr From First Principles"**: compute-bound vs memory-bound vs overhead-bound. This is the best framing for the report. https://horace.io/brrr_intro.html

---

## 2. By project part

### GELU / residual (PR 1, PR 5)
* The vectorized-access blog (above): `float4` via `reinterpret_cast`, alignment, handling leftover elements.
* Mark Harris, "How to Implement Performance Metrics in CUDA C/C++": cudaEvent timing and **effective bandwidth = bytes moved / time**. You need this for "% of peak". https://developer.nvidia.com/blog/how-implement-performance-metrics-cuda-cc/

### LayerNorm (PR 2, PR 6)
* Reductions: Harris deck, the Luitjens blog, and NVIDIA "Using CUDA Warp-Level Primitives" (why to use the `_sync` shuffles with a mask). https://developer.nvidia.com/blog/using-cuda-warp-level-primitives/
* Variance numerics: Wikipedia, "Algorithms for calculating variance". Covers two-pass vs Welford vs the naive formula, plus Chan's formula for merging partial results. That formula is how per-warp partials get combined. https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance
* Industry baselines (read *after* writing your own; heavy templates):
  * NVIDIA Apex: https://github.com/NVIDIA/apex/blob/master/csrc/layer_norm_cuda_kernel.cu
  * PyTorch: https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/cuda/layer_norm_kernel.cu
* CUB `BlockReduce`, if you want a library reduction: https://github.com/NVIDIA/cccl/blob/main/cub/cub/block/block_reduce.cuh

### Softmax (PR 3, PR 7)
* The online softmax paper (above): it merges the max pass and the sum pass, with up to 1.3x for softmax alone.
* OneFlow `softmax.cuh`: chooses warp-per-row for narrow rows (your rows are T=128 wide, so warp-per-row fits) and block-per-row for wide rows. https://github.com/Oneflow-Inc/oneflow/blob/master/oneflow/core/cuda/softmax.cuh
* Triton fused-softmax tutorial: explains *why* fusion helps memory-bound ops, in Python, so there is nothing to copy. https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html

### Attention (PR 4, PR 8) — the centerpiece
* **FlashAttention** (Dao et al., 2022): https://arxiv.org/abs/2205.14135
* **FlashAttention-2** (Dao, 2023): https://arxiv.org/abs/2307.08691
* FlashAttention-3 targets Hopper and FP8, so it is not relevant except as one sentence of context.
* Rabe & Staats, "Self-attention does not need O(n²) memory" (Google): https://arxiv.org/abs/2112.05682
* Stanford CS149 Assignment 4 (NanoGPT149): the same naive -> blocked -> fused -> flash progression, but on the CPU. Useful to structure your reasoning. https://github.com/stanford-cs149/cs149gpt
* gau-nernst, "Flash Attention for 5090 in CUDA C++": a good example of an Nsight Compute workflow (finding bank conflicts and fixing them). It uses tensor cores and BF16, so it is not your kernel. https://gau-nernst.github.io/fa-5090/
* **Key judgement for your sizes (T=128, HS=64, fp32):**
  * One head's K and V are 32 KB each (64 KB together). That is more than the 48 KB static shared-memory limit, so you need tiles, or dynamic shared memory with an opt-in (sm_89 allows up to 99 KB per block).
  * Full FlashAttention machinery may **not** pay off at this size. llm.c's own tiled version lost to the naive one.
  * The ideas most likely to win are:
    * skipping masked (future) positions entirely
    * the online softmax
    * fusing scores -> softmax -> weighted sum, so scores never go to global memory
    * reusing K/V tiles across the queries in a block, which the assignment requires
  * Measuring and explaining this honestly is worth more than a heroic kernel.

### Pipeline (Stage 3)
* NVIDIA, "Getting Started with CUDA Graphs" (Alan Gray): launch cost per kernel on V100 was 3.8 us without a graph and 3.4 us with one. Capturing the graph costs ~400 us once. https://developer.nvidia.com/blog/cuda-graphs/
* NVIDIA, "CUDA 7 Streams Simplify Concurrency": the legacy default stream serializes everything, so use non-blocking streams. https://developer.nvidia.com/blog/gpu-pro-tip-cuda-7-streams-simplify-concurrency/
* NVIDIA, "Constructing CUDA Graphs with Dynamic Parameters": a 1.63x gain on a workflow limited by launch overhead, with the warning that it "strongly depends on the workflow". https://developer.nvidia.com/blog/constructing-cuda-graphs-with-dynamic-parameters/
* Production fusion patterns, to cite only: NVIDIA FasterTransformer (`add_residual_kernels.cu`, `layernorm_kernels.cu`), now moved to TensorRT-LLM.

#### Streams (PR 12, variant 4) — checked by the cuda-researcher agent, 2026-12-06
* CUDA C Programming Guide 11.8, 3.2.7.2 "Concurrent Kernel Execution": "The maximum number of kernel launches that a device can execute concurrently depends on its compute capability". Current guide 2.5.10: "The actual concurrency achieved is dependent on available hardware resources". So concurrency is allowed, not guaranteed: the three GEMMs overlap only if their blocks fit on the 58 SMs together. https://docs.nvidia.com/cuda/archive/11.8.0/cuda-c-programming-guide/index.html
* Same guide, 3.2.7.5.2 / 3.2.7.5.4: "The NULL stream is special as it causes implicit synchronization"; two commands from different streams cannot run concurrently if a device memory set or "any command to the NULL stream" sits between them. Why variant 4 uses `cudaStreamNonBlocking` streams and waits for the NaN-fill `cudaMemset` before the timed loop.
* CUDA Runtime API, `cudaEventCreateWithFlags`: events with `cudaEventDisableTiming` "will provide the best performance when used with cudaStreamWaitEvent()". Our fork/join events use it. https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html
* cuBLAS docs 2.1.6 "Parallelism with Streams": "CUDA streams can be used to overlap the computation performed in these tasks"; 2.1.7: small GEMMs will not reach the GFLOPS of one large GEMM, and "it is not possible to have more than 32 concurrent kernels"; 2.4.7: `cublasSetStream` "unconditionally resets the cuBLAS library workspace", so it is called once at setup, not per pass. https://docs.nvidia.com/cuda/cublas/index.html
* NVIDIA blog, "Pro Tip: cuBLAS Strided Batched Matrix Multiply" (P100): a loop of small SGEMMs leaves the GPU under-used; streams improve it "but it is still very costly when the matrices are small"; batched GEMM with stride 0 shares one operand. Not tried here (future work). https://developer.nvidia.com/blog/cublas-strided-batched-matrix-multiply/
* GOLDYLOC, arXiv 2409.02227 (abstract only): GEMM kernels "typically assume each kernel executes in isolation and can utilize all GPU resources", which causes contention when they run concurrently. https://arxiv.org/abs/2409.02227
* Lecture 10-12 (course slides, read with Ghostscript text export on 2026-12-07): slide 20, overlap needs you to "Guarantee that are sufficient resources to setup/run multiple instances of the kernel"; slides 28-29, fine-grained sync "by using events: e.g cudaStreamWaitEvent" (record on one stream, wait on another). Our fork/join is that pattern.
* Not verified: forum threads on GEMMs filling the GPU.

#### CUDA Graphs (PR 13, variant 5) — checked by the cuda-researcher agent, 2026-12-06
* CUDA C Programming Guide 11.8, 3.2.7.6 "CUDA Graphs": a graph is "defined once and then launched repeatedly"; "CPU launch costs are reduced compared to streams, because much of the setup is done in advance". Stream capture: "Stream capture can handle cross-stream dependencies expressed with cudaEventRecord() and cudaStreamWaitEvent()"; forked streams "must also be joined back to the origin stream"; during capture "any attempted use of the legacy stream is invalid" and synchronous APIs are invalid. So the whole pass must live on our three non-blocking streams (PR 12 already does that). https://docs.nvidia.com/cuda/archive/11.8.0/cuda-c-programming-guide/index.html
* cuBLAS 11.8 docs, 2.1.12 "CUDA Graphs Support": "cuBLAS routines can be captured in CUDA Graph stream capture without restrictions in most situations"; "Every time cuBLAS routines are captured in a new CUDA Graph, cuBLAS will allocate workspace memory on the device", so give the handle a workspace with `cublasSetWorkspace`: "Recommended size of user-provided workspace is at least 4MiB". We do. https://docs.nvidia.com/cuda/archive/11.8.0/cublas/index.html
* NVIDIA blog, "Getting Started with CUDA Graphs" (adds to the entry above): launching without syncs "allows launch overhead to be hidden behind kernel execution"; graph creation "relatively large at around 400μs" (V100). https://developer.nvidia.com/blog/cuda-graphs/
* NVIDIA blog, "Optimizing llama.cpp AI Inference with CUDA Graphs": "CPU-side launch overheads are not on critical path here"; "the overheads are due to GPU-side activities associated with each kernel launch"; best speedup "1.2x for the smallest Llama 7B model on the fastest NVIDIA H100 GPUs"; graphs must be reused or capture and instantiation costs "outweigh the benefits". https://developer.nvidia.com/blog/optimizing-llama-cpp-ai-inference-with-cuda-graphs
* PyTorch blog, "Accelerating PyTorch with CUDA Graphs": "eliding CPU overhead is the main benefit"; "For large batch sizes, CPU overhead is a negligible percentage of total run time". Their big gains (1.12x-1.7x) come from framework overhead we do not have. https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/
* llm.c: mainline `train_gpt2.cu` does not use CUDA graphs (searched; the last ~4.6k characters were not scanned). Open, unmerged PR #89 lists "CUDA graphs with a non-default stream" among many changes, with no gain for graphs alone. https://github.com/karpathy/llm.c/pull/89
* Lecture 10-12, slide 30 (read by me, 2026-12-07): "Launching many small kernels has CPU overhead"; "Each CUDA API call: ~5–10 µs of CPU time (driver overhead)"; "Instantiate once, replay many times with a single API call"; "CPU launches only one op; GPU drives the entire graph". Not the same quantity as our 1.4-1.6 µs per back-to-back empty kernel (results/ceilings.csv; 1.41 on alakazam-08, 1.63 on -05), which is GPU-side spacing. PR 13 measures the host side: ~29 µs to enqueue a pass of ~18 launch and event calls, about 1.6 µs per call, well below the slide's 5-10 µs on this machine.

### Profiling and report method
* **Roofline** (Williams, Waterman, Patterson; Berkeley tech report 2008, CACM 2009). https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.pdf
* NVIDIA Profiler User's Guide: **"nvprof is deprecated; Volta is the last architecture on which these tools are fully supported."** So use `nsys` + `ncu`. https://docs.nvidia.com/cuda/profiler-users-guide/
* Nsight Compute 2022.3 added **CUDA 11.8 and Ada support** (release notes). The CLI's `--cache-control all` flushes caches between replays.
* ERR_NVGPUCTRPERM: by default the driver lets only admins read hardware counters. You cannot fix that on a shared cluster; only the admins can. The fallback is Nsight Systems plus cudaEvent timing. https://developer.nvidia.com/nvidia-development-tools-solutions-err_nvgpuctrperm-permission-issue-performance-counters
* Benchmark method:
  * Triton `do_bench` clears L2 before every timed run. https://raw.githubusercontent.com/triton-lang/triton/main/python/triton/testing.py
  * NVBench defines "cold" (clean L2) vs "batch" (back-to-back) measurements. https://github.com/NVIDIA/nvbench
* CUDA C++ Best Practices Guide (effective vs theoretical bandwidth, event timing): https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/

---

## 3. Hardware facts for the report (NVIDIA L4)

Source: NVIDIA Ada whitepaper v2.1, Appendix D, plus the Ada Tuning Guide.

| Property | Value |
|---|---|
| Architecture / compute capability | Ada Lovelace AD104, sm_89 |
| SMs / CUDA cores | 58 / 7424 |
| Memory bandwidth (theoretical) | 300 GB/s (GDDR6) |
| L2 cache | 48 MB |
| FP32 peak | 30.3 TFLOPS |
| Roofline ridge point | ~100 FLOP/byte (30.3e12 / 300e9; our arithmetic) |
| Shared memory | up to 100 KB/SM; up to 99 KB/block with opt-in; 48 KB static limit |
| Per SM | 64K registers, max 24 blocks, max 48 warps |

**Consequence:** every tensor in this project (1-4 MB) fits in the 48 MB L2 cache. Unless you flush the L2 between timed runs, the repeated-launch timings in the provided tests measure **L2 bandwidth, not DRAM**.
* The report should state which one it measures, and ideally show both: "warm" (as the tests do) and "cold" (L2 flushed).
* Also measure the *achievable* bandwidth with a simple copy kernel, rather than trusting the 300 GB/s on the datasheet.

---

## 4. Not verified / gaps

* The internals of FlashAttention 1 and 2 (Algorithm 1, block sizes, how causal blocks are skipped): the agents could read only the abstracts. Read the PDFs yourself before citing details.
* An explicit NVIDIA statement that nvprof refuses compute capability 8.0+. Only "deprecated; Volta is the last fully supported" was confirmed. We will see what happens on the L4 in PR 0.
* Measured L4 launch overhead: no public number was found. Measure it yourself, which also makes a good report data point.
* The OneFlow softmax blog (403) and UIUC ECE408 (404) could not be opened, so they are excluded.

---

## 5. Report bibliography check (PR 14) — cuda-researcher agent, 2026-12-07

Every entry of `report/report.tex` was re-opened and checked. Corrections applied:
* Milakov & Gimelshein, arXiv:1805.02867 (2018): one pass computes the max and the normalizer; "It reduces memory accesses from 4 down to 3 per vector element for the Softmax function evaluation." https://arxiv.org/abs/1805.02867
* Dao, Fu, Ermon, Rudra, Ré, "FlashAttention", NeurIPS 2022, arXiv:2205.14135: "uses tiling to reduce the number of memory reads/writes"; "does not read and write the large N×N attention matrix to HBM". https://arxiv.org/abs/2205.14135
* C. Cecka, "Pro Tip: cuBLAS Strided Batched Matrix Multiply", NVIDIA blog, 2017. A. Gray, "Getting Started with CUDA Graphs", 2019. A. Gray, "Optimizing llama.cpp AI Inference with CUDA Graphs", 2024 (quote verified: "Instead, the overheads are due to GPU-side activities associated with each kernel launch.").
* Pati, Aga, Jayasena, Sinclair, "Global Optimizations & Lightweight Dynamic Logic for Concurrency" (GOLDYLOC), arXiv:2409.02227, 2024, preprint.
* J. Luitjens, "CUDA Pro Tip: Increase Performance with Vectorized Memory Access" (2013, updated 2025 with R. Devaramani); M. Harris, "CUDA Pro Tip: Write Flexible Kernels with Grid-Stride Loops" (2013); J. Luitjens, "Faster Parallel Reductions on Kepler" (2014): "Shuffle does not use any shared memory."
* CUDA C++ Best Practices Guide, "Effective Bandwidth Calculation": effective bandwidth = ((B_r + B_w) / 10^9) / time.
* llm.c: `dev/cuda` holds `layernorm_forward.cu`, `softmax_forward.cu`, `attention_forward.cu`. https://github.com/karpathy/llm.c/tree/master/dev/cuda
* **Not verified:** the Ada whitepaper's L4 appendix (the PDF text could not be extracted), so section 3's "Ada whitepaper v2.1, Appendix D" stays unconfirmed. The report cites instead the L4 product page (300 GB/s, 30.3 TFLOPS) and our own probe for 58 SMs and the 48 MiB L2 (`docs/env/probe-2026-12-04.txt`).
