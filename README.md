# GPU Optimization of a GPT-2 Transformer Block in CUDA

One block of the GPT-2 language model, rewritten for an **NVIDIA L4 GPU** and made **~3.3× faster** than the GPU starting point, and **over 2,000× faster** than the original CPU code.

The full report at [`report/report.pdf`](report/report.pdf).

---

## What is this about?

**GPT-2** is a small language model: give it some words and it predicts the next one. Inside, the words pass through a stack of **12 identical blocks**. Each block lets every word pick up a bit more context from the words before it. Because all 12 blocks are the same, making **one block** fast makes the whole model fast. That one block is what this project optimizes.

- **Where we started:** the course starter kit had a plain, single-threaded **CPU** version of the block, plus a slow but correct first **GPU** version.
- **What we did:** we wrote our own GPU code for each step (first simple, then faster versions), checked every result against the CPU, and then reorganized the whole block so the GPU wastes less time.
- **The input:** 8 sentences of 128 words each. Each word is a list of 256 numbers.

A program that runs on the GPU is called a **kernel**. A GPU runs thousands of small threads at the same time, so a kernel is fast only when those threads cooperate well.

---

## The steps inside one block (in plain words)

| Step | What it does | Everyday picture |
|---|---|---|
| **LayerNorm** | Rescales each word's 256 numbers to a standard range (average 0, spread 1). | Resetting the volume so no word is too loud or too quiet. |
| **Matrix multiplication (GEMM)** | Mixes the numbers of each word into new ones. Done by NVIDIA's cuBLAS library. | A big recipe that blends ingredients in fixed proportions. |
| **Attention** | Each word looks back at the earlier words and decides which ones matter to it. It never looks ahead. | Re-reading the start of a sentence to understand the current word. |
| **Softmax** (inside attention) | Turns raw scores into percentages that add up to 100%. | Splitting your attention: 70% here, 20% there, 10% elsewhere. |
| **GELU** | Lets strong signals through and dampens weak or negative ones. | A soft on/off switch, like a dimmer. |
| **Residual add** | Adds the step's input back to its output. | "Keep the original and add the changes," so nothing gets lost. |

---

## Before and after

### Original pipeline (starter kit, simple v1 kernels)

![Original pipeline](docs/imgs/original-pipeline.png)

Ten steps run one after another. **Attention alone takes more than half the time.**

### Final optimized pipeline

![Final optimized pipeline](docs/imgs/final-pipeline.png)

Blue boxes are kernels written in this project, orange boxes are cuBLAS matrix multiplications, and the green box is two steps merged into one. The dashed outer box means the whole pass is recorded once and replayed with a single command (a CUDA Graph).

*(The diagrams are drawn in Excalidraw. The source files are [`docs/imgs/original-pipeline.excalidraw`](docs/imgs/original-pipeline.excalidraw) and [`docs/imgs/final-pipeline.excalidraw`](docs/imgs/final-pipeline.excalidraw), and you can open them at [excalidraw.com](https://excalidraw.com).)*

---

## Results at a glance

| Comparison | Speed-up |
|---|---|
| Final GPU block vs the original GPU block | **~3.3× faster** |
| Final GPU block vs the CPU code | **~2,300× faster** |
| Original GPU block vs the CPU code | ~700× faster |

Per kernel, best version vs the first simple version:

| Kernel | Speed-up | Why |
|---|---|---|
| Softmax | **~23× faster** | 32 threads share one row instead of one thread doing it alone |
| LayerNorm | **~21× faster** | the same idea |
| Attention | **~7× faster** | words load the earlier words once and share them |
| GELU | ~1.2× faster | it was already fast, so little was left to gain |
| Residual add | no change | already as fast as memory allows, so the simple version stays |

---

## What made it faster (short version)

The block is small, so the GPU spends most of its time **waiting for memory** and **sitting idle between steps**, not computing. Every win came from fixing one of those two problems.

**1. Read memory the way the hardware likes it (coalescing).**
GPU threads work in teams of 32 (a *warp*). When the 32 threads read numbers that sit side by side, memory hands them over in one go. When they read scattered numbers, it takes up to 32 separate trips.
*Picture:* a bus picking up 32 people at one stop instead of stopping 32 times.
→ LayerNorm and softmax became **20×+ faster**.

**2. Pass values directly between threads (warp shuffle).**
To add up a row, the 32 threads hand their partial sums straight to each other instead of writing them to memory and reading them back.
*Picture:* passing notes along a row of desks instead of going to the board.

**3. Load once, reuse many times (tiling with shared memory).**
In attention, a group of 32 words loads a chunk of earlier words into a small, very fast on-chip memory, and all 32 use it before it is thrown away.
*Picture:* bringing a box of books to your desk instead of walking to the library for every page.
→ Attention became **~7× faster**.

**4. Load four numbers at once (vectorized loads).**
Each thread grabs four neighbouring numbers with one instruction.
→ Small gain for GELU.

**5. Merge two steps into one (kernel fusion).**
"Residual add" and the LayerNorm right after it now run as one kernel, which saves one trip through memory and one kernel start.
*Picture:* doing two errands in a single trip.
→ Small but real gain.

**6. Record the whole pass and replay it (CUDA Graph).**
Normally the CPU starts each of the ten steps separately, and the GPU idles a little between them. A CUDA Graph records the sequence once and replays it with a single call.
*Picture:* pressing play on a playlist instead of starting every song by hand.
→ The fastest final version, a few percent faster.

**What did *not* help (and is explained in the report):** splitting the Q/K/V multiplication into three smaller ones, running them side by side on three *streams* (parallel queues, like three checkout lanes), a bigger LayerNorm team, and a well-known softmax trick meant for long rows. Most of the gain (about 3.2× of the 3.3×) came from the better kernels; the pipeline changes added the last few percent.

**What is still open:** after tiling, attention is limited by *too little parallel work* (the GPU is only partly busy), not by memory. Splitting each word's work over more threads, as FlashAttention does, is the next step.

---

## How we checked it

- Every kernel and the whole block are compared with the CPU result before anything is timed.
- Times are measured on the GPU itself (CUDA events), as the median of 11 runs.
- A change only counts as "faster" if it beats the normal run-to-run noise.
- The professional GPU profilers could not run on the cluster, so explanations of *why* something is faster are based on timings and compiler reports and are marked "likely" in the report.

---

## Run it yourself

On a GPU node of the cluster:

```sh
scripts/submit.sh all        # sync code, build, test and time everything
scripts/fetch.sh             # copy the results back
python3 scripts/plots.py     # turn results/*.csv into the report's numbers
```

By hand, with the starter kit's build:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build && cmake --build build --target block_forward
./bin/layernorm_forward_test     # correctness (PASS/FAIL) + timing for one kernel
./bin/block_forward 2 gpu        # whole block on the GPU
./bin/block_forward 1 cpu        # CPU baseline
```

**Hardware:** NVIDIA L4 (Ada Lovelace, 58 multiprocessors, 48 MB L2 cache), CUDA 11.8.

---

## Repository map

```
src/project/     our kernels (v1 simple, v2/v3 faster)
src/assemble/    the whole block (pipeline variants)
test/            correctness tests against the CPU
scripts/         cluster build, run and plotting scripts
results/         measured timings (CSV)
report/          the report (report.tex, report.pdf)
docs/imgs/       the pipeline diagrams
docs/research/   prior work and sources
```

---

## Acknowledgements

Ideas from the work below were studied and then written from scratch here; no code was copied. Every source and what was taken from it is recorded in [`docs/research/prior-art.md`](docs/research/prior-art.md).

**Starting point**
- The course starter kit, [`MEI-ParallelComputingLabs/compar2627_project2`](https://github.com/MEI-ParallelComputingLabs/compar2627_project2) (private course repository): CPU reference, tests and cuBLAS pipeline.
- Andrej Karpathy, [**llm.c**](https://github.com/karpathy/llm.c). The starter kit follows its structure, and its `dev/cuda` kernels were studied for ideas.

**NVIDIA Technical Blog**
- Justin Luitjens, [CUDA Pro Tip: Increase Performance with Vectorized Memory Access](https://developer.nvidia.com/blog/cuda-pro-tip-increase-performance-with-vectorized-memory-access/) (four numbers per load)
- Mark Harris, [CUDA Pro Tip: Write Flexible Kernels with Grid-Stride Loops](https://developer.nvidia.com/blog/cuda-pro-tip-write-flexible-kernels-grid-stride-loops/)
- Justin Luitjens, [Faster Parallel Reductions on Kepler](https://developer.nvidia.com/blog/faster-parallel-reductions-kepler/) (warp shuffle)
- Cris Cecka, [Pro Tip: cuBLAS Strided Batched Matrix Multiply](https://developer.nvidia.com/blog/cublas-strided-batched-matrix-multiply/)
- Alan Gray, [Getting Started with CUDA Graphs](https://developer.nvidia.com/blog/cuda-graphs/)
- Alan Gray, [Optimizing llama.cpp AI Inference with CUDA Graphs](https://developer.nvidia.com/blog/optimizing-llama-cpp-ai-inference-with-cuda-graphs/)

**NVIDIA documentation**
- [CUDA C Programming Guide 11.8](https://docs.nvidia.com/cuda/archive/11.8.0/cuda-c-programming-guide/index.html) (streams and CUDA Graphs)
- [cuBLAS Library 11.8](https://docs.nvidia.com/cuda/archive/11.8.0/cublas/index.html)
- [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/) (effective bandwidth)
- [NVIDIA L4 Tensor Core GPU](https://www.nvidia.com/en-us/data-center/l4/)

**Papers**
- Milakov and Gimelshein, [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867) (2018)
- Dao et al., [FlashAttention](https://arxiv.org/abs/2205.14135) (NeurIPS 2022)
- Pati et al., [GOLDYLOC: Global Optimizations & Lightweight Dynamic Logic for Concurrency](https://arxiv.org/abs/2409.02227) (2024)

**Learning material**
- Computação Paralela 26/27 lectures (NOVA FCT)
- [How do CUDA kernels work](https://outcomeschool.com/blog/how-do-cuda-kernels-work) (Outcome School)

Claude (Anthropic) was used as a pair programmer and reviewer. All code was read and tested by the author, and every number comes from the committed scripts.
