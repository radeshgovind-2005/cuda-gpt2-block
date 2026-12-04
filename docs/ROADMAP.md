# cuda-gpt2-block: project roadmap

* **Author:** Radesh Govind
* **Date:** 2026-12-04
* **Status:** superseded as the build plan by [`docs/designs/cuda-gpt2-block.md`](designs/cuda-gpt2-block.md) (2026-12-04). Where the two disagree (nvprof baseline in PR 1, `gld_efficiency` in PR 5, strided attention in PR 10, the PR template in section 7), the design doc wins. Sections 3 and 6 (course rules, lecture map) still apply.

This file is the working plan. It works backwards from what is graded, and splits the work into small pull requests (PRs). Each PR has a clear goal, proof that it works, and a short list of things you must be able to explain in the oral discussion.

---

## 1. Sources of truth (in order of authority)

1. **Professor starter kit:** `../prof-repo/compar2627_project2` (GitHub: MEI-ParallelComputingLabs/compar2627_project2). This is the real specification. It fixes the file layout, the launcher signatures, the tests, the tolerances and the pipeline driver.
2. **Assignment PDF:** `docs/ComPar2627-Project2.pdf`. This sets the phases, the grading weights and the report limits.
3. **Lectures:** `docs/study-material/`. These are the vocabulary and methods the instructor expects to see in the report. Section 6 maps each lecture to the project.

Where the PDF and the starter kit disagree, follow the starter kit and note the difference in the report.

## 2. Facts from the starter kit that change the plan

| Fact | Consequence |
|---|---|
| **Cluster GPU (checked 2026-12-04 on node alakazam-06): NVIDIA L4, Ada, sm_89**, 24 GB, driver 525 (CUDA 12.0), **nvcc 11.8**, cmake 3.25. The starter-kit README's advice to use nvprof is out of date for this GPU. | nvprof is deprecated, and Volta is the last architecture it fully supports, so use **`nsys`** (the professor recommends it) and try **`ncu`** (Nsight Compute 2022.3+ supports Ada and CUDA 11.8). Counter access may fail with ERR_NVGPUCTRPERM; only the admins can fix that. Data in L2 (48 MB) means warm timings measure L2, not DRAM. Facts and sources: `docs/research/prior-art.md` section 3. |
| Kernels have **versions**: `version 1` is naive, and `2, 3, ...` are optimized cases in a `switch`. Old versions must be kept. | Phase 1 means `case 1` for each kernel. Phase 3 means adding `case 2+`. The three-way comparison (CPU vs v1 vs v2) comes for free from this structure. |
| Tolerances: per-kernel max abs diff is 1e-3 (1e-4 for residual). End-to-end it is 2e-2. | "Correct" has an exact, testable meaning. |
| Launcher signatures in `include/project.h`, `src/reference/` and `linear_forward.cu` must **not** be changed. | Some pipeline ideas (attention reading the packed QKV buffer directly) need a **new** extra function rather than a changed signature. This is an open question for Phase 2. |
| **Softmax is not used in the pipeline.** Attention does its own softmax inside. The softmax test uses shape `rows = B*NH*T, C = T` to imitate attention score rows. | Softmax is graded as a stand-alone kernel. The online-softmax idea from it can be reused inside attention v2. |
| `block_forward` times **only device-to-device compute**. Host-device copies and allocation are excluded. | Using streams to overlap copies with compute will **not** show up in the measured number. The real Phase 2 levers are: pick the best kernel versions, remove the 3 `cudaMemcpy2D` QKV splits, fuse kernels, reuse buffers, and use CUDA Graphs. Streams are only useful where independent work exists. |
| Pipeline FFN width = 4*C = 1024, so GELU runs on 1024*1024 = 1M floats (4 MB). Residual and LayerNorm run on 256K floats (1 MB). | Elementwise kernels are tiny, so launch overhead is a large share of their time. Expect small gains from `float4` at default sizes. |
| The attention stub launches B*NH*T = 4096 threads (one per query row), with `MAX_T = 256` intended for a per-thread scores array. | This is the expected naive design for v1. |

## 3. Course rules that affect how we work (from Lecture 01, slide 23-24)

* Lab grade CL = 0.6 x group grade + 0.4 x **individual practical test per project, with a possible oral discussion**. You must understand every line you submit. This is why every PR comes with an explanation and a list of questions.
* **Groups of 2.** Working alone has been authorized by the instructor.
* **Submission is a commit ID.** The course asks for a private repo; the user chose to keep it public.
* **Cite every source** that inspired the work ("if cited, it is not cheating"). Check the course policy on AI assistance and declare it in the report's extra page.

## 4. Goal regression: from the grade back to the first task

```
Final deliverable = code (commit ID) + 4-page report
  Report (20%, and the group grade is "primarily based on" it)
    needs: per-kernel table  CPU | v1 | v2(+) : time, speedup, GB/s, nvprof metrics, explanation
    needs: pipeline table    each change -> block_forward time -> speedup -> why
    needs: method shown      hypothesis -> change -> measurement -> explanation (Optimization_Example slide 9)
  Phase 3 (25%)  v2 of every kernel, validated against CPU, measured against v1
  Phase 2 (25%)  optimized block_forward that still passes 2e-2
  Phase 1 (30%)  v1 of every kernel passing its test
    needs: a working build + run loop on the cluster   <- first real blocker
```

## 5. Stages and PRs

Each PR description follows the template in section 7.

### Stage 0: foundation (not graded directly, blocks everything)
* **PR 0: import starter kit and set up the cluster workflow**
  * Bring the starter kit into this repo, keeping the professor's history (add it as an `upstream` remote and merge). Then any fixes the professor pushes can be merged later.
  * Write `scripts/` to sync the code to the cluster, build it, and run tests through OAR (`oarsub`).
  * Hardware facts are already in `README.md` section 2 (probe run on 2026-12-04). nvprof is unsupported, ncu hits ERR_NVGPUCTRPERM, and nsys 2022.4 crashes. PR 0 should:
  * try a newer nsys in `~/opt`;
  * ask the admins about counter access;
  * repeat the bandwidth and launch-overhead measurements several times and report the spread;
  * build a timing harness that can do warm and cold (L2-flushed) runs.
  * **Proof:** the empty stubs build, and the tests run and **fail** as expected.

### Stage 1: Phase 1, correct naive kernels (30%)
* **PR 1: GELU v1 + residual v1.** One thread per element.
  * **Proof:** both tests PASS, with timings.
  * Also capture the first `nvprof` baseline and set up a results CSV format that all later PRs reuse.
* **PR 2: LayerNorm v1.** One thread per row, matching the reference loop order: mean, then variance, then normalize.
* **PR 3: Softmax v1.** One thread per row: max, then exp and sum, then divide.
* **PR 4: Attention v1.** One thread per (b, h, t) query row, with causal mask, scale 1/sqrt(HS), and a local `scores[MAX_T]` array.
* **Gate:** all 5 tests PASS, `block_forward 1 gpu` PASSES end-to-end, and `block_forward 1 cpu` gives the CPU baseline. Save the nvprof baseline for every kernel.

### Stage 2: Phase 3, optimized kernels (25%)
I recommend doing this **before** Phase 2, because Phase 2's first lever is "pick the best version of each kernel". The PDF numbers the phases 2 then 3, but the order you do them in does not affect the grade. One PR per kernel:
* **PR 5: elementwise v2.** `float4` vectorized loads and stores, plus a grid-stride loop. Compare `gld_efficiency`/`gst_efficiency` and achieved bandwidth. A flat result is acceptable if explained.
* **PR 6: LayerNorm v2.** One block (or one warp) per row. Reduction with `__shfl_down_sync`, plus shared memory across warps.
* **PR 7: Softmax v2 (warp reduction) and v3 (online single-pass softmax).**
* **PR 8: Attention v2.** Shared-memory tiling of K and V, which the PDF requires. Optionally reuse the online softmax.
* **Gate:** every v2 passes against the CPU, and every v2 is measured against v1 with the same metrics.

### Stage 3: Phase 2, pipeline optimization (25%)
One PR per change, so each speedup is measured on its own:
* **PR 9:** pick the best version per op. This may need a small change so each op can use a different version.
* **PR 10:** remove the 3 `cudaMemcpy2D` QKV split copies. Needs a strided attention variant; check the signature rule first.
* **PR 11:** fuse kernels, for example residual + LayerNorm.
* **PR 12:** CUDA Graph capture of the whole forward pass, and/or streams where independent work exists. Measure honestly: a slower result is still a finding.
* **Gate:** end-to-end PASS at 2e-2, plus a table of each change and its measured speedup.

### Stage 4: report (20%)
* **PR 13:** write the report in LaTeX. The template is still missing (discuss later).
  * Figures: per-kernel bar chart (CPU / v1 / v2), and a pipeline waterfall chart.
  * Optional: a size sweep (vary T and B) to show where each optimization starts to matter (Gustafson, Lecture 07).

### Extras, only if time allows
* FlashAttention-style fused attention.
* Size sweeps.
* Roofline-style % of peak bandwidth for every kernel.

## 6. Lecture map (what to read, and when)

| Lecture | Topic | Use in project | Read before |
|---|---|---|---|
| 01 | Course intro, grading | Grading rules (section 3) | now |
| 02 | Parallel architectures | Background: SIMT, warps | optional |
| 03 | Data-parallel thinking | Map vs reduce, map fusion (slide 14) | PR 1, PR 11 |
| 04 | Spark | Not relevant | skip |
| 05 | Parallel algorithm design | Profile first, decomposition, reductions | PR 0 |
| 06 | Programming models | Background only | skip |
| 07 | Parallel performance | Speedup, efficiency, Amdahl, work/span: the vocabulary for the **report** | Stage 4 |
| 08 | CUDA basics | Kernels, grid/block/thread, cudaMalloc/cudaMemcpy, bounds guard | **PR 1** |
| 09 | CUDA execution and memory model | Warps, divergence, `__shared__`, `__syncthreads` | PR 2-4 |
| 10-12 | CUDA performance optimization | Streams, pinned memory, CUDA Graphs (p26-30); coalescing and float4 (p37-52); shared-memory tiling and bank conflicts (p60-73); occupancy (p76-86); warp shuffle reduction (p90-92) | Stages 2-3 |
| Optimization Example | Reduction, 7 versions | **The template for the report**: one table row per optimization, methodology over raw gains | PR 6, Stage 4 |

## 7. PR description template

```markdown
## Goal (what this PR earns in the grade)
Phase X, <kernel>. Evaluated on: <correctness | measured speedup | explanation>.

## What changed (macro)
2-4 sentences, plain English. Thread mapping: one <thread|warp|block> per <element|row|query>.

## Key code (with line-by-line explanation)
<10-30 line snippet of the kernel>

## Proof
- Test output (PASS line with max abs diff)
- Timing: version N: X ms/launch (avg over R runs), spread across 3 runs
- nvprof metrics before/after (when relevant)

## Why the number is what it is
What limits this kernel (memory bandwidth? launch overhead? divergence?). Evidence.

## What you must be able to explain (oral prep)
3-5 questions with short answers.

## Notes for the report
One paragraph that can go straight into the report.
```

## 8. How to use EGM and pstack here (keep it small)

| Need | Tool | Why |
|---|---|---|
| Agree on this roadmap | `/egm:egm-brainstorm` (now) -> optional `/egm:egm-review docs/ROADMAP.md` | A fresh-context reviewer catches gaps in the plan. It writes documents, not code. |
| Build one PR with rigor | `/pstack:poteto-mode` with the PR's goal | Its feature/perf playbooks follow measure -> change -> verify. |
| Phase 3 optimization loops | `/pstack:poteto-mode` "hillclimb" or "perf" playbook | One hypothesis per step, before/after numbers. Matches what the report needs. |
| Trust a number before it goes in the report | `/pstack:benchmark-checklist`, `principle-explain-the-number` | Forces "what limits this?" and run-to-run spread. |
| Learn a merged PR | `/pstack:teach` (or `how` / `why`) | Explains the code at your pace. Use it as oral-exam prep. |
| Stress-test a kernel | `/pstack:interrogate` | Adversarial review. Only findings proven by a run survive. |

Caveats:
* pstack was written for Cursor. Its multi-model panels (for example Gemini) and Cursor-only features are skipped in Claude Code.
* Both plugins add overhead. Use them where rigor pays (Phase 3 kernels, report numbers), not for GELU v1.
* None of them can reach the cluster unless SSH works without a password prompt (see open questions).

## 9. Open questions

1. ~~Which GPU?~~ L4 / sm_89 / nvcc 11.8 / cmake 3.25. Still open: are all GPU nodes L4? How do we pin the node type in OAR?
2. Can the assistant run cluster commands for you? That needs key-based SSH (`~/.ssh/config` alias `dicluster`). Otherwise, you run them and paste the output.
3. ~~Solo?~~ Authorized. Still open: the course policy on AI assistance (declare it in the report).
4. ~~Private repo?~~ The user chose public.
5. Do you have the deadline and the report template?
