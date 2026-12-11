# CUDA GPT-2 Block — Concepts Brief

* **Author:** Radesh Govind
* **Date:** 2026-12-04
* **Status:** after Goldfish review round 1 (full findings in `brainstorm_review_report.md`)

## Overview

A solo student who is new to CUDA writes the five forward-pass kernels of a GPT-2 pre-LayerNorm block: GELU, residual add, LayerNorm, softmax and causal attention. Each gets a naive version and optimized versions. The student then optimizes the end-to-end block and writes a 4-page performance report.

* **Hardware:** NVIDIA L4 (sm_89, CUDA 11.8) on the DI cluster, scheduled with OAR.
* **Specification:** the course starter kit (`MEI-ParallelComputingLabs/compar2627_project2`). It fixes the launcher signatures, the CPU reference, the tests and the pipeline driver.
* **Delivery:** one PR per step. Each PR carries proof (tests and timings), attribution of prior work (mainly llm.c: ideas only, no copied code) and preparation for the oral exam.
* **Grading:** Phase 1 30%, Phase 2 25%, Phase 3 25%, report 20%. There is also an individual practical test with a possible oral discussion.

## Analysis

The overall shape held up under review:
* v1 before v2;
* versions kept side by side in the launcher's `switch`;
* one measured change per PR;
* Phase 1, then Phase 3, then Phase 2.

The review found four blockers. The first one was verified by hand: the GELU test calls `check_tensor` and throws away the result.

1. **The tests can report PASS when the output is wrong.**
   * The GELU test ignores its own check.
   * `check_tensor` uses `d > maxdiff`, which is always false for NaN, so all-NaN output passes.
   * In the default build `CUDA_CHECK` does nothing, so a failed launch looks like a large speedup.
   * `block_forward` checks a buffer that the untimed warm-up run already filled correctly.
   * **Resolution:** a "harness hardening" PR before any kernel. It asserts the GELU result, adds a NaN check to our test code, uses `-DCHECK` builds for correctness runs, and clears outputs before the timed runs.
2. **Streams and CUDA Graphs don't fit the fixed launchers.** Every launcher uses the legacy default stream and takes no stream argument.
   * **Resolution:** each kernel file gets an internal `*_forward_stream(..., cudaStream_t)` function. The required launcher calls it with stream 0, so its signature does not change.
3. **The plan still asks for nvprof metrics, which this GPU cannot produce.**
   * **Resolution:** fix a set of metrics that need no hardware counters:
     * cudaEvent time (median and spread over several runs);
     * effective GB/s against the measured ceilings (232 GB/s DRAM, about 1.3 TB/s when data stays in L2);
     * warm and cold L2 runs;
     * `-Xptxas -v` register and shared-memory use;
     * occupancy from the CUDA API;
     * SASS instruction inspection (for example, confirming that `LDG.E.128` appears for float4 loads), in place of load/store efficiency.
   * Ask the professor whether this set is acceptable.
4. **The pipeline table can't be reproduced from one commit.** `block_forward` uses one `version` number for all kernels, and Phase 2 changes would overwrite each other in place.
   * **Resolution:** keep every pipeline variant selectable at run time from the same commit, so each row of the report table can be re-run.

The main major finding is that **Phase 2 has to deliver what the PDF names: asynchronous operations and streams.**
* A cheap and legitimate way: split the QKV projection into three `linear_forward_cublas` calls on slices of the weight matrix.
  * This removes the three `cudaMemcpy2D` copies.
  * It creates three independent pieces of work that can overlap on separate streams.
  * It needs no signature change.
* CUDA Graphs then target the measured launch cost of about 1.4–3 µs per launch.

**The core trade-off.** The pipeline must stay simple to grade (`./bin/block_forward N gpu` must keep its meaning) and also expose several optimized variants. The resolution is to make variants explicit options selected at run time rather than edits to the baseline.

## Goals vs. Non-Goals

* **In scope:**
  * v1 of all five kernels, passing the hardened tests;
  * v2 and later of each kernel, compared three ways (CPU / v1 / v2);
  * pipeline changes measured one at a time, including streams and graphs;
  * a report built on the fixed measurement set;
  * attribution recorded in each PR and in `LOGS.md`.
* **Out of scope:** backward pass, training, fp16 or tensor cores, real model weights, changing the reference or the launcher signatures, full FlashAttention-2 (only an optional extra).

## Alternatives Weighed

* **Follow the PDF order (Phase 2 before 3).** Rejected by the author: Phase 2's first lever, "best version of each kernel", needs the Phase 3 versions to exist.
* **Profile with nvprof, ncu or nsys.** Rejected for now: nvprof does not support cc ≥ 8.0, ncu fails with ERR_NVGPUCTRPERM, and nsys 2022.4 crashes on this GPU. A newer nsys in the home folder and admin access will be tried in PR 0.
* **Change the launcher signatures to add streams.** Rejected: the starter kit forbids it. Internal stream-taking functions are used instead.
* **Copy llm.c kernels.** Rejected by the author: study the idea, write our own code, cite the source.
* **Use streams to overlap host↔device copies.** Rejected as a measured gain: `block_forward` times compute only, from device input to device output.

## Key Decisions & Staging for Next Steps

**Decided**
* Work order: PR 0 (import starter kit and cluster scripts), then PR 0.5 (harness hardening), Phase 1, Phase 3, Phase 2, then the report.
* Measurement set as in blocker 3.
* Internal stream-taking functions as in blocker 2.

**Decided 2026-12-04 (the student accepted the recommendations)**
* `block_forward <kernel-version> gpu <pipeline-variant>`: a third argument, so the documented command keeps its meaning.
* QKV copies are removed by splitting the matmul into three `linear_forward_cublas` calls on weight slices.
* Minimal edits to the starter kit's `CMakeLists.txt` and tests, each recorded in `LOGS.md` and the PR.

**Previously open (now resolved above)**
1. **The `block_forward` argument.** Reuse `version` for pipeline variants, or add a third argument (for example `block_forward <kernel-version> gpu <pipeline-variant>`) so the documented command keeps its meaning. *Recommended: the third argument.*
2. **How to remove the QKV copies.** Split the matmul into three slices (recommended: no signature change, and it enables streams), or add an attention version that reads the packed buffer.
3. **How far to edit the starter kit's `CMakeLists.txt` and tests** (it is not listed as editable). *Recommended: minimal edits, each one recorded in `LOGS.md` and the PR.*

**Questions for the professor (one email, before PR 1)**
* Is the L4 the GPU used for grading?
* Is the substitute measurement set acceptable, given that nvprof and ncu don't work?
* Can GPU counter access be enabled, or a newer nsys be installed?
* Where is the report template?
* Which grade formula applies?
* What is the deadline?
* What is the policy on AI assistance?
