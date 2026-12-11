# CUDA GPT-2 Block: Design and Build Plan

*   **Author:** Radesh Govind
*   **Status:** Proposed
*   **Date:** 2026-12-04
*   **Predecessor:** [`concepts_brief.md`](../reviews/concepts_brief.md) ("the brief"; after Goldfish review round 1)
*   **Supersedes:** the stage and PR lists in [`docs/ROADMAP.md`](../ROADMAP.md) sections 4-5, where the two disagree

--------------------------------------------------------------------------------

## Overview

This project writes the five CUDA kernels of one GPT-2 transformer block
(forward pass only): GELU, residual add, LayerNorm, softmax and causal
multi-head attention. Each kernel gets a simple version 1, then one or more
optimized versions. After that, the whole block (`block_forward`) is
optimized as a pipeline, and a 4-page report explains every measured result.

The work is done alone by a student who is new to CUDA. It runs on an NVIDIA L4
(sm_89, CUDA 11.8) on the DI cluster, through the OAR scheduler. The course
starter kit (`MEI-ParallelComputingLabs/compar2627_project2`) is the
specification. It fixes the launcher signatures, the CPU reference, the tests,
the tolerances and the pipeline driver. The assignment handout,
[`docs/ComPar2627-Project2.pdf`](../ComPar2627-Project2.pdf), is called "the
PDF" below.

Problem sizes, fixed by the kit (`src/assemble/block_forward.cu`,
`src/project/attention_forward.cu`):

| Symbol | Meaning | Value |
|---|---|---|
| B | batch size | 8 |
| T | sequence length | 128 |
| C | channels (model width) | 256 |
| NH | attention heads | 4 |
| HS | head size, C / NH | 64 |
| ROWS | B x T, rows seen by row-wise ops and GEMMs | 1024 |
| MAX_T | compile-time bound on T in attention v1 | 256 |

This document is the build plan that the pull requests (PRs) follow. It states:

*   what each phase must deliver and how it is graded;
*   the PR breakdown and the order of work;
*   how performance is measured when no hardware profiler works on this GPU;
*   how prior work (mainly llm.c) is used and credited.

## The Problem

The grade depends on numbers and explanations, not only on working code. The
assignment asks for a per-kernel comparison (CPU / v1 / v2) and a per-change
pipeline table, each with an explanation of *why* the time changed. Four
things stand in the way of producing those numbers honestly:

1.  **The starter-kit tests can report PASS for wrong output.**
    *   `test/gelu_forward_test.cu` calls `check_tensor` and ignores the
        result, so the GELU test cannot fail.
    *   `check_tensor` tests `d > maxdiff`, which is false for NaN, so an
        all-NaN output passes.
    *   Without `-DCHECK`, `CUDA_CHECK` does nothing. A kernel that fails to
        launch then looks like a very fast kernel.
    *   In `block_forward`, the untimed warm-up pass fills the output buffer.
        If the timed passes fail, the check still reads the warm-up's correct
        result.
2.  **The profilers named by the assignment do not run on the L4.** nvprof
    refuses compute capability 8.0 and above, ncu fails with
    `ERR_NVGPUCTRPERM` (no counter access), and the installed nsys 2022.4.2.1
    crashes. The professor's answer (2026-12-04) was to use `nsys profile` or
    cudaEvents. So per-kernel hardware metrics such as `gld_efficiency` or
    achieved occupancy cannot be collected.
3.  **The timings measure L2 cache, not DRAM, unless we say otherwise.** Every
    tensor is 1-4 MB and the L2 is 48 MB. The tests time 100 back-to-back
    launches on the same buffers, so the data stays in L2 (about 1.3 TB/s
    measured) instead of DRAM (about 232 GB/s measured). Launch cost (about
    1.4-3 µs) is also a large share of a kernel that runs for a few µs.
4.  **The pipeline cannot show each change on its own as given.**
    `block_forward` passes one `version` number to every kernel and takes no
    stream argument, and the launcher signatures must not change. Without a
    plan, Phase 2 changes would overwrite each other, and no single commit
    could reproduce every row of the pipeline table.

The proposed solution, in short: harden the tests before writing any kernel;
measure with cudaEvents, effective bandwidth and compiler/occupancy data;
keep every kernel version and every pipeline variant selectable at run time
from the same commit; and make one measured change per PR.

## Goals

Each goal names the phase it serves and how it is checked.

*   **G0. Trustworthy harness (not graded, blocks everything).** A wrong
    kernel output, a NaN output or a failed launch makes the test fail. Checked
    by deliberately broken stubs that must FAIL before PR 1 starts.
*   **G1. Phase 1 (30%): correct naive kernels.** Version 1 of all five
    kernels passes its test: max absolute difference ≤ 1e-3 (≤ 1e-4 for the
    residual add), in a `-DCHECK` build. `./bin/block_forward 1 gpu` passes
    end to end at 2e-2.
*   **G2. Phase 3 (25%): optimized kernels.** Each of the five kernels has at
    least one version 2+ that passes the same test. Each is measured against
    its v1 and against the CPU with the same method (G4), and each result is
    explained, including results where v2 is not faster.
    *   Attention v2 uses shared-memory tiling of K and V, which the
        assignment requires.
*   **G3. Phase 2 (25%): optimized pipeline.** `block_forward` with its best
    configuration passes at 2e-2 and is faster than the all-v1 pipeline.
    Every pipeline change has its own row in a table (time, speedup, reason),
    and every row can be re-run from the final commit by a command-line
    argument.
    *   The changes include asynchronous work with CUDA streams and CUDA
        Graphs, because the assignment names them, even if the measured gain
        is small or negative.
*   **G4. One fixed measurement method.** Every number in the report comes
    from the same method on an `alakazam` L4 node: cudaEvent time as the
    median and spread of several runs, warm and cold L2, effective GB/s
    against the measured ceilings, and compiler and occupancy data. The method
    is described in this document and stated in the report as a limitation.
*   **G5. Report (20%).** A 4-page report built from the PR notes: per-kernel
    table (CPU / v1 / v2+), pipeline table, and the method shown as
    hypothesis -> change -> measurement -> explanation (the course's
    Optimization Example).
*   **G6. Oral-exam readiness and attribution.** Every PR records where its
    ideas came from, what was taken, what was changed, and 3-5 questions the
    student must be able to answer. No code is copied from llm.c or other
    sources.

## Non-Goals

*   Backward pass or training.
*   fp16, bf16 or tensor cores. Everything stays fp32.
*   Real GPT-2 weights or text output. The inputs stay synthetic, with fixed
    seeds.
*   Changing the CPU reference, `include/reference.h`, the launcher
    signatures in `include/project.h`, or `src/assemble/linear_forward.cu`.
*   Writing our own matrix multiply. cuBLAS is used for every linear layer.
*   Overlapping host-device copies with streams as a measured gain.
    `block_forward` times device-to-device compute only, so such overlap would
    not appear in the number.
*   Hardware-counter metrics (`gld_efficiency`, achieved occupancy, DRAM
    utilization) unless counter access or a working nsys appears. The plan
    must not depend on them.
*   A full FlashAttention-2 kernel. It is an optional extra only.

## Open Questions

*   **Deadline.** Unknown. Until it is known, the PR plan fixes an order but
    not dates. The "Drop if late" column in the Detailed Implementation Plan
    marks which PRs can be dropped if time runs short.
*   **Report template.** Not yet provided. The report PR assumes LaTeX, 4
    pages plus one extra page for sources and AI-assistance disclosure.
*   **Grading GPU.** Is the L4 the GPU used for grading, and are all
    `alakazam` nodes L4? The plan assumes yes and pins `cluster='alakazam'`.
*   **AI-assistance policy.** Not yet known. The plan declares AI assistance
    in the report's extra page regardless.
*   **Working nsys.** Whether a newer Nsight Systems in `~/opt` runs on an
    `alakazam` node. Tried in PR 0 (`scripts/try_nsys.sh`); a supplement if it
    works, never a dependency.

## Critical User Journeys (CUJs)

### CUJ 1: Add one kernel version in one PR

*   **Given**: a branch off `main` where all existing tests pass in a `-DCHECK`
    build on an `alakazam` node.
*   **When**: the student adds `case N` to one launcher's `switch`, adds the
    matching `TEST(..., VN)` case, and runs the build, test and measurement
    scripts through OAR.
*   **Then**: the new test passes; the earlier versions still pass; the results
    CSV gains rows for vN with the same columns as v1; the PR description
    follows the template (goal, key code, proof, why the number is what it is,
    oral questions, report paragraph, attribution).

### CUJ 2: The grader runs the documented commands

*   **Given**: the final commit, built as the starter-kit README says.
*   **When**: the grader runs `./bin/<op>_forward_test`,
    `./bin/block_forward 2 gpu` and `./bin/block_forward 1 cpu`.
*   **Then**: every command behaves as the starter-kit README describes. The
    two-argument form of `block_forward` keeps its original meaning.

### CUJ 3: Re-run any row of the report

*   **Given**: the final commit and the report.
*   **When**: someone runs the command printed under a table row (for example
    `./bin/block_forward 1 gpu 4` or a measurement-script call for one
    kernel version).
*   **Then**: the result is within the run-to-run spread reported for that row.
    No checkout of an older commit is needed.

### CUJ 4: Oral exam on any submitted line

*   **Given**: the merged PRs and `LOGS.md`.
*   **When**: the examiner points at a kernel or a pipeline change.
*   **Then**: the PR description for that change holds the explanation, the
    measured evidence and the source of the idea, so the student can revise from
    it.

## Technical Plan (Architecture)

### 1. Repository layout and the starter kit

The starter kit is merged into this repository with its history kept: it is
added as an `upstream` git remote and merged once in PR 0. Later fixes from the
professor can then be merged with `git merge upstream/main`.

```text
cuda-gpt2-block/
  include/            starter kit; project.h, reference.h, linear_forward.h unchanged
    project_ext.h     NEW: stream-taking and fused functions (declarations only)
  src/project/        our kernels: one .cu per op, versions as switch cases
  src/assemble/       block_forward.cu (edited: pipeline variants), linear_forward.cu (unchanged)
  src/reference/      unchanged (CPU oracle)
  src/common/         unchanged
  test/               starter-kit tests + hardening edits + one TEST per version
  scripts/            sync, build, run-on-OAR, measure (shell)
  results/            CSV per PR + figures
  docs/designs/       this document
  report/             LaTeX report (last stage)
```

Rules for the protected files:

*   Never edited: `src/reference/*`, `include/reference.h`,
    `src/assemble/linear_forward.cu`, and the existing declarations in
    `include/project.h`.
*   Edited as the starter kit allows: `src/project/*`,
    `src/assemble/block_forward.cu`, `test/*`.
*   Edited only if needed, each edit logged in `LOGS.md` and the PR:
    `CMakeLists.txt` and `test/CMakeLists.txt` (for example to add a
    measurement target or `-Xptxas -v`).

New functions that the pipeline needs (stream-taking versions, fused kernels)
are declared in a new header `include/project_ext.h`. This leaves
`project.h` byte-for-byte as the kit ships it, so "the launcher signatures did
not change" can be checked with `git diff upstream/main -- include/project.h`.

### 2. Harness hardening (PR 0.5)

Before any kernel is written, the tests are changed so that the five holes
below can no longer hide a wrong result. All three programs that judge an
output (the tests, `bench_kernels` and `block_forward`) use the same helpers
from one new header, `include/check_ext.h`, so the check cannot differ
between them:

| Hole | Fix | How we prove the fix |
|---|---|---|
| GELU test ignores `check_tensor`'s result | Wrap it in `EXPECT_TRUE(...)` like the other tests | Empty GELU stub must FAIL |
| `check_tensor` passes NaN | Before every `check_tensor` call (tests, bench and `block_forward`), count non-finite values in the output (`std::isfinite`) and fail if the count is not 0. `src/common/check_tensor.cpp` stays unchanged | A stub that writes NaN must FAIL |
| Output buffer may already hold a correct answer | Fill every output buffer with NaN (`cudaMemset` to `0xFF` bytes, which is a NaN pattern for float) before the checked launch | An empty stub that writes nothing must FAIL |
| Without `-DCHECK`, `CUDA_CHECK(call)` is just `(call)`, and each kit launcher already calls `cudaGetLastError()`, which clears a launch error before anyone else can see it | Do not rely on reading the error later. A launch that never ran leaves the NaN-filled output untouched, so the non-finite count catches it in every build. Errors raised while a kernel runs are sticky, so the helper also checks the return value of `cudaDeviceSynchronize()` before reading the output. Correctness runs still use a `-DCHECK` build | A launch with 2048 threads per block must FAIL in both builds |
| `block_forward` checks a buffer the warm-up already filled, with bare `check_tensor` | Fill `b.resid2` with NaN after the warm-up, and before its `check_tensor` count non-finite values and exit 1 if any | Breaking the timed path must FAIL the end-to-end check |

The holes and their fixes are described in the report as part of the method;
they are not emailed to the professor, because we fix them ourselves.

### 3. Kernel versions

Each `src/project/<op>_forward.cu` keeps the kit's structure: one launcher,
one `switch (version)`, one `case` per version, earlier versions never
removed. Each version has its own `TEST(<Op>Forward, VN)` at the bottom of
its test file, so `--gtest_filter='*VN'` runs one version.

Each launcher is split in two:

```text
// project.h (unchanged):
void layernorm_forward(int version, float* out, ..., float eps);
      -> calls layernorm_forward_stream(version, out, ..., eps, /*stream=*/0)

// project_ext.h (new):
void layernorm_forward_stream(int version, float* out, ..., float eps, cudaStream_t s);
      -> switch (version) { case 1: kernel1<<<grid, block, 0, s>>>(...); ... }
```

The required launcher keeps its exact signature and behaviour (stream 0). The
pipeline can call the `_stream` form to put work on other streams or inside a
CUDA Graph capture.

Planned versions (the Detailed Implementation Plan gives the full list):

| Op | v1 (Phase 1) | v2+ (Phase 3) |
|---|---|---|
| GELU, residual | one thread per element | `float4` loads and stores + grid-stride loop |
| LayerNorm | one thread per row, mean then variance then normalize | one warp per row, `__shfl_down_sync` reductions; optionally one block per row with shared memory |
| Softmax | one thread per row: max, exp+sum, divide | v2 warp per row (rows are T = 128 wide); v3 online single-pass softmax |
| Attention | one thread per (b, h, t) query row, `scores[MAX_T]` in registers/local memory | v2 K and V tiles in shared memory, reused by the queries of a block, masked tiles skipped |

### 4. Pipeline variants (`block_forward`)

The command line gets an optional third argument:

```text
./bin/block_forward [kernel-version] [gpu|cpu] [pipeline-variant]
```

*   With two arguments, or with `pipeline-variant = 0`, the program behaves as
    the starter kit ships it: every op uses `kernel-version`, one launch per
    op, three `cudaMemcpy2D` copies for Q, K and V.
*   Each variant `>= 1` is one row in a fixed table compiled into
    `block_forward.cu`. The table lists, for each variant: the version of
    each op, how Q/K/V are produced, which fusions are on, whether streams are
    used, and whether the pass is replayed from a CUDA Graph.
*   For variants `>= 1` the per-op versions come from the table, and
    `kernel-version` is ignored with a printed note. This keeps each report
    row tied to one fixed configuration.
*   Each variant names its **base** variant and adds one change to it, so a
    row's speedup is measured against its base, not against the row above.
    Variant 1 is the exception: it switches every op to its best version at
    once, and the per-op gains are already in the kernel table.
*   The pipeline has no softmax step: the kit's `gpu_forward` never calls
    `softmax_forward`, because attention computes its own softmax. Softmax
    v2/v3 appear only in the per-kernel table.

| Variant | Base | Change | If it is slower than its base |
|---|---|---|---|
| 0 | none | kit as shipped (all ops at `kernel-version`) | n/a |
| 1 | 0 | best version per op | n/a (each choice is already measured) |
| 2 | 1 | QKV as three sliced cuBLAS calls, no copies | keep the row as a negative result |
| 3 | faster of 1 and 2 | fused residual + LayerNorm | keep the row as a negative result |
| 4 | 3 | Q, K, V projections on three streams (always uses the sliced calls) | keep the row; if 3 did not use slicing, the row turns on slicing and streams together and the report says so |
| 5 | 4 | whole pass replayed from a CUDA Graph | keep the row as a negative result |

**Rule for "faster".** The GPU clock cannot be locked, so a change counts as
faster only if its warm median is below the other option's minimum.
Otherwise the two are treated as equal and the simpler option is kept.

```mermaid
flowchart LR
  V0["0: kit baseline (all v1)"] --> V1["1: best version per op"]
  V1 --> V2["2: QKV as 3 sliced cuBLAS calls (no copies)"]
  V1 -.->|if 2 is not faster| V3
  V2 --> V3["3: fused residual + LayerNorm"]
  V3 --> V4["4: sliced Q, K, V projections on 3 streams"]
  V4 --> V5["5: whole pass replayed from a CUDA Graph"]
```

If a change makes the pass slower, it still gets its row as a measured
negative result. The table above fixes in advance which base each later
variant uses in that case, so every row maps to one integer argument.

**QKV without copies.** `linear_forward_cublas` computes `y = x W^T` with
`W` stored as `[out_features, in_features]`. The rows of `qkv_w` for Q, K
and V are three contiguous `C x C` blocks, so three calls with
`d_W + i*C*C` write Q, K and V straight into their own buffers. The linear
layer has no bias, so no bias slicing is needed. Risk: three small GEMMs
(M = 1024, N = 256, K = 256) may cost more than one larger GEMM plus three
copies. If so, variant 2 is recorded as a negative result and variant 3
builds on variant 1. There is no packed-buffer fallback (Alternative E):
variant 4 needs the three separate calls anyway, because they are the
independent work the streams overlap.

**Streams and Graphs.** The legacy default stream serializes everything, so
variant 4 uses non-blocking streams and events: the three projections run on
three streams, and attention waits for all three through
`cudaStreamWaitEvent`. Each stream gets its own cuBLAS handle, set once with
`cublasSetStream`, so concurrent GEMMs do not share one handle's workspace.
The timing events stay on the main stream, after the join. Variant 5 captures one forward pass with
`cudaStreamBeginCapture` / `cudaStreamEndCapture` once, outside the timed
region, then times `cudaGraphLaunch`. Capture and instantiation cost is
measured and reported separately.

### 5. Measurement method (no hardware counters)

Every number in the report comes from this method. It needs only cudaEvents,
the compiler and the CUDA runtime, so it runs on the L4 as it is.

| Metric | How it is obtained | What it answers |
|---|---|---|
| Time per launch, warm | cudaEvents around R back-to-back launches, repeated K times; report the median and min-max of the K averages | How fast the kernel is when its data is in L2 (the tests' own setting) |
| Time per launch, cold | Before each launch, write a 96 MB scratch buffer (2x the 48 MB L2) to evict the data, then time that one launch with events; K repeats, median and min-max | How fast it is when data comes from DRAM |
| Effective bandwidth | minimum bytes read + written by the op / time. Byte formulas per op are fixed in the measurement script | How close the kernel is to the memory ceiling |
| Ceilings | Our own copy kernel: about 232 GB/s from DRAM, about 1.3 TB/s from L2 (re-measured with spread in PR 0) | What "% of peak" is measured against. The 300 GB/s datasheet figure is quoted but not used |
| Launch overhead | Empty kernel, back-to-back, same K-repeat method | Whether a kernel's time is mostly launch cost |
| Registers, shared memory, spills | `-Xptxas -v` compile output | Why occupancy is what it is; whether `scores[MAX_T]` spills |
| Theoretical occupancy | `cudaOccupancyMaxActiveBlocksPerMultiprocessor` for the chosen block size | Replaces nvprof's achieved occupancy |
| Instruction check | `cuobjdump -sass` on the built binary, grep for specific instructions (for example `LDG.E.128` for `float4`, `SHFL` for warp shuffles) | Replaces load/store efficiency metrics: shows the optimization reached the machine code |
| End-to-end time | `block_forward` printed time, run K times as separate processes; median and min-max | Pipeline table rows |
| nsys timeline (supplement) | `nsys profile` with a newer nsys in `~/opt`, tried in PR 0; used only if it works on an `alakazam` node | Per-kernel breakdown of the pipeline; never required |

Run protocol:

*   Correctness first: `-DCHECK` build, all tests. Timing second: Release
    build without `-DCHECK`, plus the NaN-fill and non-finite check from
    `include/check_ext.h`.
*   All runs go through OAR on `cluster='alakazam'`, with an exclusive node, so
    no other job shares the GPU.
*   Each CSV row records: git SHA, node name, date, op, version or variant,
    warm/cold, R, K, median, min, max, effective GB/s.
*   The GPU clock cannot be locked (no admin rights). The report states this,
    and the min-max spread shows its effect.
*   Kernels that run for less than about 10 µs are reported with the warning
    that launch cost and event resolution (about 0.5 µs) are a large share of
    the time.

**Decision D1 (decided by the author, 2026-12-04): a separate measurement
program, `bench/bench_kernels.cu`.**

*   It links the same `src/project/*.cu` files as the tests and calls the
    required launchers (or their `_stream` forms), so it times exactly the
    code the tests validate.
*   One shared timing routine serves all five ops: warm (R back-to-back
    launches, K repeats) and cold (L2 evicted by a 96 MB scratch write before
    each launch, K repeats). Output: one CSV row per (op, version, warm/cold).
*   **Correctness gate.** The bench uses the tests' sizes and seed
    (`std::srand(1234)`, the same `fill_random` ranges). Before timing it
    NaN-fills the output, launches once, and runs the same `check_ext.h`
    check as the tests (synchronize, non-finite count, `check_tensor` at the
    tests' tolerance) against the CPU reference. If the check fails, the bench
    prints FAIL and writes no timing rows. A timing can then only exist for an
    output that passed. The gate catches broken code, not copied sizes that
    drift from the tests, so the bench also prints its sizes in every run.
*   The starter-kit tests keep only the hardening edits and one `TEST` per
    version. Their own "ms/launch" line stays as the kit prints it.
*   `block_forward` is not timed by the bench. Its own printed time, run K
    times as separate processes by `scripts/measure.sh`, gives the pipeline
    rows. Cold-L2 runs are not done for the pipeline: one pass moves more
    data through L2 than any single kernel, and the report states this.
*   The two rejected options, extending the tests and timing with scripts
    only, are Alternatives H and I under Alternatives Considered.

### 6. Attribution flow

```mermaid
flowchart LR
  S["Source (llm.c, paper, blog)"] --> I["Idea written down in own words"]
  I --> C["Own code, written without the source open"]
  C --> M["Measured on the L4"]
  M --> R["PR + LOGS.md: source, what was taken, what changed, our number vs theirs"]
```

*   Every kernel version and pipeline change names its sources in the PR
    description and in `LOGS.md`, even when the idea is standard.
*   Sources are studied first, then closed while writing the code. After the
    code works, it is compared with the source, and differences are recorded.
*   No code is pasted from llm.c, flash-attention-minimal, Apex, PyTorch or
    any other source. Short API patterns (for example the CUDA Graph capture
    calls) follow the CUDA documentation and are cited as such.
*   AI assistance is declared in the report's extra page. The student must be
    able to explain every line (oral exam rule).
*   The bibliography lives in `docs/research/prior-art.md` and moves into the
    report at the end.

### 7. Order of work

```mermaid
flowchart LR
  P0["PR 0: import kit, cluster scripts, re-measure ceilings"] --> P05["PR 0.5: harness hardening"]
  P05 --> PH1["Phase 1: v1 of 5 kernels"]
  PH1 --> P06["PR 0.6: project_ext.h, stream launchers, bench"]
  P06 --> PH3["Phase 3: v2+ of 5 kernels"]
  PH3 --> PH2["Phase 2: pipeline variants 1-5"]
  PH2 --> REP["Report"]
```

Phase 3 comes before Phase 2 because Phase 2's first change ("best version
per op") needs the Phase 3 versions. The PDF numbers the phases 1, 2, 3; the
order of work does not change the grade.

Graded work comes before tooling: Phase 1 (30%) needs only the hardened
tests and `block_forward`, so it starts right after PR 0.5. The bench
(PR 0.6) is built after Phase 1 and fills in the v1 rows then, because every
row can be re-run from the final commit (CUJ 3).

## Alternatives Considered

### Alternative A: Follow the PDF order (Phase 2 before Phase 3)

*   **Pros**: matches the assignment's numbering; a working optimized pipeline
    exists earlier.
*   **Cons**: Phase 2's first change, "best version of each kernel", needs the
    Phase 3 versions. Doing Phase 2 first means measuring the pipeline twice,
    or measuring changes whose effect shifts once faster kernels arrive.
*   **Reason for Rejection**: Rejected by author: the pipeline table would be
    built on kernels that are about to change, so its rows would need to be
    re-measured. The order of work does not affect the grade.

### Alternative B: Profile with nvprof, ncu or nsys as the main method

*   **Pros**: per-kernel hardware metrics (load/store efficiency, achieved
    occupancy, DRAM utilization) are what the starter-kit README and the PDF
    ask for, and they explain a result more directly than timings.
*   **Cons**: none of them works on the L4 here. nvprof refuses compute
    capability 8.0+; ncu fails with `ERR_NVGPUCTRPERM`; nsys 2022.4.2.1
    crashes ("No GPU associated to the given UUID"). The professor said to use
    `nsys profile` or cudaEvents and did not offer counter access.
*   **Reason for Rejection**: Rejected by author: a plan that depends on tools
    that do not run cannot produce numbers. The counter-free set in Technical
    Plan section 5 replaces them, and nsys stays a bonus if a newer version
    works.

### Alternative C: Change the launcher signatures to take a stream

*   **Pros**: the simplest way to run kernels on other streams or inside a
    CUDA Graph capture.
*   **Cons**: the starter kit forbids changing the signatures in
    `include/project.h`; the tests and the grader's commands depend on them.
*   **Reason for Rejection**: Rejected by author: it breaks the specification.
    Internal `*_forward_stream(..., cudaStream_t)` functions in
    `include/project_ext.h` give the same ability, and the required launcher
    calls them with stream 0.

### Alternative D: Reuse the `version` argument for pipeline variants

*   **Pros**: no new command-line argument; the documented form
    `block_forward N gpu` already exists.
*   **Cons**: `version` already means "kernel version for every op". Giving it
    a second meaning changes what `./bin/block_forward 2 gpu` does, which the
    grader runs as documented (CUJ 2).
*   **Reason for Rejection**: Rejected by author (2026-12-04): the third
    argument `[pipeline-variant]` keeps the two-argument command's meaning.

### Alternative E: Remove the QKV copies with an attention version that reads the packed buffer

*   **Pros**: the starter-kit README suggests it; one cuBLAS call stays one
    call; no extra launches.
*   **Cons**: needs a new attention entry point with a row-stride parameter
    (declared in `project_ext.h`), and a second copy of each attention version
    that reads strided data. The three Q/K/V projections stay one piece of
    work, so streams have nothing independent to overlap.
*   **Reason for Rejection**: Rejected by author (2026-12-04), including as a
    fallback: it adds a second attention entry point and test only to rescue
    one row, and it leaves the streams variant nothing to overlap. If the
    sliced calls are slower, that is recorded as a negative result
    (Technical Plan section 4).

### Alternative F: Overlap host-device copies with compute using streams

*   **Pros**: the classic stream example from Lectures 10-12; easy to show on
    a timeline.
*   **Cons**: `block_forward` times device input to device output only;
    copies are outside the timed region.
*   **Reason for Rejection**: Rejected by author: the gain cannot appear in the
    measured number. Streams are used only where independent device work
    exists (the three projections).

### Alternative G: Copy or closely adapt llm.c kernels

*   **Pros**: llm.c's `dev/cuda/` has kernels with the same names and
    numbered versions, already tuned and validated.
*   **Cons**: academic-integrity risk (the instructor almost certainly knows
    llm.c), and the individual practical test and oral exam require the
    student to explain every line.
*   **Reason for Rejection**: Rejected by author: study the idea, close the
    source, write our own code, then compare and cite (Technical Plan
    section 6). llm.c's published results are reproduced and explained on the
    L4 where useful (for example its tiled attention v2 being slower than v1).

### Alternative H: Put warm/cold timing inside the starter-kit tests (D1 option A)

*   **Pros**: correctness and timing in one place per kernel; no new program.
*   **Cons**: larger edits to graded test files; the timing code repeated in
    five files; harder merges from `upstream`.
*   **Reason for Rejection**: Rejected by author (2026-12-04, decision D1):
    a separate `bench/bench_kernels.cu` keeps the graded test files close to
    the kit and holds the timing code once instead of five times.

### Alternative I: Time with scripts only, using the tests' printed numbers (D1 option C)

*   **Pros**: no new timing code at all.
*   **Cons**: warm L2 only, and each sample is already an average of 100
    launches, so cold-L2 numbers, which the brief made part of the measurement
    set, cannot be produced.
*   **Reason for Rejection**: Rejected by author (2026-12-04, decision D1):
    it cannot produce cold-L2 numbers, which are part of the measurement set.

### Alternative J: Full FlashAttention-2 as attention v2

*   **Pros**: the best-known fused attention design; strong report material.
*   **Cons**: llm.c's tiled version lost to its naive one at similar sizes,
    and the full machinery (online softmax, Q tiles, dynamic shared memory) is
    a large amount of code for a CUDA beginner to explain.
*   **Reason for Rejection**: Rejected by author as the required v2: v2 is K/V
    tiling with masked tiles skipped, which the PDF requires. A FlashAttention-
    style version stays an optional extra if time allows.

## Non-Functional Requirements

*   **Reproducibility.** Every number in the report can be re-run from the
    final commit (CUJ 3). Each CSV row carries the git SHA and node name. The
    fixed seeds of the starter kit are kept everywhere, including the bench.
*   **Academic integrity.** Public repository, so every commit is visible.
    No pasted code from any source; every idea cited (Technical Plan
    section 6). AI assistance is declared in the report.
*   **Shared cluster.** OAR jobs use short walltimes (20 minutes by default),
    one node, `cluster='alakazam'`. No GPU work on the login node. `/home` is
    not backed up: git is the backup, and `results/` CSVs are committed.
*   **No secrets in the repo.** `scripts/` read the cluster login from
    `~/.ssh/config` (alias `dicluster`); no user name, key or password is
    committed.
*   **Spec conformance.** Before each merge, `git diff upstream/main --
    src/reference include/reference.h include/project.h
    src/assemble/linear_forward.cu` must be empty.

--------------------------------------------------------------------------------

## Additional Resources

*   [`concepts_brief.md`](../reviews/concepts_brief.md) and
    [`brainstorm_review_report.md`](../reviews/brainstorm_review_report.md): decisions and
    the Goldfish review findings behind them.
*   [`docs/ROADMAP.md`](../ROADMAP.md): lecture map (section 6) and the
    first PR template (section 7, replaced below).
*   [`README.md`](../../README.md): L4 facts, measured baselines, OAR workflow,
    attribution policy.
*   [`docs/research/prior-art.md`](../research/prior-art.md): llm.c and the
    bibliography.
*   Starter kit: `../prof-repo/compar2627_project2`, relative to the repository root (README, `include/`,
    `test/`, `src/assemble/block_forward.cu`).
*   [`LOGS.md`](../../LOGS.md): the professor's reply on profiling (2026-12-04).

## Future Improvements

*   **FlashAttention-style attention** (online softmax, Q tiles, no score
    buffer) as attention v3+, if time allows.
*   **Size sweeps** (vary T and B) to show where each optimization starts to
    pay, using the bench's CSV output.
*   **nsys timelines** of the pipeline variants, if a newer nsys works.
*   **Buffer reuse** in `block_forward` as an extra variant (fewer
    allocations, smaller working set in L2).

--------------------------------------------------------------------------------

## Detailed Implementation Plan

### PR overview

Every PR is one branch off `main`, one goal, and one measured change. "Drop
if late" marks what is cut first if the deadline is tight; everything else is
needed for the grade.

| PR | Goal | Phase / weight | Graded on | Drop if late |
|---|---|---|---|---|
| 0 | Import starter kit, cluster scripts, re-measure ceilings | none (blocks all) | n/a | no |
| 0.5 | Harness hardening | none (makes G1-G3 trustworthy) | n/a | no |
| 1 | GELU v1 + residual v1 | Phase 1 (30%) | tests PASS | no |
| 2 | LayerNorm v1 | Phase 1 | test PASS | no |
| 3 | Softmax v1 | Phase 1 | test PASS | no |
| 4 | Attention v1 + Phase 1 gate (`block_forward 1 gpu`, CPU baseline) | Phase 1 | test PASS + end-to-end PASS | no |
| 0.6 | `project_ext.h`, `_stream` launchers, `bench_kernels`; v1 bench rows (done after PR 4) | none (G4) | n/a | no (but see extras below) |
| 5 | GELU v2 + residual v2 (`float4`) | Phase 3 (25%) | PASS + measured vs v1 + explanation | no |
| 6 | LayerNorm v2 (warp per row); v3 (block per row) | Phase 3 | same | v3 only |
| 7 | Softmax v2 (warp per row); v3 (online) | Phase 3 | same | v3 only |
| 8 | Attention v2 (K/V tiles in shared memory, masked tiles skipped) | Phase 3 | same | no |
| 9 | Pipeline variants table + variant 1 (best version per op) | Phase 2 (25%) | end-to-end PASS + table row | no |
| 10 | Variant 2: QKV as 3 sliced cuBLAS calls | Phase 2 | same | no |
| 11 | Variant 3: fused residual + LayerNorm | Phase 2 | same | no |
| 12 | Variant 4: Q/K/V projections on 3 streams | Phase 2 | same | no (PDF names streams) |
| 13 | Variant 5: CUDA Graph replay | Phase 2 | same | no (PDF names async/graphs) |
| 14 | Report | Report (20%) | 4 pages, tables, method | no |

Extras that are cut first, in this order, if the deadline is tight (the PR
still ships without them):

1.  `scripts/try_nsys.sh` (PR 0): nsys is never a dependency.
2.  `*_kernel_info` and the printed theoretical occupancy (PR 0.6): derive
    occupancy by hand from `-Xptxas -v` and the block size instead.
3.  `scripts/sass.sh` (PR 0.6): cite SASS only where a PR needs it.
4.  `scripts/plots.py` (PR 14): tables only, no charts.
5.  Cold-L2 timing in the bench (PR 0.6): report warm numbers only and state
    the limit in the report.

Every PR also appends a `LOGS.md` entry and, from PR 1 on, adds rows to
`results/`. Each kernel PR is graded in the oral exam too, through its
"Oral prep" section (PR template, item 34).

### Target Files to Create/Modify

#### PR 0: import and cluster workflow

##### 1. Starter-kit tree (Create, by `git merge upstream/main --allow-unrelated-histories`)

*   **Type / Scope**: specification code.
*   **Proposed Changes**: add `upstream` remote
    (`MEI-ParallelComputingLabs/compar2627_project2`) and merge it. Resolve
    the only expected conflicts (`README.md`, `.gitignore`) by keeping ours
    and moving the kit's README to `docs/starter-kit-README.md`. Google Test
    is fetched by `git submodule update --init` (the kit's `.gitmodules`);
    if the submodule fails on the cluster, clone into `third_party/googletest`
    as the kit's README says and record which one was used.

##### 2. `.gitignore` (Modify)

*   **Proposed Changes**: add `build/`, `bin/`, `*.nsys-rep`, `results/raw/`.
    Keep `results/*.csv` tracked.

##### 3. `scripts/sync.sh` (Create)

*   **Type / Scope**: shell.
*   **Proposed Changes**: `rsync -az --delete` the repo (excluding `build/`,
    `bin/`, `.git/`) to `dicluster:~/cuda-gpt2-block/`. Uses the
    `dicluster` SSH alias only.

##### 4. `scripts/build.sh` (Create)

*   **Proposed Changes**: on the node, configure two build trees:
    `build-check` (`-DCMAKE_BUILD_TYPE=Release
    -DCMAKE_CUDA_FLAGS=-DCHECK -DCMAKE_CXX_FLAGS=-DCHECK`) and `build-time`
    (`-DCMAKE_BUILD_TYPE=Release`). Both with
    `-DCMAKE_CUDA_ARCHITECTURES=89` in case auto-detection fails. Builds all
    test targets, `block_forward`, and (from PR 0.6) `bench_kernels`.
    The kit's `CMakeLists.txt` hard-codes `bin/` as the output folder (a
    command-line override does not win against its `set(...)`), so the script
    builds one tree at a time and copies `bin/` to `bin-check/` or `bin-time/`
    after each. `./bin/` keeps the kit's meaning for the grader.

##### 5. `scripts/job.sh` (Create)

*   **Proposed Changes**: the OAR job body. Arguments: a mode
    (`test`, `bench`, `block`, `all`). Prints node name, `nvidia-smi -L`,
    git SHA (from a `GIT_SHA` file written by `sync.sh`, since `.git` is not
    synced), then runs `build.sh` and the chosen mode. `test` runs every
    `bin-check/*_test` binary and fails on the first FAIL.

##### 6. `scripts/submit.sh` (Create)

*   **Proposed Changes**: from the laptop: `sync.sh`, then
    `ssh dicluster oarsub -p "cluster='alakazam'" -l
    nodes=1,walltime=0:20:00 -O out.%jobid%.txt -E err.%jobid%.txt
    "./scripts/job.sh <mode>"`, then poll `oarstat -s -j` until
    `Terminated`, wait 5 s, and copy the output files back to
    `results/raw/`. Builds on the quoting lesson in `LOGS.md` (command in a
    script file, not inline).

##### 7. `scripts/measure.sh` (Create)

*   **Proposed Changes**: runs on the node. For the pipeline: runs
    `bin-time/block_forward <ver> gpu <variant>` K = 11 times as separate
    processes, parses the printed ms, appends median, min, max to
    `results/pipeline.csv`. For kernels: calls `bin-time/bench_kernels`
    (from PR 0.6) and appends its CSV output to `results/kernels.csv`.

##### 8. `tools/probe/ceilings.cu` (Create)

*   **Type / Scope**: micro-benchmark (not a project kernel).
*   **Proposed Changes**: re-measures the three ceilings with the method of
    Technical Plan section 5 (K = 11 repeats, median and min-max): copy kernel
    on 1 GiB (DRAM), copy kernel on 4 MiB repeated (L2), empty-kernel launch
    cost. Also measures the cost of the 96 MB L2-eviction write itself. Output:
    `results/ceilings.csv`. Extends the existing `tools/probe/probe.cu`
    approach; the old probe stays as the session-1 record.

##### 8a. `scripts/try_nsys.sh` (Create)

*   **Type / Scope**: shell, run once in PR 0 (as the brief decided).
*   **Proposed Changes**: installs a newer Nsight Systems CLI into `~/opt/nsys`
    (the Linux x86_64 CLI-only package from NVIDIA; no root needed), then runs
    `nsys profile --trace=cuda --sample=none --cpuctxsw=none -o
    results/raw/nsys-probe` on `bin-time/block_forward 1 gpu` (stubs are fine:
    the goal is to see whether nsys finishes) through OAR on an `alakazam`
    node. Records in `LOGS.md`: nsys version, node, and whether a
    `.nsys-rep` file was produced. No request to the admins.
*   **Outcome rule**: if it works, nsys timelines become a supplement to the
    report (per-kernel breakdown of pipeline variants). If it fails, the
    failure is recorded and nsys is dropped. Either way, no number in the plan
    depends on it.

##### 9. `README.md` (Modify)

*   **Proposed Changes**: section 3.3 points to `scripts/`; section 5 layout
    updated to the real tree; status line links this design.

**Proof for PR 0**: on an `alakazam` node, all five test binaries build and
run, and the stubs FAIL (except GELU, which wrongly passes: that is PR 0.5's
first fix and is recorded here as the "before" evidence). `results/ceilings.csv`
exists with spreads.

#### PR 0.5: harness hardening

##### 10. `include/check_ext.h` (Create)

*   **Type / Scope**: header-only helpers, in `include/` so the tests,
    `bench_kernels` and `block_forward` all reach it with the kit's existing
    include path.
*   **Proposed Changes**:
    *   `fill_nan_device(float* d, size_t n)`: `cudaMemset(d, 0xFF, n *
        sizeof(float))`.
    *   `count_nonfinite(const float* h, size_t n) -> size_t`: counts values
        where `!std::isfinite`.
    *   `sync_ok() -> bool`: `cudaDeviceSynchronize()` and return whether it
        gave `cudaSuccess` (catches errors raised while a kernel ran).

##### 11. `test/gelu_forward_test.cu`, `residual_forward_test.cu`, `layernorm_forward_test.cu`, `softmax_forward_test.cu`, `attention_forward_test.cu` (Modify)

*   **Type / Scope**: Google Test harnesses.
*   **Proposed Changes**, the same in all five:
    *   Before the checked launch: `fill_nan_device(d_out, N)`.
    *   After the checked launch: `EXPECT_TRUE(sync_ok())`; after copying
        back: `EXPECT_EQ(count_nonfinite(h_out, N), 0u)`, then
        `EXPECT_TRUE(check_tensor(...))` (adds the missing `EXPECT_TRUE` in
        the GELU test).
    *   No `cudaGetLastError()` after the timed loop: in a build without
        `-DCHECK` the kit's launchers have already cleared the error. A
        launch that failed is caught by the NaN fill and the non-finite count.
    *   Sizes, seed, tolerances and the "version N: X ms/launch" line stay
        unchanged.

##### 12. `src/assemble/block_forward.cu` (Modify, first edit)

*   **Proposed Changes**: after the warm-up pass and its
    `cudaDeviceSynchronize`, fill `b.resid2` with NaN (`fill_nan_device`).
    After the timed loop: `sync_ok()`, copy back, and before the kit's
    `check_tensor` count non-finite values; if `sync_ok()` fails or the
    count is not 0, print FAIL and exit 1. Nothing else changes in this PR.

**Proof for PR 0.5**: five "negative" runs, recorded in the PR, each must FAIL:
empty stub (writes nothing); stub writing NaN; stub writing zeros; launch with
2048 threads per block (in `bin-time`, without `-DCHECK`; it must FAIL
through the non-finite count, and the PR shows that line of output); and for
`block_forward`, a deliberately broken `gpu_forward` (for example skipping
the last residual add) on the timed passes only. The breaking stubs are
local-only and never committed. The starter kit's holes are not emailed to
the professor (emails are for blockers only, LOGS.md session 1 wrap-up); they
are described in the report's extra page and in the PR.

#### PR 0.6: extension header, stream launchers, bench (after PR 4)

##### 13. `include/project_ext.h` (Create)

*   **Type / Scope**: C++ header, declarations only.
*   **Proposed Changes**: for each op, the stream form of its launcher, same
    arguments as in `project.h` plus a trailing `cudaStream_t stream`:
    `gelu_forward_stream`, `residual_forward_stream`,
    `layernorm_forward_stream`, `softmax_forward_stream`,
    `attention_forward_stream`. PR 11 adds
    `residual_layernorm_forward_stream`.

##### 14. `src/project/*_forward.cu` (Modify, all five)

*   **Proposed Changes**: move the `switch (version)` into the new
    `*_forward_stream` function, launching with `<<<grid, block, smem,
    stream>>>`. The required launcher becomes a one-line call with stream 0.
    Unknown versions: print "unknown version N" to stderr and `std::exit(1)`,
    so a typo cannot time an empty switch. Stubs stay stubs.

##### 15. `bench/bench_kernels.cu` (Create)

*   **Type / Scope**: measurement program (`main`).
*   **Proposed Changes**:
    *   Usage: `bench_kernels <op> <version> [cpu|warm|cold|all] [K] [R]`.
        Defaults: `all`, K = 11, R = 100.
    *   Setup per op: the exact sizes, seed (`std::srand(1234)`) and
        `fill_random` ranges of the matching test file, written as one small
        function per op.
    *   Correctness gate: run the CPU reference; `fill_nan_device` the
        output, run the GPU launcher once, then `sync_ok()` +
        `count_nonfinite` + `check_tensor` with the test's tolerance. On
        FAIL, print FAIL and exit 1 with no timing rows.
    *   CPU: K repeats of the CPU reference (the same call the gate already
        makes), timed with `std::chrono::steady_clock`; one row with
        `mode = cpu`. This fills the CPU column of the per-kernel table.
    *   Warm: K repeats of (event, R launches, event); sample = ms / R.
    *   Cold: K repeats of (write 96 MB scratch buffer with a simple kernel,
        event, 1 launch, event); sample = that launch's ms.
    *   Output: one CSV line per mode to stdout:
        `sha,node,date,op,version,mode,R,K,median_ms,min_ms,max_ms,bytes,gbps`,
        where `gbps = bytes / (median_ms * 1e6)`, with `bytes` from the table below.
    *   Also prints theoretical occupancy from
        `cudaOccupancyMaxActiveBlocksPerMultiprocessor` for the kernel and
        block size the version uses. Each `*_forward.cu` exposes this through
        a small `*_kernel_info(version, &func, &block, &smem)` function in
        `project_ext.h`, so the bench does not hard-code launch settings.

    | Op | Minimum bytes moved (fp32 = 4 B) |
    |---|---|
    | GELU | 4 x (N read + N written) |
    | residual | 4 x (2N read + N written) |
    | LayerNorm | 4 x (2 x rows x C + 2C) |
    | softmax | 4 x (2 x rows x C) |
    | attention | 4 x (3 x B x T x C read + B x T x C written); also reports GFLOP/s with FLOPs = 4 x B x NH x HS x T(T+1)/2 |

##### 16. `CMakeLists.txt` (Modify, logged)

*   **Proposed Changes**: add target `bench_kernels` (sources:
    `bench/bench_kernels.cu`, the five `src/project/*.cu`,
    `src/reference/reference.cpp`, `src/common/rng.cpp`,
    `src/common/check_tensor.cpp`; `EXCLUDE_FROM_ALL`). Add
    `-Xptxas -v` only when `-DPTXAS_VERBOSE=ON` is passed, so default
    builds look like the kit's. This is the only planned CMake edit: the fused
    kernel of PR 11 lives inside `layernorm_forward.cu`, so it needs no new
    source file.

##### 17. `scripts/sass.sh` (Create)

*   **Proposed Changes**: `cuobjdump -sass bin-time/bench_kernels`, filtered
    by kernel name, then `grep -c` for a given instruction pattern (for
    example `LDG.E.128`, `SHFL`, `LDS`). Output goes into the PR's proof.

**Proof for PR 0.6**: `bench_kernels gelu 1` prints FAIL and no rows (stub).
A temporary local copy kernel run through the bench gives GB/s within the
spread of `results/ceilings.csv`, which validates the bench's arithmetic.

#### Phase 1: PRs 1-4

##### 18. `src/project/gelu_forward.cu`, `residual_forward.cu` (Modify, PR 1)

*   **Proposed Changes**: `case 1`: one thread per element, block 256,
    grid `ceil(N / 256)`, bounds guard `if (i < N)`. GELU uses the tanh
    approximation exactly as `gelu_forward_cpu` writes it (same constants,
    `tanhf`).

##### 19. `src/project/layernorm_forward.cu` (Modify, PR 2)

*   **Proposed Changes**: `case 1`: one thread per row, block 256; mean, then
    variance (two-pass, as the reference does), then normalize with
    `1/sqrtf(var + eps)`. Matches the reference's loop order to keep the
    difference well under 1e-3.

##### 20. `src/project/softmax_forward.cu` (Modify, PR 3)

*   **Proposed Changes**: `case 1`: one thread per row: max pass, `expf(x -
    max)` and sum pass, divide pass.

##### 21. `src/project/attention_forward.cu` (Modify, PR 4)

*   **Proposed Changes**: `case 1`: one thread per (b, h, t) query row,
    B x NH x T = 4096 threads, block 128. For `t2 <= t`: score = dot(q, k) x
    `1/sqrtf(HS)` into `float scores[MAX_T]`; then max, exp, sum,
    normalize; then the weighted sum of v rows. `-Xptxas -v` output in the PR
    shows whether `scores` lives in local memory (expected: yes, 1 KB per
    thread).

##### 22. `test/*_test.cu` and `results/` (Modify, every kernel PR)

*   **Proposed Changes**: no new `TEST` for v1 (the kit already has
    `V1`). From PR 5 on, each new version adds `TEST(<Op>Forward, VN)`.
    From PR 5 on, every kernel PR appends its bench rows to
    `results/kernels.csv`; PR 0.6 adds the CPU and v1 rows for all five ops.

**Phase 1 gate (end of PR 4)**: all five `V1` tests PASS in `bin-check`;
`block_forward 1 gpu` PASSES at 2e-2; `block_forward 1 cpu` time recorded in
`results/pipeline.csv` as the CPU baseline. Bench rows for v1 are added by
PR 0.6, right after this gate.

#### Phase 3: PRs 5-8

##### 23. `src/project/gelu_forward.cu`, `residual_forward.cu` (Modify, PR 5)

*   **Proposed Changes**: `case 2`: `float4` loads and stores
    (`reinterpret_cast<const float4*>`) with a grid-stride loop; a scalar tail
    loop for `N % 4`; requires 16-byte-aligned pointers (true for
    `cudaMalloc`; documented with an `assert` in `-DCHECK` builds). Proof
    includes `sass.sh` showing `LDG.E.128`. Expected result, stated in
    advance: small or no gain warm, because launch cost dominates at 1-4 MB.

##### 24. `src/project/layernorm_forward.cu` (Modify, PR 6)

*   **Proposed Changes**: `case 2`: one warp per row (C = 256, so 8 values
    per lane), block 256 = 8 rows per block, mean and variance by
    `__shfl_down_sync(0xffffffff, ...)` reductions, two-pass in registers.
    `case 3` (drop if late): one block per row with a shared-memory
    cross-warp reduction, to show when a block per row loses at C = 256.

##### 25. `src/project/softmax_forward.cu` (Modify, PR 7)

*   **Proposed Changes**: `case 2`: one warp per row (C = T = 128, 4 values
    per lane), warp-shuffle max and sum. `case 3` (drop if late): online
    softmax (Milakov & Gimelshein): one pass keeps running max and running sum,
    rescaling the sum when the max changes, then one write pass.

##### 26. `src/project/attention_forward.cu` (Modify, PR 8)

*   **Proposed Changes**: `case 2`: one block per (b, h, query tile of 32
    rows), 32 x 4 = 128 threads (4 threads per query row splitting HS).
    K and V for the current key tile (32 rows x 64 = 8 KB each) are loaded
    cooperatively into static shared memory and reused by all 32 queries.
    Key tiles entirely after the query tile's last row are skipped (causal
    mask). Scores for a query tile go to shared memory (32 x 128 x 4 B = 16 KB),
    then softmax per row, then the weighted sum with V tiles. Total static
    shared memory is 32 KB at tile 32 and 16 KB at tile 16, both under the
    48 KB static limit, so no opt-in is needed. The tile size is a
    compile-time template parameter; the PR measures 16 and 32 and keeps the
    faster as `case 2` (rule in Technical Plan section 4). Tile 64 is not
    measured: it needs 16 + 16 + 32 = 64 KB, which only fits with dynamic
    shared memory and `cudaFuncSetAttribute` (Future Improvements). Compared explicitly with llm.c's finding (tiled slower
    than naive) and explained on the L4.

**Phase 3 gate (end of PR 8)**: every V2+ test PASSES; `results/kernels.csv`
has CPU / v1 / v2+ for all five ops, warm and cold; each PR has its "why the
number is what it is" paragraph, including flat or negative results.

#### Phase 2: PRs 9-13 (all in `src/assemble/block_forward.cu` unless noted)

##### 27. `src/assemble/block_forward.cu` (Modify, PR 9)

*   **Proposed Changes**:
    *   Parse an optional third argument `pipeline-variant` (default 0); usage
        line becomes `[version] [gpu|cpu] [pipeline-variant]`; `argc > 4` is
        an error.
    *   A `struct Variant { int base; int v_ln, v_attn, v_resid, v_gelu; bool
        qkv_sliced, fuse_resid_ln, streams, graph; const char* name; }` and a
        `static const Variant VARIANTS[]` table. Entry 0 means "use the
        `version` argument for every op, nothing else on".
    *   `gpu_forward` reads the variant and branches per change. Variant 0
        follows exactly the kit's code path.
    *   The printed line adds the variant:
        `GPU (version V, variant P: <name>): X ms/forward pass (avg over 10)`.
    *   Variant 1 = best version per op, chosen from `results/kernels.csv`
        (warm median), with the choice and its evidence in the PR.

##### 28. PR 10: variant 2, sliced QKV (`block_forward.cu`)

*   **Proposed Changes**: when `qkv_sliced`, replace the QKV GEMM and the
    three `cudaMemcpy2D` with three `linear_forward_cublas(cublas, b.q|b.k|b.v,
    b.ln1_out, d.qkv_w + i*C*C, ROWS, C, C)` calls. The `b.qkv` buffer is not
    used in this path. If variant 2 is not faster than variant 1 (rule in
    Technical Plan section 4), keep the row and set variant 3's `base` to 1.

##### 29. PR 11: variant 3, fused residual + LayerNorm

*   **Proposed Changes**: `residual_layernorm_forward_stream(version,
    float* resid_out, float* ln_out, const float* a, const float* b, const
    float* w, const float* bias, int rows, int C, float eps, cudaStream_t)`
    in `layernorm_forward.cu` (declared in `project_ext.h`): one warp per
    row writes `a + b` to `resid_out` and the normalized row to `ln_out` in
    one kernel. Replaces the first residual add + LN2 pair. New test
    `TEST(LayernormForward, FusedResidual)` in `layernorm_forward_test.cu`
    compares both outputs with `residual_forward_cpu` +
    `layernorm_forward_cpu` at 1e-3.

##### 30. PR 12: variant 4, streams

*   **Proposed Changes**: create three `cudaStreamNonBlocking` streams, three
    events and two extra cuBLAS handles (one handle per stream) once in
    `run_gpu`, outside the timed region, and pass them to `gpu_forward`. Main stream s0
    records "ln1 done"; s1 and s2 wait on it; Q on s0, K on s1, V on s2, each
    on its own handle; s1 and s2 record events that s0 waits on before
    attention. All other ops on s0 via the `_stream` launchers. The timed
    region still starts and ends on s0 events, and after the loop
    `cudaDeviceSynchronize`. Always uses the sliced QKV calls, even if
    variant 2 lost on its own (Technical Plan section 4).

##### 31. PR 13: variant 5, CUDA Graph

*   **Proposed Changes**: on s0 (non-blocking), `cudaStreamBeginCapture(s0,
    cudaStreamCaptureModeGlobal)`, one `gpu_forward` with the variant-4
    settings, `cudaStreamEndCapture`, `cudaGraphInstantiate` once after
    the warm-up. The timed loop calls `cudaGraphLaunch(exec, s0)` 10 times.
    Capture + instantiate time is measured with `std::chrono` and printed on
    its own line. cuBLAS is set to s0 before capture.

**Phase 2 gate (end of PR 13)**: `block_forward V gpu P` PASSES at 2e-2 for
every P in the table; `results/pipeline.csv` has K = 11 runs (median, min,
max) per variant; `./bin/block_forward 2 gpu` (two arguments) still behaves
as the kit's.

#### PR 14: report

##### 32. `report/report.tex`, `report/figures/*`, `scripts/plots.py` (Create)

*   **Proposed Changes**: LaTeX, 4 pages + 1 extra page (sources, AI
    disclosure, starter-kit test holes). Per-kernel table and bar chart (CPU /
    v1 / v2+, warm and cold, GB/s as % of the measured ceilings); pipeline
    waterfall chart (variant 0 -> 5); method section stating the counter-free
    measurement set and its limits. `plots.py` reads only
    `results/*.csv`. Template to be swapped in if the professor provides one.

#### Documents updated along the way

##### 33. `docs/ROADMAP.md` (Modify, in this design's PR)

*   **Proposed Changes**: status line and sections 4-5 point to this design as
    the build plan; the nvprof lines (PR 1 baseline, PR 5
    `gld_efficiency`) and the strided-attention PR 10 are marked replaced.
    Section 7's PR template is replaced by the one below.

##### 34. `.github/pull_request_template.md` (Create, in PR 0)

*   **Proposed Changes**: the PR template, updated for the measurement set:

    ```markdown
    ## Goal
    Phase X (weight), <op / variant>. Graded on: <correctness | measured change | explanation>.
    ## What changed
    2-4 sentences. Thread mapping: one <thread|warp|block> per <element|row|query tile>.
    ## Key code
    10-30 lines with a line-by-line explanation.
    ## Proof
    - bin-check test output (PASS line, max abs diff, non-finite count = 0)
    - bench rows: warm and cold median [min-max] ms, GB/s, % of ceiling
    - -Xptxas -v (registers, smem, spills), theoretical occupancy
    - SASS check (when relevant)
    ## Why the number is what it is
    What limits it (launch cost / L2 / DRAM / compute / local memory). Evidence.
    ## Attribution
    Source -> what was taken -> what was changed -> their result vs ours.
    ## Oral prep
    3-5 questions with short answers.
    ## Report paragraph
    ## Starter-kit edits (if any)
    ```

##### 35. `LOGS.md` (Modify, every session and PR)

*   **Proposed Changes**: one dated entry per session (decisions, sources,
    measurements, surprises); every starter-kit edit outside the editable
    list (`CMakeLists.txt`) is recorded here and in its PR.

### Verification Plan

*   **Compilation/Build**: `scripts/submit.sh all` on `cluster='alakazam'`;
    both `build-check` and `build-time` build with no warnings from our
    files.
*   **Unit Tests**: every `bin-check/*_test` PASSES (all `VN` and
    `FusedResidual` cases); PR 0.5's negative runs FAIL as listed.
*   **End-to-end**: `bin-check/block_forward V gpu P` PASSES at 2e-2 for
    every variant; `block_forward 1 cpu` runs.
*   **Spec conformance**: `git diff upstream/main -- src/reference
    include/reference.h include/project.h src/assemble/linear_forward.cu` is
    empty.
*   **Measurement validity**: bench GB/s for a plain copy kernel matches
    `results/ceilings.csv` within its spread; every timing row has a passing
    correctness gate; every reported number has a median and min-max.
*   **Static analysis & linting**: none planned beyond compiler warnings and
    `-Xptxas -v`; `compute-sanitizer --tool memcheck` on each new version's
    test in `bin-check` (it needs no counter access), with clean output in
    the PR.
*   **Test coverage requirement**: every kernel version and every pipeline
    variant has a test or an end-to-end check; no coverage percentage.


--------------------------------------------------------------------------------

*Drafted with EGM*
