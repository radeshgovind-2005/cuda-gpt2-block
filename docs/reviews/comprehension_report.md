# Stage 6: Comprehension Test

Target: `docs/designs/cuda-gpt2-block.md`. FeatureRange is lines 1-572; DetailedRange is lines 573-1051.
The reviewer read the document only, with no GoldfishContext and no document standard.

I read the whole document (lines 1-1051) and no other file except my persona file. My persona says to begin each paraphrase with "What this proposes" and "How the existing system works, per this document". I give both headings for each range.

---

## FeatureRange (lines 1-572)

**What this proposes**

A student who is new to CUDA will write five CUDA kernels for one GPT-2 transformer block, forward pass only: GELU, residual add, LayerNorm, softmax and causal multi-head attention. Each kernel gets a simple v1 and then optimized v2+ versions. After that, the whole block is optimized step by step as a pipeline, and a 4-page report explains each result. Before any kernel is written, the starter-kit tests are hardened so that wrong output, NaN output or a failed launch makes them fail.

The kernel order is Phase 1 (v1), then Phase 3 (v2+), then Phase 2 (pipeline). Phase 3 comes before Phase 2 because the pipeline's first step needs the best kernel version for each op. Each kernel version is a new `case` in its launcher's `switch`. A new header, `project_ext.h`, adds versions of the launchers that take a stream, so `project.h` never changes. `block_forward` gets an optional third argument that picks a row from a compiled-in table of cumulative variants:
- 0: the kit as shipped
- 1: best version per op
- 2: QKV as three sliced cuBLAS calls
- 3: fused residual + LayerNorm
- 4: the three projections on three streams
- 5: CUDA Graph replay

Hardware profilers do not work, so measurement uses cudaEvents (warm and cold L2), effective bandwidth against measured ceilings, `-Xptxas -v`, theoretical occupancy and SASS greps. A separate `bench_kernels` program refuses to time any output that fails the correctness check. Ideas from other sources (mainly llm.c) are studied, then written from scratch and cited.

**How the existing system works, per this document**

The course starter kit is the specification. It fixes the launcher signatures (version-switch stubs), a CPU reference, Google Test tests with tolerances, and the `block_forward` driver, which takes `[version] [gpu|cpu]`. The driver passes one version to every op, runs an untimed warm-up and then 10 timed device-to-device passes. It computes QKV with one cuBLAS GEMM into a packed buffer, then makes three `cudaMemcpy2D` copies into Q, K and V. cuBLAS handles every linear layer.

The kit's tests have holes:
- The GELU test ignores the check result.
- NaN passes `check_tensor`.
- `CUDA_CHECK` does nothing without `-DCHECK`.
- The warm-up result hides failures in the timed passes.

The hardware is an NVIDIA L4 (sm_89, 48 MB L2) on a cluster scheduled by OAR (nodes named `alakazam`). nvprof, ncu and nsys 2022.4 all fail on it. Tensors are 1-4 MB, so back-to-back timings measure L2, not DRAM.

## DetailedRange (lines 573-1051)

**What this proposes**

There are 17 PRs (0, 0.5, 0.6, 1-14), each with one goal and a "drop if late" flag.

- **PR 0:** merges the kit as an `upstream` remote, adds scripts (sync, build into `bin-check`/`bin-time`, OAR job and submit, measure), measures the ceilings again, and tries a newer nsys once.
- **PR 0.5:** adds the test helpers (NaN fill, non-finite count, `EXPECT_TRUE`, `cudaGetLastError` guard) and NaN-fills `b.resid2` after the warm-up. Five deliberately broken runs must FAIL.
- **PR 0.6:** creates `project_ext.h`, moves each `switch` into a `_stream` function, and adds `bench_kernels` with a correctness check, warm/cold timing, CSV output, a byte formula per op and theoretical occupancy. It also adds the CMake target and `sass.sh`.
- **PRs 1-4:** the v1 kernels, then the Phase 1 gate.
- **PRs 5-8:** v2+ kernels (`float4` with a grid-stride loop; warp-per-row LayerNorm and softmax; optional block-per-row and online softmax; tiled K/V attention with masked tiles skipped and tile size swept), then the Phase 3 gate.
- **PRs 9-13:** the `Variant` struct and table, variants 1-5 (with a packed-attention fallback 2b), then the Phase 2 gate.
- **PR 14:** the LaTeX report.

A PR template, `LOGS.md` rules and a verification plan close the section.

**How the existing system works, per this document**

The kit's `CMakeLists.txt` hard-codes `bin/` as the output folder. Google Test is a git submodule. The tests use seed 1234 and `fill_random`, and print "version N: X ms/launch". The kit already has a `V1` test for each op. `block_forward.cu` has `run_gpu`/`gpu_forward` and buffers such as `b.qkv`, `b.q`, `b.ln1_out`, `b.resid2` and `d.qkv_w`. It prints an average over 10 passes. The reference functions are named `*_forward_cpu`. Session 1 left a `tools/probe/probe.cu` micro-benchmark and a `dicluster` SSH alias.

---

## Findings

**1. Major: the block's dimensions are never stated**
- **Where:** lines 56, 265, 307, 518, 797, 844-848, 874, 882; the symbols B, T, C, NH, HS, ROWS, MAX_T.
- **Problem:** The document never gives the problem size in one place. The reader has to work it out from scattered facts: T = 128, C = 256 and HS = 64 are stated; NH = 4 and B = 8 follow from "B x NH x T = 4096"; ROWS = 1024 follows from the GEMM shape. MAX_T is never given. "1 KB per thread" for `scores[MAX_T]` (line 848) suggests MAX_T = 256, which differs from T = 128, and nothing explains the gap. The occupancy, shared-memory and bandwidth arguments all depend on these numbers.
- **Fix:** One table of dimensions.

**2. Major: the op sequence inside `block_forward` is never described**
- **Where:** lines 60-64, 268-320, 905-971.
- **Problem:** The variants change specific steps: "the first residual add + LN2 pair" (line 943), "ln1 done" (line 952), `b.resid2` as the checked output (line 733). But the document never lists the order of ops and buffers in a pass (LN1 -> QKV -> attention -> projection -> residual -> LN2 -> MLP -> GELU -> residual?). Without that list, a reader cannot check which residual is fused, why fusing it is valid, or why the three projections are the only independent work. Kit names (`run_gpu`, `gpu_forward`, `b.*`, `d.*`, `linear_forward_cublas`) are used without explanation.

**3. Major: it is unclear whether softmax runs in the pipeline**
- **Where:** line 913 (`struct Variant { int v_ln, v_attn, v_resid, v_gelu; ... }`).
- **Problem:** The struct has no softmax field, yet softmax is one of the five kernels and is optimized in PR 7. The document never says whether `block_forward` calls `softmax_forward` or whether attention computes softmax internally. A reader cannot tell whether PR 7's work affects the pipeline at all.

**4. Major: the CPU column of the per-kernel table has no measurement method**
- **Where:** G2 (lines 82-85), G5 (line 102), lines 978-979.
- **Problem:** The per-kernel table needs a CPU time for each op. The bench runs the CPU reference only as a correctness check and does not time it (lines 776-778). The only CPU timing planned is `block_forward 1 cpu` for the whole block (line 857). Section 5 gives no way to time a single kernel on the CPU.

**5. Major: the rules for cumulative variants contradict each other**
- **Where:** line 286 vs lines 298-300 and 929-934.
- **Problem:** Line 286 says "variant N is variant N-1 plus exactly one change". Lines 298-300 say the next variant is built "on the faster of the two", so variant 3 may be built on variant 1 and skip 2. PR 10 says variants 3-5 build on "the faster of 2 and 2b", and does not cover the case where both lose to 1. Variant "2b" is also not an integer, but `pipeline-variant` is a numeric argument (lines 910-911). The document never says how 2b is selected on the command line, how it is numbered in the table, or how CUJ 3 re-runs it.

**6. Major: which build `./bin/` holds is ambiguous, which matters for CUJ 3**
- **Where:** lines 640-643 vs CUJ 3 (lines 164-171).
- **Problem:** `build.sh` builds the check and timing trees one after the other into `bin/`, copying each to `bin-check/` or `bin-time/`. "`./bin/` keeps the kit's meaning" does not say which build is left in `./bin/`. CUJ 3's example re-run command uses `./bin/block_forward 1 gpu 4`, but the reported numbers come from `bin-time/`. If `./bin/` holds the `-DCHECK` build, the re-run may not match the reported spread.

**7. Nit: the 64 tile size breaks the "under 48 KB, no opt-in" claim**
- **Where:** lines 894-898.
- **Problem:** With tile size 32, the shared memory is 8 + 8 + 16 = 32 KB. The PR also sweeps tile size 64, which needs 16 + 16 + (64 x 128 x 4 = 32) = 64 KB. That is over the static limit, so "no opt-in needed" does not hold for every size measured.

**8. Nit: "the PDF" is never introduced**
- **Where:** lines 412, 523, 597-598 and elsewhere.
- **Problem:** The text means the assignment handout but never names it as such.

**9. Nit: "the brief" is never defined in the body**
- **Where:** lines 511 and 683.
- **Problem:** It only connects to the `concepts_brief.md` link in the header.

**10. Nit: course, cluster and process terms are not explained**
- **Where:**
  - "DI cluster" (line 20)
  - "Lectures 10-12" (line 479)
  - "Goldfish review round 1" (line 6)
  - "Optimization Example" (line 104)
  - "*Drafted with EGM*" (line 1050)
- **Problem:** These are local to the course or the process and get no explanation. `alakazam` is only implied to be a cluster or node name.

**11. Nit: claims are pointed to other files instead of summarized**
- **Where:** lines 660, 679 and 743.
- **Problem:** The text points to "the quoting lesson in `LOGS.md`", "the session-1 record" (`tools/probe/probe.cu`) and "LOGS.md session 1 wrap-up" for the rule that emails are for blockers only. None of this content is summarized, so the claims depend on reading other files.

**12. Nit: small internal mismatches**
- **Where:**
  - Line 603 vs lines 1013-1014: line 603 refers to a "What you must be able to explain" list, but the PR template calls that section "Oral prep".
  - Lines 751-757 vs 788-789: `*_kernel_info` is added to `project_ext.h` in item 15, but item 13's list of that header's contents leaves it out.
  - Line 677: the 96 MB eviction write is measured on its own, but the document never says what that number is for, since the events bracket only the launch.

**13. Nit: when the Phase 1 stubs FAIL is unclear**
- **Where:** lines 701-703.
- **Problem:** The text says the stubs FAIL in PR 0, before the hardening, "except GELU". It does not say why the non-GELU stubs already fail without the NaN fill. The likely reason is a zeroed or garbage output buffer, but the reader has to infer it.

**Overall:** The FeatureRange can be paraphrased and holds together; findings 1-4 are gaps in what it defines. The DetailedRange can also be paraphrased, but findings 5 and 6 leave real ambiguity in how variants are numbered and how a reported number is re-run. No Blockers.
