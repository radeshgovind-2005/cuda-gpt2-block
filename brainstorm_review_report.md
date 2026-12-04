# Brainstorm Review Report: CUDA GPT-2 Block Roadmap

**Mode:** BRAINSTORM
**Concept under review:** A solo CUDA-beginner implements five forward-pass kernels (GELU, residual, LayerNorm, softmax, causal attention) for a GPT-2 pre-LN block on an NVIDIA L4 (sm_89, CUDA 11.8, OAR cluster). The work order is Phase 1, then Phase 3, then Phase 2, then the report. Each step is one PR with proof. Measurement uses cudaEvent timings and derived metrics, because nvprof, ncu and nsys do not work.
**Plan:** `docs/ROADMAP.md`
**Spec:** the starter kit at `/Users/radeshgovind/dev/nova-fct/parallel-computation/deliverables/prof-repo/compar2627_project2` and `docs/ComPar2627-Project2.pdf`

## Reviewer Status

| Reviewer | Status |
| --- | --- |
| `egm-design` (Skeptical Architect Brainstormer) | completed |
| `egm-codebase-details` (Codebase Details Brainstormer) | completed |
| `egm-zoom-out` (Zoom-Out Scope Brainstormer) | completed |
| `egm-comprehension` (Naive Reader Comprehension Brainstormer) | completed |
| `egm-implementation-readiness` (Implementation Readiness Brainstormer) | completed |
| `egm-structural` (Structural Brainstormer) | completed |
| `egm-inventive-catalyst` (Inventive Catalyst Brainstormer) | completed |

All 7 lenses reported on their first attempt.

**Severity breakdown after deduplication:** 4 Blockers, 18 Major, 10 Nits, and 3 design contradictions where reviewers disagreed (listed at the end).

## Summary

The plan's overall shape is sound: v1 before v2, kernel versions kept in the existing `switch`, and one measured change per PR. Four problems need a decision before kernel code is written.

1. The test harness can report PASS for wrong output.
2. The fixed launchers make streams and CUDA Graphs impossible as planned.
3. The roadmap still relies on nvprof metrics that cannot be collected.
4. Phase 2 changes made in place would make the report's pipeline numbers impossible to reproduce from the submitted commit.

Most of the Major findings are about measurement trustworthiness and about meeting the PDF's stated Phase 2 goal (CUDA streams).

Kit paths below are relative to the starter-kit root. Plan paths are relative to `/Users/radeshgovind/dev/nova-fct/parallel-computation/deliverables/cuda-gpt2-block`.

---

## Blockers

### B1. The tests and the pipeline check can report PASS for wrong, NaN or missing output
- **Lenses:** all 7. The GELU test defect was found independently by every lens. `codebase-details` and `structural` rated the whole harness a Blocker.
- **Affected scope:** `test/gelu_forward_test.cu:29`; `src/common/check_tensor.cpp:15-16`; `include/project.h` (the `CUDA_CHECK` macro); `src/assemble/block_forward.cu` (`run_gpu`: warm-up, timed loop, copy of `b.resid2`); ROADMAP PR 0, PR 1 and PR 5 proofs.
- **Risk:**
  - **The GELU test cannot fail.** `check_tensor(...)` is not wrapped in `EXPECT_TRUE`, unlike the other four tests. A wrong or empty GELU kernel still gets a gtest OK.
  - **NaN output passes.** `fabs(NaN - x) > maxdiff` is false, so all-NaN output prints `PASS (max abs diff = 0)`. The same function decides the 2e-2 end-to-end check.
  - **Launch errors are silent.** `CUDA_CHECK` does nothing without `-DCHECK`. A kernel that never launches (for example, attention v2 asking for more than 48 KB of shared memory without `cudaFuncSetAttribute`, or too many registers per block) times as near zero and looks like a big speedup.
  - **V2 tests can read V1's results.** V1 and V2 run in the same process, and `cudaMalloc` often hands back V1's freed buffer. A V2 that never ran can pass on V1's correct output.
  - **The end-to-end check reads a buffer the untimed warm-up already filled.** In Phase 2, a broken graph or stream path in the timed loop still passes.
  - The "tests fail as expected" proof in PR 0 is already false for GELU. Every later PASS line, which is the proof for Phase 1 (30%) and Phase 3 (25%), is only as trustworthy as this harness.
- **Suggested resolution (first change in PR 0, recorded as a declared starter-kit deviation; test files may be edited):**
  1. Wrap the GELU check in `EXPECT_TRUE`. Gate on the `[gelu_forward] PASS` line, not only the gtest summary. Consider telling the professor, since other students are affected.
  2. Add a finite-value check in a test-side helper, or in `check_tensor.cpp`.
  3. Poison every output buffer before each correctness launch. Use a NaN pattern (`0xFF`) once the finite check exists; until then use a finite pattern (`0x7F`), because the current checker ignores NaN.
  4. In `block_forward.cu`, clear `b.resid2` between the warm-up and the timed loop, and check the output again after the timed loop.
  5. Keep two builds: `build-check` (`-DCHECK -lineinfo`) for correctness and `build-release` for timing. In the release build, still call `cudaGetLastError()` and `cudaDeviceSynchronize()` after every timed loop and print the result.
  6. Add a plausibility rule. Reject any timing whose bandwidth is above the matching ceiling, or that is below about 2x the empty-launch cost, unless it is explained. Treat a max abs diff of exactly 0 on a `tanhf`/`expf` kernel as suspicious.

### B2. Streams and CUDA Graphs cannot be built on the fixed launchers as planned
- **Lenses:** design (Blocker), inventive-catalyst (Blocker), structural (Blocker), implementation-readiness (Blocker), comprehension (Major), codebase-details (Major).
- **Affected scope:** `include/project.h` (no `cudaStream_t` parameter on any launcher); `src/project/*.cu` (`<<<grid, block>>>` on the legacy default stream); `block_forward.cu` `gpu_forward` (blocking `cudaMemcpy2D`, no `cublasSetStream`); ROADMAP PR 12.
- **Risk:**
  - Stream capture cannot record the legacy default stream.
  - Any default-stream launch made while another stream is capturing breaks the capture (`cudaErrorStreamCaptureImplicit`).
  - A synchronous `cudaMemcpy2D` is not allowed during capture.
  - PR 12 would therefore fail on its first try, late in the project. Adding a stream path then means editing every version in five files.
  - With `CUDA_CHECK` compiled out, the failure may be silent (see B1).
- **Suggested resolution:** decide the stream mechanism in PR 0, before PR 1.
  - **Option A (most lenses prefer this).** Each `.cu` file gets an internal stream-aware entry point, for example `gelu_forward_s(version, stream, ...)`, declared in a new header such as `include/project_stream.h`. The required launcher becomes a one-line wrapper that passes stream 0. The public signatures stay the same, and you get real multi-stream concurrency.
  - **Option B.** Build with `--default-stream per-thread` and capture on `cudaStreamPerThread`. This needs an edit to `CMakeLists.txt`, which the kit does not list as editable, gives only one stream per host thread, and is harder to explain in the oral exam.
  - With either option:
    - Call `cublasSetStream`.
    - Replace or remove `cudaMemcpy2D` (see M2).
    - Run warm-up before capture, so cuBLAS allocates its workspace outside it. Use `cublasSetWorkspace` if 11.8 supports it.
    - Use `cudaGraphInstantiateWithFlags`; the plain `cudaGraphInstantiate` has different arguments in 11.8 and 12.x.
    - Check the capture and instantiate return codes, even in release builds.
    - Print the graph's node count with `cudaGraphGetNodes`.
    - Keep instantiation outside the timed loop.
  - Prove the mechanism early with a throwaway capture of `gpu_forward` at version 1.

### B3. The plan's proof and report still depend on profiler metrics that cannot be collected
- **Lenses:** all 7. Rated Blocker by design, comprehension and codebase-details.
- **Affected scope:** ROADMAP §4 ("nvprof metrics" column), PR 1 ("capture the first nvprof baseline"), the Stage 1 gate ("Save the nvprof baseline"), PR 5 (`gld_efficiency`/`gst_efficiency`), the §7 template, and the §2 line "use nsys (the professor recommends it)". The kit README actually recommends nvprof and says Nsight does not support "this GPU". Compare with README §2.4 and `docs/env/probe-2026-12-04.txt`.
- **Risk:**
  - The Stage 1 gate cannot be met.
  - The PDF (§3.3, and p.5 for GELU and residual) grades "the same profiling metrics" and "load/store efficiency", and no replacement has been agreed.
  - PR 0's attempts at a newer nsys or admin counter access are a time sink with an unknown outcome. A newer nsys would not lift `ERR_NVGPUCTRPERM` anyway.
- **Suggested resolution:**
  1. Remove every nvprof reference from the roadmap.
  2. Rename the template field to "derived metrics (method)".
  3. Fix one named metric set that needs no hardware counters, and use it from PR 1 onward:
     - cudaEvent median and spread, warm and cold;
     - effective GB/s from a byte formula written down per kernel before measuring, compared against one fixed ceiling per memory level;
     - attention FLOP/s against peak;
     - `-Xptxas -v` registers, shared memory and spills;
     - theoretical occupancy from the occupancy API.
  4. As a stand-in for load/store efficiency, use bytes needed divided by bytes transferred, worked out from the access pattern. Back this up with:
     - `cuobjdump -sass` counts of `LDG.E.128`/`STG.E.128` against `LDG.E`, which prove float4 vectorisation without counters;
     - a deliberately strided variant of the same kernel, which measures what coalescing is worth.
  5. Limit the nsys/ncu attempts to one time-boxed try with a recorded result, and keep them out of every gate.
  6. Email the professor (see M5) to ask whether these substitutes are acceptable, and record the date in LOGS.md.

### B4. One `version` number drives the whole pipeline, and in-place Phase 2 edits destroy reproducibility at the submitted commit
- **Lenses:** implementation-readiness (Blocker), structural (Major), inventive-catalyst (Major), comprehension (Major), design (Major), codebase-details (Nit), zoom-out (Major).
- **Affected scope:** `block_forward.cu` `main`/`gpu_forward` (the same `version` goes to every launcher); each launcher's `default: std::exit(1)`; ROADMAP §3 ("Submission is a commit ID"), PR 9 ("may need a small change") and PRs 10-12.
- **Risk:**
  - `block_forward N gpu` exits with "Unknown version number" as soon as one op lacks version N (for example, softmax v3 exists but GELU v3 does not). The error does not say which op failed.
  - Phase 3 PRs cannot be measured end to end one op at a time.
  - If PRs 10-12 edit `gpu_forward` in place, the earlier rows of the report's waterfall table exist only in git history. Neither the grader nor you in the oral exam can reproduce them from the final commit.
  - Changing what `version` means also changes the grader's documented command.
- **Suggested resolution:** before Phase 3 work, separate *kernel versions* from *pipeline variants* in `block_forward.cu` (which may be edited).
  - Add a `PipelineConfig` with one version per op, plus flags: split-free QKV, fused residual+LN, graph, streams.
  - Add a numbered preset table. Preset 1 is exactly the kit's original pipeline. Every later step is added as a new preset and never replaces an old one.
  - Each run prints its configuration and is checked against the 2e-2 tolerance.
  - Make launcher errors name the op, for example `layernorm_forward: unknown version 3`.
  - One script, run as one OAR job, regenerates every report table from the final commit.
  - For the command line, see contradiction C1.

---

## Major

### M1. Phase 2 sets aside the PDF's stated objective (asynchronous operations and CUDA streams)
- **Lenses:** zoom-out, inventive-catalyst, comprehension, design, structural, implementation-readiness.
- **Affected scope:** PDF §3.2 (p.3); ROADMAP §2 table and PR 12 ("and/or streams where independent work exists").
- **Risk:** Phase 2 is 25% of the grade. A grader reading the PDF will look for a streams experiment. The roadmap's "no independent work" reasoning is only half true: the chain of ops is serial, but the batch is independent, and the v1 grids leave most of the 58 SMs idle (LayerNorm v1 is 8 blocks; softmax and attention v1 are 32 blocks each).
- **Suggested resolution:** make at least one streams experiment mandatory, and report the result even if there is no gain. Two concrete candidates:
  - **Three QKV GEMMs on three streams.** Three `linear_forward_cublas` calls on the weight slices (see M2), each on its own stream with `cublasSetStream`.
  - **Batch split.** Split B=8 into 2-4 chunks, each on its own stream. Every op works per row or per sequence, so this is valid. Expect it to help with v1 kernels and fade with v2. "Streams help while kernels leave SMs idle and stop helping once they fill them" is an honest, defensible result.
  - Both need B2's stream mechanism.

### M2. Removing the QKV split copies does not need a new attention signature
- **Lenses:** zoom-out, design, inventive-catalyst, comprehension, structural.
- **Affected scope:** `block_forward.cu` (three `cudaMemcpy2D` calls); `src/assemble/linear_forward.cu` (computes `y = x @ W^T`, with `W` stored row-major as `[out, in]`); ROADMAP PR 10 ("needs a strided attention variant; check the signature rule first").
- **Risk:** the open question invites a slow detour (new kernel, launcher, test and signature debate) or a rule breach, for what amounts to three device-to-device copies.
- **Suggested resolution:** there are two compliant routes; see contradiction C2 for choosing between them.
  - **Route (a), simplest.** `qkv_w` is `[3C, C]`, so the Q, K and V weights are the contiguous slices `d.qkv_w + 0`, `+ C*C` and `+ 2*C*C`. Call `linear_forward_cublas(cublas, b.q, b.ln1_out, d.qkv_w + k*C*C, ROWS, C, C)` three times. This changes no attention code or header, and it enables M1's three-stream experiment. Measure one 1024x768 GEMM plus three copies against three 1024x256 GEMMs.
  - **Route (b).** A strided attention reads the packed `[rows, 3C]` buffer, called as `attention_forward(V_STRIDED, out, qkv, qkv + C, qkv + 2*C, ...)` with a row stride of 3C. The kit README Part 2 explicitly suggests this. It needs its own test that packs the input, and a paired strided twin for each attention version.

### M3. The work order puts 25% of the grade behind the hardest PR, with no cut line and no safe submission points
- **Lenses:** design, implementation-readiness, zoom-out.
- **Affected scope:** ROADMAP §5 (Stage 2 before Stage 3) and §9 Q5 (deadline unknown); PDF §3.1 only requires naive kernels to pass before Phase 2.
- **Risk:**
  - Phase 2 waits for attention v2. That is the hardest PR for a beginner, and llm.c's own tiled v2 lost to its naive v1 at this size.
  - If time runs out, Phase 2 scores zero, even though its cheapest wins (removing the split, the stream mechanism, one graph capture) do not depend on any v2 kernel.
  - If v1 changes after Phase 3 numbers are taken, the three-way comparison is invalid.
- **Suggested resolution:**
  - Right after the Phase 1 gate, do a thin Phase 2 slice: M2 route (a), the B2 mechanism, one graph capture and one streams experiment. Then do Phase 3, then re-run the Phase 2 table with the best kernels.
  - Tag each gate (`phase1-done` and so on) so there is always a passing commit ID to submit. Freeze v1 at the Phase 1 tag.
  - Write a cut order now, for example: softmax v3 first, then extended sweeps, then fusion beyond residual+LN2.
  - Treat "all v1 kernels pass plus `block_forward 1 gpu` passes, on `main`" as the safe submission.

### M4. Process overhead and PR 0 scope are out of proportion for a solo beginner
- **Lenses:** zoom-out, inventive-catalyst, comprehension.
- **Affected scope:**
  - ROADMAP PR 0, which blocks everything and bundles scripts, a warm/cold harness, nsys chasing, admin emails and probe repeats;
  - the 13-14 PRs, each with a 6-7 section template;
  - the EGM and pstack tooling layered on in §8.
- **Risk:** paperwork and setup use up time that should go to attention v2, and the first graded kernel lands late.
- **Suggested resolution:**
  - Split PR 0:
    - **0a (blocking):** merge the kit, apply the B1 fixes, and add one `run.sh` that submits configure, build and all tests through `oarsub`, waits for completion and saves the output to `results/<PR>/<jobid>.log`.
    - **0b (needed only before PR 5):** the measurement setup.
  - Shrink the template to four parts: proof, why the number is what it is, three oral questions, attribution. Use a short form for trivial PRs such as GELU and residual v1.
  - Have the run script generate each PR's proof section automatically from the output.
  - Once the deadline is known, set a time budget per stage.

### M5. Open course questions block several decisions; send one email before PR 0
- **Lenses:** design, zoom-out, comprehension, implementation-readiness, structural, codebase-details.
- **Affected scope:**
  - The kit README's profiling section reads as if written for a pre-Volta GPU, so the reference GPU may not be the L4.
  - ROADMAP §9 Q1 (are all nodes L4?) and Q5 (deadline) are open.
  - The PDF §4 requires a LaTeX template in `report/`, which is missing from the kit.
  - The grade formulas disagree: ROADMAP §3 says 0.6G + 0.4 individual (from Lecture 01); PDF §5 says 0.5G + 0.5S, with adjustment after a presentation.
- **Risk:**
  - L4-specific design choices (99 KB opt-in shared memory, 48 MB L2, the measured ceilings) may not hold on the grading GPU.
  - The metric substitutes in B3 may not be accepted.
  - The four-page budget cannot be planned without the template.
- **Suggested resolution:**
  1. Run `oarnodes` to list the GPU models.
  2. Send one email asking for:
     - the grading and practical-test GPU;
     - whether the metric substitutes are acceptable, given that nvprof refuses sm_89 and counters are blocked;
     - the report template;
     - the deadline;
     - which grade formula applies;
     - the AI-assistance policy.
  3. Until the answers arrive, keep attention v2 within 48 KB of static shared memory, or check the device limit and fall back. Name the GPU next to every number.

### M6. Measurement validity: ceilings, launch-bound sizes, cold-L2 method, noise
- **Lenses:** design, codebase-details, inventive-catalyst, zoom-out, comprehension, implementation-readiness, structural.
- **Affected scope:** `tools/probe/probe.cu` and `docs/env/probe-2026-12-04.txt` (a single 4 MiB copy measured 5.79-6.73 µs per launch); the kit tests (back-to-back loops with no flush; 20, 50 or 100 repetitions); `block_forward.cu` (`GPU_REPS = 10`); ROADMAP PR 0 ("warm and cold runs") and PR 5 ("a flat result is acceptable").
- **Risk:**
  - **The L2 ceiling includes launch cost.** The ~1.3 TB/s figure is close to the launch floor, so "% of L2 peak" can come out wrong, even above 100%.
  - **Launch cost hides float4 gains.** LayerNorm and residual move about 2-3 MB (about 1.5-2.3 µs at L2 speed), which is the same scale as launch overhead.
  - **Cold-L2 runs need a different timing method.** Flushing between launches breaks the batched event-pair loop. A write-based flush leaves dirty lines that get written back during the timed kernel.
  - **The pipeline is always warm.** Its working set (about 20-25 MB) fits in L2, so cold numbers do not describe it.
  - **Results are noisy.** The L4's clock under its 72 W cap moves with power and temperature, OAR may not give exclusive use of the GPU, and single averages of 10 runs cannot resolve gains of a few µs.
  - **Bandwidth has no fixed definition.** There is no per-kernel byte formula yet.
- **Suggested resolution:**
  - Re-measure the ceilings at each kernel's real size (1, 3, 4 and 8 MB), plus a large sweep inside a single launch. Use one fixed ceiling per level, the median of repeated runs.
  - Add a ROADMAP table: kernel, byte formula, expected limiter (memory, latency or compute), and which ceiling applies. For example, GELU moves 2·N·4 bytes and residual 3·N·4 bytes; for attention, report FLOPs too.
  - Make a size sweep part of the core plan for the elementwise kernels and LayerNorm (N from 256K up past L2), so a "flat at the default size" result becomes a crossover chart.
  - For cold runs, rotate through a pool of buffers whose total is far above 48 MB, or do a read-based flush of at least 96 MB, then time each launch with its own event pair. Verify that the result approaches 232 GB/s.
  - Leave the kit's printed timing as it is (see contradiction C3 for where cold mode lives).
  - Run each configuration in at least 5 separate processes and report the median and min/max. Run A and B in the same job. Pin `cluster='alakazam'` and record the hostname, `nvidia-smi` clocks, temperature and `--query-compute-apps`. Count a change as an improvement only if it is bigger than the spread.
  - Say clearly which kernels are launch-bound, and do not claim "% of peak" for them.

### M7. The pipeline has no per-op breakdown, and Phase 2 headroom is small
- **Lenses:** design, codebase-details.
- **Affected scope:** `block_forward.cu:150-173` (about 13-15 ops timed as one loop).
- **Risk:**
  - Once attention is fixed, cuBLAS (about 1.6 GFLOP, which you cannot optimize) probably dominates, and launch gaps are about 20-45 µs.
  - Without nsys, the report cannot say where time goes, so its "why" column becomes guesswork, and the oral question "what dominates the block?" has no answer.
- **Suggested resolution:**
  - Add a diagnostic mode (for example `-DOP_TIMING`) that places a cudaEvent between ops and prints a per-op table, separate from the graded run. The sum of per-op times compared with the end-to-end time is the launch gap, which is what a graph removes.
  - Write down expected null results as hypotheses before measuring them, for example that buffer reuse changes nothing when everything fits in L2.
  - **Idea:** a small `%globaltimer` tracer that records per-block start and end times gives a rough timeline. It is the only way to show stream overlap without nsys.

### M8. Results format and run provenance are undefined
- **Lenses:** codebase-details, implementation-readiness, structural.
- **Affected scope:** ROADMAP PR 1 ("set up a results CSV format", with no columns given); the kit's `version N: X ms` line does not name the kernel.
- **Risk:**
  - Report numbers cannot be traced to a commit, build or node.
  - Wrong-build or stale-binary cases cannot be detected afterwards.
  - Numbers taken weeks apart are not comparable.
- **Suggested resolution:**
  - Fix the columns in PR 0:
    - commit SHA and dirty flag;
    - build directory and flags (CHECK on or off, the detected architecture line);
    - host, OAR job id, GPU UUID;
    - driver and nvcc versions;
    - clocks, temperature and other processes on the GPU;
    - kernel, version, shape, grid, block, dynamic shared memory, registers and spills;
    - warm or cold, repetitions, median, min, p90, stdev;
    - max abs diff, bytes moved, GB/s and the ceiling used.
  - Have tests also print one machine-readable `RESULT,...` line.
  - Before writing the report, re-measure every number from the submission commit, on one node, in one job.

### M9. Optimized kernels may quietly assume the default sizes; tests use one shape only
- **Lenses:** structural, implementation-readiness, design, codebase-details, zoom-out.
- **Affected scope:** all `test/*_test.cu` (`constexpr` shapes, N = 1<<20, B=8, T=128, C=256, HS=64); `attention_forward.cu` (`MAX_T` is the only guard).
- **Risk:** each planned v2 carries an assumption the tests never check:
  - float4 code assumes `N % 4 == 0` and 16-byte alignment;
  - warp-per-row code assumes rows are a multiple of 32;
  - attention tiles assume `HS == 64`;
  - the `scores[MAX_T]` array assumes `T <= 256`;
  - one head's K and V take 64 KB, above the 48 KB static limit.

  The individual practical test or oral may change a size, and the result would be wrong numbers rather than an error.
- **Suggested resolution:**
  - Write each version's preconditions in its PR. Check them in the launcher, then fall back to v1 or exit with a clear message, the way the `MAX_T` guard does.
  - Add off-default test cases:
    - N = (1<<20)+3;
    - odd row counts and rows = 1;
    - T = 1, 100 (or 127) and MAX_T;
    - C not a multiple of 32;
    - either a misaligned pointer, or a documented alignment precondition.
  - Template on HS rather than hard-coding 64.

### M10. Build and toolchain are unverified, and "ease of compilation and execution" is graded
- **Lenses:** comprehension, implementation-readiness, codebase-details, design, zoom-out, structural.
- **Affected scope:** kit `CMakeLists.txt:9-14` (a plain `SET(CMAKE_CUDA_ARCHITECTURES ...)` after auto-detection); README §3.3; the kit README (googletest via both `git submodule` and `git clone --depth 1`); probe toolchain notes.
- **Risk:**
  - **The README's fallback flag probably does nothing.** The plain `SET` likely overrides the `-DCMAKE_CUDA_ARCHITECTURES=89` fallback in README §3.3. This needs checking on the cluster.
  - **Configuring on the frontend picks the wrong architecture.** The frontend has no GPU, so detection falls back to a generic list. The binary may then lack sm_89 code or rely on JIT, and the ptxas reports describe the wrong architecture.
  - **The compiler pairing is unverified.** nvcc 11.8 officially supports GCC up to 11, and the nodes have GCC 12.2. Nothing has been built yet through CMake with gtest and cuBLAS.
  - **googletest HEAD may need C++17,** which the CMake does not set.
  - **Concurrent jobs can overwrite binaries.** `bin/` is written into the source tree on shared NFS.
- **Suggested resolution:** make PR 0's proof a fresh `git clone --recursive` followed by configure and build inside an OAR job on an alakazam node.
  - Fail if the configure output lacks `CUDA Architecture(s): 89`, and check with `cuobjdump --list-elf`.
  - Log the host compiler.
  - Pick one googletest method (the submodule) and set a C++ standard if needed.
  - Use one build directory per job.
  - Correct README §3.3.

### M11. Shared device helpers and fused kernels do not fit the kit's per-kernel build
- **Lenses:** structural, implementation-readiness, inventive-catalyst, comprehension.
- **Affected scope:** kit `test/CMakeLists.txt` (each test links only its own `src/project/<op>.cu`); root `KERNEL_SRCS` (exactly five files).
- **Risk:**
  - A warp-reduce helper defined in one `.cu` and used by LayerNorm, softmax and attention fails to link in the other tests.
  - Fused residual+LN and strided attention have no file, header or test target. Only the loose 2e-2 end-to-end check would catch their bugs.
- **Suggested resolution:**
  - Put shared helpers in a header-only file (`include/kernel_utils.cuh`, using `__device__ __forceinline__`).
  - Declare new launchers in a new header, never in `project.h`, so that restoring the original `project.h` still builds.
  - Give each fused or strided kernel its own unit test against the chained CPU references at 1e-3.
  - For where fused kernels live, see contradiction C3.

### M12. Fusion and pipeline-level gains are smaller than the plan implies, and some may count as Phase 3 work
- **Lenses:** zoom-out, design, comprehension.
- **Affected scope:** ROADMAP PR 9 and PR 11; kit README Part 2 ("beyond plugging in your best kernels").
- **Risk:**
  - **Some planned fusions are impossible.** `linear_forward_cublas` has a fixed `beta = 0` and no epilogue, so GELU and the residual cannot be folded into a GEMM. The kit's "GELU into the FFN path" idea is not possible here.
  - **Buffer reuse cannot change the measured time,** because allocation happens outside the timed region.
  - **Choosing the best version per op is Phase 3 credit counted twice.**
- **Suggested resolution:**
  - Treat residual 1 plus LN2 (one kernel writing both `resid1` and `ln2_out`) as the realistic fusion. It saves one launch and about 2 MB of traffic.
  - Measure each pipeline change twice, once with all-v1 kernels and once with the best kernels, so pipeline gains are kept separate from kernel gains.

### M13. Attention and reduction designs that leave most of the 58 SMs idle
- **Lenses:** design, inventive-catalyst, zoom-out.
- **Affected scope:** kit `attention_forward.cu`, `layernorm_forward.cu` and `softmax_forward.cu` launch code; prior-art.md ("Key judgement for your sizes").
- **Risk:**
  - Attention v1 is 4096 threads in 32 blocks, uses a 1 KB local `scores` array per thread, and its causal loops diverge within a warp.
  - The obvious v2 (one block per (b, h)) also gives only 32 blocks, and needs 64 KB of shared memory.
  - A v2 that keeps that grid shape will lose, as llm.c's did.
- **Suggested resolution:**
  - Put grid-size arithmetic (blocks against 58 SMs) in every PR's "why" section.
  - For attention v2: one block per (b, h, tile of 32 queries), which gives 128 blocks. Load K and V in 32-key tiles (2 × 8 KB, within the 48 KB static limit). Skip tiles that the causal mask removes entirely. Optionally pair heavy and light query tiles to balance the triangle.
  - Keep v1's three-pass softmax logic at first. Add online softmax as v3 only if time allows.
  - For v1, make t the fastest-changing index in the thread ID so each warp shares one (b, h) and K/V reads become broadcasts. Measure this; it is a likely reason a tiled v2 may not beat v1.

### M14. No tooling for memory errors or shared-memory races
- **Lens:** codebase-details.
- **Affected scope:** the roadmap never mentions `compute-sanitizer` or `cuda-gdb`; neither needs counter permissions.
- **Risk:** attention v2 (tiles plus `__syncthreads`) and LayerNorm/softmax v2 (shuffle masks and reductions) can race intermittently and still pass a single test run.
- **Suggested resolution:**
  - Check in PR 0 that `compute-sanitizer` is available.
  - Run memcheck, racecheck, synccheck and initcheck on every new version using the `-lineinfo` build. Initcheck also catches the stale-buffer pattern from B1.
  - Make a clean sanitizer log part of each PR's proof.

### M15. Failures are hard to locate
- **Lens:** codebase-details.
- **Affected scope:** `check_tensor.cpp:19-21` (prints one max and one flat index); `block_forward.cu:296-301` (one pass/fail verdict).
- **Risk:** a beginner debugging attention or the end-to-end check alone has only one number to go on.
- **Suggested resolution:**
  - In a test helper, convert the index to (b, t, h, d) or (row, col), count the elements over tolerance, and list the first few mismatches. A causal-mask bug shows up as a pattern over t.
  - Add a debug mode to `block_forward.cu` that compares each intermediate buffer against the CPU chain and prints the first stage that diverges.
  - Record the max abs diff for each version.

### M16. Merging the starter kit into this repo will collide
- **Lenses:** structural, implementation-readiness, comprehension, design.
- **Affected scope:** ROADMAP PR 0 ("add as upstream remote and merge"); this repo's own commit `2a8f09f` and its modified `README.md`.
- **Risk:**
  - The two histories are unrelated, so the merge needs `--allow-unrelated-histories`.
  - `README.md` (and probably `.gitignore`) conflicts now and on every later upstream fix.
  - The kit's CMake uses `CMAKE_SOURCE_DIR`, so the kit must sit at the repo root.
  - `.gitignore` does not cover `build/`.
- **Suggested resolution:** decide the layout once: kit at the root, and the kit's README kept unchanged with the project README moved to `docs/PROJECT.md` (or the reverse, consistently). Add `build/` to `.gitignore`. Fetch upstream at each stage gate. Add new tests only at the bottom of test files.

### M17. Public repository with course material and an unsubmitted solution
- **Lenses:** zoom-out, structural, comprehension, implementation-readiness, design. Each flagged it as outside its own lens, but concrete.
- **Affected scope:** ROADMAP §3 and §9.4; LOGS session 1; the untracked `docs/` folder holds the assignment PDF and lecture PDFs.
- **Risk:**
  - The course asks for a private repo.
  - Classmates could copy the kernels, and similarity checks would then flag both submissions.
  - A `git add docs/` would republish instructor material, which cannot be undone once pushed.
- **Suggested resolution:**
  - Keep the repo private until grades are out, or get written approval.
  - Add a `.gitignore` covering course PDFs, `.DS_Store`, `build/` and `bin/` before the first push.
  - Wait until after grading for the blog post mentioned in LOGS.md.

### M18. Individual grade and integrity: risk of code converging on llm.c, and of over-reliance on the assistant
- **Lenses:** design, comprehension.
- **Affected scope:** PDF §5 (the individual component and presentation adjustment); ROADMAP §8 (heavy AI tooling); the attribution policy in README.
- **Risk:**
  - AI-assisted code can end up matching llm.c `dev/cuda/` closely without anyone intending it.
  - The individual practical test and oral may require writing code live.
- **Suggested resolution:**
  - Write each v1 by hand.
  - Before each merge, diff each kernel against the matching llm.c file.
  - After each v1 merges, rewrite it from a blank stub without help, under a time limit.
  - Put a short attribution header on each `case N`: source, what was taken, what changed, and the expected limiting resource. It doubles as oral-exam notes.

---

## Nits

1. **Grade formula mismatch** (all lenses except inventive-catalyst). Cite both formulas and ask which applies; this is part of the M5 email.
2. **Undefined jargon** (comprehension). ROADMAP §8 uses "poteto-mode", "hillclimb", "principle-explain-the-number", "interrogate" and "EGM" with no definition, and cites "Optimization_Example slide 9" without a path.
3. **Extras list misplaced** (zoom-out). Drop the FlashAttention-style extra; prior art shows tiled attention losing at this size. Move "% of measured ceiling" into the core table, since it now replaces the missing metrics.
4. **Softmax is not on the pipeline path** (design). Put a time limit on PR 7's v3, and reuse its online-softmax work inside attention.
5. **TF32 on the GEMMs** (design). Tempting, and may pass 2e-2, but likely out of scope. Do not enable it without asking.
6. **OAR output fragility** (codebase-details). Have job scripts echo each step's exit code and a final `DONE` line, so a job killed by walltime is distinguishable from one that succeeded.
7. **Unequal repetition counts** (codebase-details). The tests use 20, 50 or 100 reps. State this in tables, or make them equal.
8. **The causal mask is not proven** (implementation-readiness, not verified against `reference.cpp`). Add a test with NaN in K and V at future positions to prove they are never read.
9. **Documents disagree** (structural). Give each fact one owner (README owns the environment, ROADMAP owns grading) and link to it elsewhere. Also keep a "deviations from starter kit" list of every kit file touched and why.
10. **Waterfall order** (comprehension). State that each waterfall row is measured on top of all previous rows, so speedup credit does not depend on merge order.

---

## Design Contradictions Where Reviewers Disagreed

These need a decision from the student. Each entry gives the options and the trade-off.

### C1. What `block_forward`'s command-line argument means
- **zoom-out and inventive-catalyst:** reuse the existing `version` argument as the pipeline-variant number, with variant 1 as the kit baseline.
- **implementation-readiness:** keep `version N` meaning "every op at version N", exactly as the kit README documents for the grader, and add pipeline variants as a new optional third argument (`block_forward 1 gpu p0..pK`).
- **Synthesis:** the third-argument approach keeps the grader's documented command intact and costs almost nothing. Whichever you choose, preset 1 / p0 must be byte-for-byte the kit's original pipeline, and the README must document the mapping.

### C2. How to remove the QKV split copies
- **zoom-out and design:** three `linear_forward_cublas` calls on weight slices. No attention change, and it creates real independent work for streams.
- **inventive-catalyst and comprehension:** a strided attention reached through a new version number. Zero new API, but "version" then means algorithm plus layout, with nothing enforcing the stride.
- **structural and design (idea B):** a separately named strided function in a new header.
- **Synthesis:** start with the weight-slice route. It is the smallest change and also feeds M1. Add a strided attention later only if measurement shows the three-GEMM split costs more than it saves, and give it its own named function and test rather than overloading a version number.

### C3. How far to modify the kit's build and test files
- **inventive-catalyst:** avoid editing `CMakeLists.txt`, which is not listed as editable and affects "ease of compilation". Put fused kernels inside `layernorm_forward.cu` and put cold-L2 cases in the existing test files.
- **structural and implementation-readiness:** add a new `fused_forward.cu` with a `KERNEL_SRCS` entry and test target, and a separate `bench/` target (EXCLUDE_FROM_ALL) for cold-L2 and repeated runs, leaving the kit's timing lines untouched.
- **Synthesis:** settle this in the M5 email. Until then, the low-risk default is:
  - new headers only (they need no CMake change);
  - fused kernels inside an existing kernel file;
  - cold-L2 and extra-shape cases added as new `TEST(...)` blocks at the bottom of the kit's test files, leaving the existing timing lines unchanged.

  Record every touched kit file in the deviations list.

---

## Inventive Resolutions (summary of the inventive-catalyst lens)

Three limits the roadmap treats as fixed turn out not to be:
1. **"Fixed signatures block streams and graphs."** A thin internal entry point that takes a stream sits behind each unchanged public launcher (B2).
2. **"No profiler means no metrics."** Derived metrics plus controlled comparisons and SASS inspection give evidence you can reproduce in front of the examiner without admin access (B3).
3. **"A strictly serial pipeline means streams are useless."** The batch is independent and the v1 grids leave SMs idle, so a batch split across streams gives a measurable before-and-after story (M1).

Together with a preset table in `block_forward.cu` (B4), every number in the report becomes reproducible from one commit with one command.
