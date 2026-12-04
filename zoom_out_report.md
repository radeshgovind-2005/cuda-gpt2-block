# Stage 5: Initial Zoom Out Review

Target: `docs/designs/cuda-gpt2-block.md` (lines 1-1051)
GoldfishContext: none. The user asked for no extra files. The six relative links in the document (`concepts_brief.md`, `docs/ROADMAP.md`, `brainstorm_review_report.md`, `README.md`, `docs/research/prior-art.md`, `LOGS.md`) do not resolve from `docs/designs/`, so none were added automatically.

## Orchestrator note: broken relative links

The document is in `docs/designs/`, but its links are written relative to the repository root. Rendered on GitHub or opened from the file, every link is broken. Prefix them with `../../` (for example `../../docs/ROADMAP.md`) or use root-absolute paths.

## Cross-reviewer agreement

Both reviewers raised three issues on their own:
- The QKV layout is shaped by the streams variant. Zoom-out finding 2 matches catalyst finding 1. They propose different fixes: zoom-out suggests a strided-batched GEMM; the catalyst suggests streams over batch slices.
- The order of work delays graded work. Zoom-out finding 1 matches catalyst finding 3. Zoom-out wants Phase 1 to come before PR 0.6; the catalyst wants Phase 2 structure to move earlier.
- The bench copies the test setup, which causes input drift. Zoom-out nit 5 matches catalyst finding 2. The catalyst adds that the D1 guard does not detect drift.

---

## Part A: Zoom Out Review (egm-zoom-out)

# Zoom Out Review: CUDA GPT-2 Block design and build plan

**Target:** `/Users/radeshgovind/dev/nova-fct/parallel-computation/deliverables/cuda-gpt2-block/docs/designs/cuda-gpt2-block.md` (lines 1-1051)
**Mode:** Review
**Standards applied:** the persona file and the Zoom-Out Standard. I read the full target and both files.
**Verdict:** Pass with changes. There are no Blockers, 4 Major findings and 6 Nits.

**What I read beyond the document:** the persona requires a code search before any finding about reuse, so I searched this repository and the starter kit that the document names at `../prof-repo/compar2627_project2`. The task said to treat linked files as unavailable, so this goes beyond it. I did not read any linked docs (`concepts_brief.md`, `ROADMAP.md`, `LOGS.md`, the README or the PDF). Only Nit 6 and the note on Major 4 depend on the starter-kit code. The other findings come from the document alone.

## Context sufficiency (prerequisite)

This passes. The document states the objective, the grading weights, the constraints (L4 GPU, no profilers, launcher signatures that must not change, a solo beginner) and the root problems clearly. The problem statement (lines 34-69) is well grounded. I checked two of its claims against the starter kit and both are true: the GELU test ignores `check_tensor`'s result, and `CUDA_CHECK` does nothing without `-DCHECK`. Root problem focus is good. Hardening the tests and fixing the measurement method address the real risks to the grade, not symptoms.

## Findings

### 1. Major: work ordering and the "Drop if late" column (Order of Work, lines 400-413; PR overview, lines 577-603; Open Questions, lines 129-131)

**Rationale:** Three PRs of non-graded infrastructure come before the first kernel:
- PR 0: import, sync, build, job, submit, measure, `ceilings.cu`, `try_nsys`.
- PR 0.5: hardening.
- PR 0.6: `project_ext.h`, the stream launchers, `bench_kernels`, the `_kernel_info` functions and `sass.sh`.

The student is a CUDA beginner working alone with an unknown deadline. Phase 1 carries the largest grade weight (30%), and it is delayed until all of that tooling works. The Open Questions promise that the plan "will mark which PRs can be dropped". In practice only two optional v3 kernels are marked droppable. Every piece of tooling is marked "no", including cold-L2 timing, the SASS script, the nsys trial, two build trees and the plots script.

CUJ 3 already makes every result re-runnable from the final commit, so the bench does not need to exist before v1 is written. Bench rows for v1 can be filled in later.

**Simpler shape:**
- Order the work as PR 0 (import and the minimum scripts), then PR 0.5 (hardening), then Phase 1, then PR 0.6.
- Mark cold-L2 timing, `sass.sh`, `try_nsys.sh`, `_kernel_info` and `plots.py` as "drop if late".

### 2. Major: the streams requirement shapes the QKV design (Technical Plan section 4, lines 302-311; Alternative E, lines 463-475; PR 10 and PR 12, lines 924-957)

**Rationale:** The sliced-QKV choice is justified partly because it "creates independent work for the streams variant". That means the data flow was chosen to give a required feature something to do, not because it is the simplest path.

The result is a branching plan:
- variant 2 (three small GEMMs, which the document itself flags as possibly slower);
- a fallback 2b, with a new `attention_packed_forward_stream` and its own `Packed` test;
- a streams variant that turns into a "no-op control" if 2b wins.

Alternatives Considered does not mention a simpler option. A single `cublasSgemmStridedBatched` call with batch count 3 can write Q, K and V into three contiguous `[ROWS, C]` slabs of the existing `b.qkv` buffer:
- the weight stride is C*C, which selects each `C x C` block of `qkv_w`;
- the input stride is 0, so the same `ln1_out` is reused;
- the output stride is ROWS*C.

That is one launch, no copies, no new attention code and no fallback branch.

**Simpler shape:**
- Add strided-batched as an alternative and decide on measured evidence.
- Accept openly that the streams variant may show little gain. G3 already says a small or negative result is acceptable.
- Do not keep a contingent code path whose main purpose is to feed the streams variant.

### 3. Major: `*_kernel_info` widens the API surface for one printed number (PR 0.6, lines 785-789)

**Rationale:** Each of the five kernel files would gain a third exported function, `*_kernel_info(version, &func, &block, &smem)`, declared in `project_ext.h` and kept in sync with every `case` in the switch. Its only use is printing theoretical occupancy from the bench.

The document already collects registers and shared memory per kernel from `-Xptxas -v`, and the block size is fixed for each version. Theoretical occupancy follows from those three numbers by hand arithmetic, which is also better preparation for the oral exam. Keeping the extra function in step with every version costs more than the number is worth.

**Simpler shape:** drop `_kernel_info`. Derive occupancy in the PR from the `-Xptxas -v` output and the block size, or call `cudaOccupancyMaxActiveBlocksPerMultiprocessor` inside the bench only for the versions where occupancy is part of the explanation.

### 4. Major: two build trees plus a `bin/` copy workaround rest on an unmeasured assumption (PR 0 `scripts/build.sh`, lines 632-643; run protocol, lines 342-343)

**Rationale:** The design keeps two separate CMake build trees, one with `-DCHECK` for correctness and one without for timing. Because the kit's CMakeLists hard-codes `bin/` as the output folder, the script then has to copy `bin/` to `bin-check/` and `bin-time/`. This rests on an unstated assumption that `-DCHECK` distorts the timings. Under `-DCHECK`, the macro adds a non-blocking `cudaGetLastError` call per launch, which is a host-only check. Whether that matters in this launch-bound regime is a one-run measurement that nobody has made yet.

Also, PR 0.6 edits `CMakeLists.txt` anyway. If the split proves necessary, making the output directory overridable is a cleaner structural fix than copying binaries around.

**Simpler shape:**
- In PR 0, time v1 under both flags.
- If the difference is within the spread, use one build. Keep the `cudaGetLastError` guard, since the grader builds without `-DCHECK`.
- If the difference matters, fix the output directory in CMake rather than in the shell script.

### 5. Nit: the bench copies each test's setup (PR 0.6 item 15, lines 773-778; D1 guard, lines 363-368)

**Rationale:** The "input drift" risk that the correctness gate guards against exists only because the bench re-declares each test's sizes, seed and input ranges in its own setup function per op. The gate is a sensible patch. Putting the five setups once in the new `test/test_util.h`, used by both the tests and the bench, would remove the cause instead. That fits the hardening edits the tests are already getting. This conflicts somewhat with Alternative H's goal of keeping test edits small, so it is a judgment call.

### 6. Nit: a planned feature already exists in the kit (PR 0.6 item 14, lines 764-765)

**Rationale:** "Unknown versions: print ... and `std::exit(1)`" is described as new work. Every launcher in the starter kit already has a `default:` case that prints "Unknown version number" and calls `std::exit(1)`. The plan should just preserve that case when the switch moves into `*_forward_stream`.

### 7. Nit: the attention v2 tile sweep conflicts with the shared-memory budget (PR 8, lines 889-899)

**Rationale:** The design sweeps tile sizes 16, 32 and 64 but also states that "total static shared memory [is] under 48 KB, so no opt-in needed". At tile 64 the budget is exceeded:
- K tile: 64 x 64 x 4 B = 16 KB.
- V tile: 16 KB.
- Scores: 64 x 128 x 4 B = 32 KB.
- Total: about 64 KB.

Lines 889-899 fix thread mapping, tile shape and buffer sizes in advance, even though the PR is meant to find these by experiment. Either say what changes at tile 64 (dynamic shared memory with opt-in, or scores in registers), or leave these details to the PR.

### 8. Nit: wording of the variant table (Technical Plan section 4, lines 286-300)

**Rationale:** Two statements need tightening:
- "Variant N is variant N-1 plus exactly one change" conflicts with "the next variant is built on the faster of the two". After a negative result, variant N+1 is variant N-1 plus a change, not variant N plus a change.
- Variant 1 ("best version per op") bundles up to five kernel changes into one row.

Neither is wrong, but the "one change per row" claim needs to say this.

### 9. Nit: two overlapping plan documents (header line 7; item 33, lines 986-991)

**Rationale:** The document "supersedes [ROADMAP sections 4-5] where the two disagree". That leaves two partially overlapping plans, and a reader has to compare them to know which one applies. Replace those ROADMAP sections with a pointer to this design instead of editing them line by line.

### 10. Nit: implementation-level detail in the plan (Detailed Implementation, various)

**Rationale:** Most of the low-level detail sits correctly in Detailed Implementation, so the standard's altitude rule is mostly met. Some items are still at code level and will go stale:
- the full field list of `struct Variant` (line 913);
- the exact `rsync` and `oarsub` flags and the polling sleep (lines 628-660);
- the helper bodies in `test_util.h` (lines 712-715).

State the intent and leave these specifics to the code.

## What is sound and should stay

- Hardening the tests first, with negative stubs that must fail.
- Leaving `project.h` byte-for-byte unchanged and putting the new functions in a separate `project_ext.h`.
- Using a third command-line argument instead of giving `version` a second meaning.
- A measurement method that does not depend on hardware counters, with nsys strictly optional.
- Excluding FlashAttention-2 and host-device copy overlap.
- Building `ceilings.cu` on the existing `tools/probe/probe.cu`.

**Files referenced:**
- `/Users/radeshgovind/dev/nova-fct/parallel-computation/deliverables/cuda-gpt2-block/docs/designs/cuda-gpt2-block.md`
- `/Users/radeshgovind/dev/nova-fct/parallel-computation/deliverables/prof-repo/compar2627_project2/src/project/gelu_forward.cu` (existing unknown-version handling)
- `/Users/radeshgovind/dev/nova-fct/parallel-computation/deliverables/prof-repo/compar2627_project2/src/assemble/block_forward.cu` (the `b.qkv` buffer is already `ROWS*3C`)
- `/Users/radeshgovind/dev/nova-fct/parallel-computation/deliverables/prof-repo/compar2627_project2/CMakeLists.txt` (hard-coded `bin/`)
- `/Users/radeshgovind/dev/nova-fct/parallel-computation/deliverables/cuda-gpt2-block/tools/probe/probe.cu`

---

## Part B: Inventive Catalyst Review (egm-inventive-catalyst, Mode: REVIEW)

I found five false compromises: three Major and two Nits. The phrase "No false compromise detected" does not apply. This is an advisory review only.

I read the persona file and the whole design document (1,051 lines). No standards files were supplied, and the persona has its pattern catalogue built in, so the review is complete. As instructed, I treated the documents the design links to as unavailable.

Target: `/Users/radeshgovind/dev/nova-fct/parallel-computation/deliverables/cuda-gpt2-block/docs/designs/cuda-gpt2-block.md`

---

**Finding 1**

1. **Severity**: Major
2. **Affected Scope**: Alternative E (lines 463-475), Technical Plan 4 "Streams and Graphs" (lines 313-320), PR 12 / item 30 (lines 948-957).
3. **False Compromise**: The design treats the three Q/K/V projections as the only independent work in the block. It states that with one packed GEMM "streams have nothing independent to overlap". As a result, variant 4, which the assignment requires, depends on how a GEMM-splitting experiment turns out. If variant 2b wins, streams become a "no-op control". The design also chooses three small 1024x256x256 GEMMs partly to give the streams something to do. That ties the QKV-layout decision to the streams demonstration, two things that should be independent. The premise is false. Every op in a GPT-2 block forward is independent across the batch dimension B: LayerNorm, the linears, attention, GELU and residual all work per row or per (b, h). So independent work always exists, whatever QKV layout wins.
4. **Proposed Resolution**: Segmentation. Split one forward pass into B (or B/2) batch slices, each running the whole block on its own non-blocking stream. The `_stream` launchers and `cublasSetStream` already allow this, and each slice is just a smaller `rows` count with offset pointers. The QKV choice (variant 2 or 2b) then becomes a purely local decision. The streams row is a real overlap experiment: the tail of one slice's small kernels fills the SMs while another slice starts. It also works on top of whichever QKV variant wins. Variant 5 (graph replay) then has a clear reason to exist, because it absorbs the extra launches that slicing creates.
5. **Secondary Liabilities**: About B times more launches and cuBLAS calls per pass, so launch overhead rises unless the graph variant follows. cuBLAS on smaller GEMMs may be less efficient. Each slice needs pointer and offset arithmetic in `gpu_forward`, which is one more thing to explain in the oral exam. Results depend on stream scheduling and will vary more from run to run.

---

**Finding 2**

1. **Severity**: Major
2. **Affected Scope**: Technical Plan 5, decision D1 "Guard against input drift" (lines 363-368); item 15 `bench/bench_kernels.cu` "Setup per op" (lines 773-775); Alternative H (lines 499-505).
3. **False Compromise**: The design keeps graded test edits small by copying each test's sizes, seed and `fill_random` ranges into the bench as "one small function per op". It names drift as "the main way this option fails". The proposed guard (run the CPU reference, then `check_tensor`) does not detect drift. The bench compares its own GPU output with the CPU reference on its own inputs. A bench that uses a different B, T, C or fill range still passes the gate and writes timing rows. Those rows would then describe a different workload from the one the tests validate. So the design gives up "one source of truth for inputs" to keep test edits small, and the guard only appears to cover the gap.
4. **Proposed Resolution**: Extraction. Move each op's input setup (sizes, seed, fill ranges, tolerance) into one shared header next to the planned `test/test_util.h`, and have both the tests and the bench call it. PR 0.5 already edits all five test files and adds a shared header, so the extra edit is a few lines per test. If keeping test edits small is a hard rule, a lighter option is to have the bench print the sizes and a checksum of its inputs in every CSV row. A PR 0.6 check would then compare these with the same values computed from the test's setup.
5. **Secondary Liabilities**: The graded test files depend on a new header, so `git merge upstream/main` is more likely to conflict if the professor changes test setup code. The checksum option adds a verification step and CSV columns but leaves the duplicate code in place.

---

**Finding 3**

1. **Severity**: Major
2. **Affected Scope**: Order of work (lines 400-413), Alternative A (lines 417-426), PR overview (lines 581-599).
3. **False Compromise**: Phase 2 (25% of the grade, nothing in it marked "drop if late") is put at the end of the plan. The reason given is that pipeline rows built on early kernels "would need to be re-measured". The deadline is unknown (Open Questions). The design has already removed the cost that this reasoning relies on:
   - pipeline variants are table rows chosen at run time;
   - per-op versions are fields of each row;
   - CUJ 3 requires every row to be re-runnable from the final commit;
   - `scripts/measure.sh` regenerates `results/pipeline.csv` with no manual steps.

   Re-measuring is one scripted run, not lost work. Delaying all of Phase 2 trades schedule risk on a quarter of the grade for avoiding a cost that is close to zero.
4. **Proposed Resolution**: Segmentation of the variant chain. The structural pipeline changes (PR 9 table and argument parsing, PR 10 sliced QKV, PR 12 streams, PR 13 graphs) can be built and proven correct on the v1 kernels, in parallel with or between the Phase 3 PRs. Variant 1 ("best version per op") becomes a table edit at the end. One final `measure.sh` run then rebuilds every pipeline row from the final commit. The cumulative-chain rule stays intact.
5. **Secondary Liabilities**: Final numbers have to be regenerated before the report, and intermediate PR numbers will differ from the final table, so the PR notes must mark them as provisional. The fused residual+LayerNorm kernel (PR 11) depends on the warp-per-row LayerNorm v2, so it cannot move earlier. The student is also learning streams and graphs while still new to the kernels.

---

**Finding 4**

1. **Severity**: Nit
2. **Affected Scope**: item 23, PR 5 GELU/residual v2 (lines 865-870); Future Improvements, "Size sweeps" (lines 565-566); Problem 3 (lines 55-59).
3. **False Compromise**: The design predicts a flat result for `float4` ("small or no gain warm, because launch cost dominates at 1-4 MB") and accepts it as unavoidable. It moves the one measurement that would separate the optimization's effect from launch cost, a size sweep, into optional future work. The per-kernel comparison and its "why" explanation are graded, and the explanation is only as strong as the evidence that the limit is launch cost and not the kernel.
4. **Proposed Resolution**: Preliminary Action / Dynamics. Make a small size sweep (for example 3-4 values of N for the elementwise ops) a standard option of `bench_kernels` from PR 0.6, not a future improvement. Run the correctness gate only at the test size. Larger sizes are timed with the same code path. That turns "launch cost dominates" from a claim into a measured crossover point.
4. **Secondary Liabilities**: Longer OAR jobs within the 20-minute walltime, extra CSV columns (size) and extra report space. Rows timed at sizes other than the test size are not covered by the correctness gate, so the report must say so.

---

**Finding 5**

1. **Severity**: Nit
2. **Affected Scope**: Alternative J (lines 515-524).
3. **False Compromise**: Part of the reason for rejecting a FlashAttention-style kernel is that one head's K and V (64 KB) "barely exceed the static shared-memory limit". That limit does not bind:
   - the planned v2 already tiles K/V so the full head is never held;
   - sm_89 allows a dynamic shared-memory opt-in well above 48 KB;
   - online softmax (planned as softmax v3) removes the 16 KB score buffer.

   The other rejection reasons are valid on their own: code volume, how much a beginner can explain, and llm.c's tiled-attention result.
4. **Proposed Resolution**: Remove the shared-memory sentence from the rationale. Record the real path in Future Improvements: attention v3 = the v2 K/V tiles + the online-softmax recurrence from softmax v3, with no score buffer. Then the optional extra reuses two parts that are already built.
5. **Secondary Liabilities**: None in the design itself. Building v3 would add one more attention version to test, measure and explain.
