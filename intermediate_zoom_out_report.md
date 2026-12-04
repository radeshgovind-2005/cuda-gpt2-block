# Stage 8: Intermediate Zoom Out Review

Target: `docs/designs/cuda-gpt2-block.md` (full file, lines 1-1051). The document has not been edited since Stages 5-7.
Context: `zoom_out_report.md`, `comprehension_report.md`, `critic_report.md`. GoldfishContext: none.

# Stage 8: Intermediate Zoom Out Review, CUDA GPT-2 Block design

**Target:** `/Users/radeshgovind/dev/nova-fct/parallel-computation/deliverables/cuda-gpt2-block/docs/designs/cuda-gpt2-block.md` (lines 1-1051)

**Review status:** Complete. I read the persona file, the zoom-out standard, the full target, and the Stage 5, 6 and 7 reports. To settle disputed claims about the starter kit, I also read three kit files and grepped the kit's tests:
- `/Users/radeshgovind/dev/nova-fct/parallel-computation/deliverables/prof-repo/compar2627_project2/src/assemble/block_forward.cu`
- `/Users/radeshgovind/dev/nova-fct/parallel-computation/deliverables/prof-repo/compar2627_project2/src/assemble/linear_forward.cu`
- `/Users/radeshgovind/dev/nova-fct/parallel-computation/deliverables/prof-repo/compar2627_project2/src/project/softmax_forward.cu`
- the kit's `test/*_test.cu` files (grep only)

**Verdict:** Pass with changes. Stages 6 and 7 do not change the overall shape of the design. The objective, root-problem focus, phase structure and measurement philosophy are still sound. What the later stages add:
- They confirm one real Blocker (design-1-B1). It is local and cheap to fix.
- They show that about 25 findings come from five underlying issues.
- They show that two of my own Stage 5 recommendations should be revised.

---

## Does the big-picture assessment change?

- **Scope:** Unchanged. No reviewer found work that should be added or removed for the grade, apart from one missing graded measurement (F-NEW below).
- **Root problem:** Unchanged, with one correction. The "trustworthy harness" goal (G0) is the right root fix, but it is only partly carried out: the check is hardened in the tests and left weak in `block_forward` and the bench. That is a design-shape issue (U1), not a wording issue.
- **Simplicity:** Phase 2 is the most complex part of the design. Six findings from four reviewers all land on it (U2).
- **Ordering:** Stronger than in Stage 5. Three stages independently say that infrastructure is front-loaded and almost nothing can be dropped (U3).
- **What is scope noise:** Many Stage 7 Majors come from that stage reading only lines 1-572. The Detailed Implementation Plan already answers them (see "Answered by the detailed plan" below). The real defect is that the architecture section does not summarize decisions made later in the document. That is a documentation fix, not a design change.

---

## Underlying issues (findings grouped by root cause)

### U1. Major (contains the Blocker): the correctness check is written three times, each with different coverage

**Symptoms:**
- design-1-B1: `block_forward` fills with NaN but never counts non-finite values.
- design-1-M1: the bench gate as described at line 366.
- design-1-M9: the error check after the timed loop.
- Stage 5 Nit 5 and catalyst F2: the bench copies each test's setup, so its inputs can drift.

**Root cause:** G0's hardening lives only in `test/test_util.h` (lines 708-715). Three programs decide whether an output is correct: the gtests, `bench_kernels`, and `block_forward`. Each one gets its own partial version of the check:
- The tests get NaN-fill, a finite count and `EXPECT_TRUE`.
- The bench gets a finite count (line 777, which line 366 does not mention) but no NaN-fill before its check launch.
- `block_forward` gets NaN-fill but no finite count. The kit confirms this: line 301 is a bare `check_tensor` at 2e-2.

**Structural fix:**
- Write one verification helper: NaN-fill, launch, synchronize and read the error, count non-finite values, then `check_tensor`.
- Write one setup function per op with sizes, seed and fill ranges.
- Use both in all three programs.

**Placement:** `test/test_util.h` is the wrong home, because `src/assemble/block_forward.cu` and `bench/` would then include from `test/`. Put the helper in a small header next to `project_ext.h`. `src/common/` stays frozen under the design's own rules.

**Effect:** This one change closes B1, M1 and the drift risk, and makes M9 moot. It is cheaper than three separate fixes. It raises Stage 5 Nit 5 to Major. Alternative H's goal of small test edits is still met, because the tests already get the hardening edits in PR 0.5.

**On M9:** It is mostly moot even now. Every kit test and `block_forward` (line 206) calls `cudaEventSynchronize(stop)` before the planned `cudaGetLastError`, and kernel faults are sticky, so they are caught. Keep it as one line inside the shared helper ("synchronize, then check").

### U2. Major: Phase 2 is a chain of experiments that each depend on the last, with the required streams variant at the end

**Symptoms:**
- Stage 5 Major 2 and catalyst F1: the QKV layout is chosen to give the streams variant work.
- design-1-M5 / style-1-M1 / Stage 5 Nit 8 / comprehension F5: the "N-1 plus exactly one change" rule conflicts with the "faster of the two" rule; variant "2b" cannot be selected with a numeric argument.
- design-1-M2, M3, M4: stream join, graph capture, and the cuBLAS handle.
- Comprehension F2: the order of ops inside `block_forward` is never stated.

**Root cause:** The table is a linear chain where each row's base depends on whether the previous experiment won. Variant 4, which is required, sits behind two such outcomes (variant 2 against 2b). The packed-attention fallback, with its own entry point and `Packed` test, exists only to rescue one row.

**Simplest structural fix (replaces my Stage 5 Major 2 recommendation):**
1. Define each variant as an explicit tuple with a named base row, not "N-1 plus one change". This is design-1-M5's own recommendation.
2. Drop the 2b fallback (YAGNI). If sliced QKV loses on its own, record it as a negative row. Variant 3 then builds on variant 1.
3. Variant 4 always uses the three sliced calls on three streams. Its row is "sliced QKV plus streams" against its base. G3 already accepts a small or negative gain. This removes `attention_packed_forward_stream`, the `Packed` test, the "no-op control" branch, and the non-integer variant number.

**Revision of my Stage 5 Major 2:** I withdraw the strided-batched GEMM suggestion as the main path. Like the packed buffer, it makes QKV a single call, so the streams variant would have nothing to overlap. It has the same flaw as 2b.

**On design-1-M4:** One premise is partly wrong.
- The handle question is settled. The kit creates the handle in `block_forward.cu:194` and passes it in, and `linear_forward_cublas` is a plain `cublasSgemm` with no state of its own.
- The shared-workspace concern is valid, and the fix is cheap: one handle per stream.
- The claim that each GEMM "likely fills the GPU" is unsupported. A 1024x256 output covers few cuBLAS tiles on 58 SMs, so overlap is plausible. That is an argument for measuring, not for predicting zero.

### U3. Major: infrastructure comes first and the drop list is nearly empty

**Symptoms:**
- Stage 5 Major 1, catalyst F3, structural-1-M6 (the diagram leaves out PR 0.6).
- The schedule risk in design-1-M7 / structural-1-M1.

**Effect of the new findings:** Three independent stages reach the same conclusion, which raises my confidence in Stage 5 Major 1. Structural-1-M6 shows the design is inconsistent with itself as well as heavy: the architecture section's order skips PR 0.6.

**Fix (unchanged):** Run PR 0 (minimum), then PR 0.5, then Phase 1, then PR 0.6. Mark cold-L2 timing, `sass.sh`, `try_nsys.sh`, `_kernel_info` and `plots.py` as drop-if-late.

**On catalyst F3:** Its suggestion to build the Phase 2 structure on v1 kernels fits once U2 has simplified the chain. Adopt it only as "PR 9's table and argument parsing may land early". Moving streams and graphs earlier would give a beginner two new subjects at once.

### U4. Major: the architecture section is missing shared reference facts and does not summarize later decisions

**Symptoms:**
- Comprehension F1: no table of dimensions.
- Comprehension F2: no op sequence.
- Comprehension F3: unclear whether softmax runs in the pipeline.
- The "answered by the detailed plan" Stage 7 findings listed below.

**Comprehension F3, settled:** The kit's `gpu_forward` (lines 150-172) never calls `softmax_forward`, because attention computes its own softmax. PR 7 therefore cannot affect Phase 2. That is fine, since softmax v3 is already droppable, but the document must say so, because otherwise "best version per op" looks incomplete.

**Fix:** One table of dimensions (B, T, C, NH, HS, ROWS, MAX_T) and one seven-line op sequence (LN1, then QKV, then attention, then projection, then residual 1, then LN2, then MLP and GELU, then residual 2) remove most of this group. It costs about 15 lines and gives the largest gain in readability.

### U5. Major (strengthened): two build trees plus copies of `bin/`

**Symptoms:** Stage 5 Major 4, plus comprehension F6: it is unclear which build `./bin/` holds, and the CUJ 3 re-run command (`./bin/block_forward 1 gpu 4`) may not reproduce the reported numbers.

**Effect of the new finding:** F6 is the concrete cost I predicted in Stage 5. The workaround already causes a reproducibility gap in a core user journey.

**Fix (unchanged):** Measure whether `-DCHECK` changes timings. If it does not, use one build. Otherwise make the output folder overridable in CMake, and print the binary's path in CUJ 3 commands.

---

## A new issue not in Stage 5

### F-NEW. Major: the graded CPU column has no measurement method (comprehension F4)

The per-kernel table (CPU / v1 / v2) is a graded deliverable (G2, G5). The bench runs the CPU reference only as a correctness check, and the only planned CPU timing is for the whole block.

This is the only finding from Stages 6 and 7 that exposes a gap in graded scope. It needs no new component: the bench should time the CPU reference it already calls (for example with `std::chrono` and K repeats) and write a `cpu` row.

---

## Answered by the detailed plan

These Stage 7 findings ask for things the Detailed Implementation Plan already contains. Fix them with a one-line summary or pointer in the architecture section, not new design work:
- **design-1-M2 (stream join and timing stream):** lines 950-956 specify the fork and join on events, timing events on s0, and a `cudaDeviceSynchronize` after the loop.
- **design-1-M6 (per-op tests for new kernels):** the `FusedResidual` test at 1e-3 (line 944) and the `Packed` test (line 932) already exist. With U2, `Packed` goes away.
- **design-1-M1 (bench lets NaN through):** the finite count is already in the bench gate (line 777). Only the NaN-fill is missing, which U1 covers.
- **design-1-M3 (graph capture rules):** line 961 already gives the capture mode, and line 966 says cuBLAS is set to s0 before capture. The valid remaining point is a sentence saying no legacy-stream call (plain launchers, `cudaMemcpy2D`) may appear in the captured path. That belongs in PR 13, not in a PR 0 investigation.

---

## Recommendations that add more complexity than they are worth

1. **Catalyst F1: batch-slice the whole block across streams.**
   - It solves the "independent work" problem, but at a high cost for a solo beginner: about B times more launches, offset arithmetic in `gpu_forward`, smaller and less efficient GEMMs, and noisier results.
   - It also makes the graph variant necessary just to pay back the extra launches.
   - U2's fix (always use sliced QKV for variant 4) gets the same independence from the QKV layout with no new code. Reject it, or list it under Future Improvements.
2. **Catalyst F4: a size sweep in PR 0.6.**
   - It adds to the front-loaded infrastructure that U3 is trying to shrink, and it produces rows the correctness gate does not cover.
   - Keep it in Future Improvements, or make it drop-if-late after Phase 3.
3. **Catalyst F2's checksum alternative (sizes and an input checksum in every CSV row plus a verification step).**
   - It keeps the duplicated setup and adds checking machinery on top. Sharing the setup code (U1) is simpler. Reject it.
4. **design-1-M7 / structural-1-M1: a full Risks & Mitigations section.**
   - It is legitimate for standard compliance, but it should be a short table of pointers (risk, then where it is handled). Repeating prose from five sections would add length and invite the copies to drift apart.
   - Only schedule risk (U3) and the fixed-size limit lack a mitigation today.
5. **design-1-M3's recommendation to audit `linear_forward.cu` in PR 0 and name a fallback.**
   - The wrapper is 15 lines of a plain `cublasSgemm`, so there is nothing to audit. A fallback plan for capture is premature until PR 13 shows a failure.
6. **My own Stage 5 Major 2 (strided-batched GEMM).** Withdrawn as the main path; see U2.

The style findings (M1-M7, N1-N19) are proportionate wording calibrations and do not change the design. The relative-link fix has been raised in four stages and is a single mechanical edit.

---

## Priority for the overall shape

1. **U1, including design-1-B1.** It is the only Blocker, and G0 is the foundation of every graded number. One shared helper fixes it.
2. **U2.** It removes the most contingent complexity: one fallback code path, one test, one non-integer variant, and the dependence of the required streams variant on another experiment. It also resolves the most cross-stage findings.
3. **F-NEW.** It is the only missing piece of graded scope.
4. **U3.** The deadline is unknown and the author is a solo beginner, so the risk to the schedule is real.
5. **U4.** About 15 lines that make the document checkable by a fresh reader.
6. **U5.** Removes a workaround that already breaks the CUJ 3 re-run.

Everything else is wording, links or standard-compliance housekeeping.
