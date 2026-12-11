# Stage 7: Critic Review (round 1)

Target: `docs/designs/cuda-gpt2-block.md`. Scope: FeatureRange, lines 1-572.
Reviewers:
- egm-design (standard: feature-spec-standard): completed
- egm-structural (standard: feature-spec-standard): completed
- egm-style (no standard): completed

GoldfishContext: none.

## Consolidated findings (deduplicated)

There is one Blocker. The other items were raised by two or more reviewers, or repeat findings from Stages 5 and 6.

| ID | Sev | Finding | Raised by | Lines |
|---|---|---|---|---|
| design-1-B1 | 🔴 | The `block_forward` NaN-fill after the warm-up does not catch a broken timed pass, because `check_tensor` passes NaN and `block_forward` gets no finite-count check. | design | 42-43, 228-231 |
| design-1-M1 | 🟡 | The bench correctness gate uses bare `check_tensor`, so a version that outputs NaN can still record timings. The D1 guard does not detect drift either (Stage 5). | design; Stage 5 catalyst F2 | 363-368 |
| design-1-M2 | 🟡 | Variant 4 does not specify the stream join or which stream the timing events are recorded on. With non-blocking streams the reported speedup can be inflated. | design | 313-317 |
| design-1-M3 | 🟡 | Variant 5 does not state its graph-capture constraints (legacy stream, capture mode, the cuBLAS wrapper that must not be edited). | design | 255-257, 317-320 |
| design-1-M4 | 🟡 | `cublasSetStream` needs the handle, which lives in the `linear_forward.cu` wrapper that must not be edited. Three streams would share one handle and its workspace. | design | 316-317 |
| design-1-M5 / style-1-M1 | 🟡 | "Variant N = N-1 + exactly one change" contradicts "build on the faster of the two". Variant 4 has no basis if variant 2 loses. | design, style; Stage 5 zoom-out N8; Stage 6 F5 | 286-300, 469-475 |
| design-1-M6 | 🟡 | The fused kernel and the other kernels added in `project_ext.h` are only checked by the end-to-end test at 2e-2. They have no per-op test. | design | 89, 192, 215, 293 |
| structural-1-M1 / design-1-M7 | 🟡 | There is no Risks & Mitigations section. Schedule, cluster, upstream-merge, clock-variance and fixed-size risks have no mitigation. | structural, design | whole range |
| structural-1-M4 / design-1-M8 / style-1-M7 | 🟡 | The relative links do not resolve from `docs/designs/`. The professor's ruling has no evidence anyone can open. | all three; Stage 5 | 6-7, 435, 548-559 |
| design-1-M9 | 🟡 | `cudaGetLastError` without a synchronize misses errors that happen while a kernel runs. | design | 230 |
| structural-1-M2 / style-1-M4 | 🟡 | The D1 "Options A/C" labels clash with Alternatives A and C. The options are actually Alternatives H and I. | structural, style | 375-376, 499, 507 |
| structural-1-M3 | 🟡 | The Reason-for-Rejection lines of Alternatives H and I state no trade-off. | structural | 504-505, 513 |
| structural-1-M5 | 🟡 | Additional Resources and Future Improvements are H3 headings under Non-Functional Requirements. | structural | 544-571 |
| structural-1-M6 | 🟡 | The order-of-work diagram leaves out PR 0.6. | structural | 400-409 |
| style-1-M2 | 🟡 | The listed substitutes are said to "replace" hardware counters, which claims more than they can measure. | style | 335-336 |
| style-1-M3 | 🟡 | G4 says "every number" includes cold L2, but the pipeline is excluded and the reason is unclear. | style | 96-100, 324, 371-374 |
| style-1-M5 | 🟡 | The three lists of files that must not change do not match. | style | 191-217, 540-542 |
| style-1-M6 | 🟡 | The FlashAttention shared-memory reason is imprecise: the static limit does not bind. | style; Stage 5 catalyst F5 | 518-519 |

### Orchestrator check against the starter kit (`../prof-repo/compar2627_project2`)

- **design-1-B1 is confirmed.** `src/assemble/block_forward.cu:301` checks the result with the bare `check_tensor(...)` at 2e-2, and the kit has no `isfinite` check anywhere. If `check_tensor` passes NaN, as the design itself states at line 42, then a timed pass that writes nothing leaves the NaN-filled output unchanged, and the check passes.
- **design-1-M4 is partly wrong.** The cuBLAS handle is created in `block_forward.cu:193-194` and passed as an argument to `linear_forward_cublas(cublasHandle_t handle, ...)`. The pipeline owns the handle, so `cublasSetStream` is reachable. The concern about three streams sharing one handle's workspace still applies.

There are about 26 nits. They are listed in full in the reports below; the main themes are undefined terms ("the PDF", "the brief", DI cluster, B/T/C/NH/HS), the nsys version written two ways, threshold rules for "faster", point of view, and `float4` tail handling.

---

## Part A: Design Critic (egm-design)

# Design Critic review: CUDA GPT-2 Block design doc, Stage 7, round 1

**Target:** `/Users/radeshgovind/dev/nova-fct/parallel-computation/deliverables/cuda-gpt2-block/docs/designs/cuda-gpt2-block.md`, lines 1-572
**Standard:** `/Users/radeshgovind/.claude/plugins/cache/egm/egm/0.2.0/resources/document_standards/feature-spec-standard.md`
**Mode:** REVIEW

**Verdict: changes required.** There is 1 Blocker, 9 Majors and 7 Nits. The Blocker is that the proposed fix for the `block_forward` test hole does not catch a broken timed pass.

I read the persona file, the standard and the whole target range. The starter kit and every file the document links were not available, so claims about the kit are taken from the document itself.

---

## 🔴 Blocker

### B1. The `block_forward` fix does not catch a broken timed pass
**Lines:** 42-43, 228, 231

- Line 228 adds the non-finite check "in each test". `block_forward` is a program, not a gtest, so that check is not added to it.
- Line 231 fixes the warm-up hole by filling the output with NaN after the warm-up.
- Line 42 says `check_tensor` passes NaN, because `NaN > maxdiff` is false.

Taken together: if the timed passes write nothing, the output stays all NaN, and the end-to-end check passes. The proof on line 231 ("Breaking the timed path must FAIL") would fail as designed. This is G0, the goal that "blocks everything", and the Phase 1 gate (G1) and every pipeline row (G3) rest on it.

**Recommendation:** Add the same `std::isfinite` count, followed by a hard failure, to `block_forward.cu` before its check runs. List it as its own row in the table. Also confirm against the kit which comparison `block_forward` actually uses. If it uses a different helper, the analysis has to be redone for that helper.

---

## 🟡 Major

### M1. The bench's guard against input drift also lets NaN through
**Lines:** 363-368

The bench's correctness gate is "CPU reference and `check_tensor` once with the tests' tolerance". Line 42 already shows that `check_tensor` passes NaN. A NaN-producing version would therefore pass the gate and write timing rows. That breaks the promise on line 368 that "a timing can then only exist for an output that passed".

**Recommendation:** The bench must NaN-fill the output before its check launch and must count non-finite values. In other words, it should reuse the hardened test logic, not the bare `check_tensor`.

### M2. Variant 4 does not say how timing joins back after the streams
**Lines:** 313-317

The variant uses non-blocking streams. Non-blocking streams do not synchronize with the legacy default stream. If `block_forward`'s timing events are recorded on stream 0, which is likely given "takes no stream argument" (line 62), the stop event can complete before work on the side streams finishes. The variant would then report an inflated speedup.

The document says attention waits on the three projections, but not which stream attention runs on. It also does not say that all later work, and the stop event, are ordered after the join.

**Recommendation:** Spell out the full fork and join. Record an event on the origin stream, make the three streams wait on it, record one event per stream, and make the origin stream wait on all three. Then state which stream the timing events are recorded on.

### M3. Variant 5 ignores the rules of CUDA Graph capture
**Lines:** 255-257, 317-320

- Capture cannot start on the legacy NULL stream.
- In the default global capture mode, any legacy-stream work started during capture invalidates the capture. That includes the plain launchers, which use stream 0 (line 255), any `cudaMemcpy2D` (variant 0 path) and any synchronizing call.
- Variant 5 depends on `linear_forward_cublas`, which must not be edited. Its internals (handle creation, stream use, any synchronization or allocation inside it) decide whether capture works at all.

The design does not say which capture mode it uses. It does not confirm that every op in the pass goes through a `_stream` form on the capture stream. It also does not say how the warm-up and the NaN-fill (line 231) interact with replaying the graph.

**Recommendation:** List the rules the capture must follow, check `linear_forward.cu` against them in PR 0, and name a fallback if cuBLAS inside the unedited wrapper cannot be captured.

### M4. Assumption that cuBLAS can be moved between streams is unchecked
**Lines:** 316-317

`cublasSetStream` needs access to the handle. That handle lives inside `src/assemble/linear_forward.cu`, which must not be edited (line 207). If the handle is local or static to that file, the pipeline cannot reach it.

Even if it can, issuing three GEMMs on three streams through one handle shares one workspace between concurrent kernels. NVIDIA's guidance is one handle per stream, or a separate workspace per stream.

The document also gives no evidence that a 1024x256x256 GEMM leaves enough of the 58 SMs idle for overlap to happen. That is unlike line 307, where the risk is at least named.

**Recommendation:** Check the wrapper's handle ownership in PR 0, and pick one handle per stream. State plainly that overlap may be close to zero because each GEMM likely fills the GPU.

### M5. The variant chain is inconsistent, and variant 4 depends on variant 2 winning
**Lines:** 286-287, 298-300, 308-311, 469-475

1. Line 286 says each variant is the previous one plus exactly one change. Line 300 says the next variant is built on whichever of the two is faster. If variant 2 loses, variant 3 is variant 1 plus the fusion, not variant 2 plus one change. The fixed table and the report rows then no longer match the diagram.
2. The fallback for variant 2 (Alternative E) is declared to leave "nothing independent to overlap" (line 470). So if variant 2 loses, variant 4 has no basis. Yet variant 4 is marked as required ("no (PDF names streams)", line 597, cross-reference).

**Recommendation:** Define the table as explicit tuples, each with a named base variant, rather than "N-1 plus one change". Add a decision rule for variant 4 if variant 2 loses. For example, keep the sliced calls for variant 4 even when they lose on their own, and report the combined effect.

### M6. The fused kernel and the pipeline-only code have no unit-level correctness check
**Lines:** 89, 192, 215, 293

Variant 3's fused residual + LayerNorm kernel, and any packed-stride attention fallback, live in `project_ext.h`. As far as this range says, they are checked only by the end-to-end test at 2e-2. That is 20 to 200 times looser than the per-kernel tolerances (1e-3 and 1e-4, line 79). A real bug, such as a wrong epsilon or a variance off by one row, can pass at 2e-2.

**Recommendation:** Every new kernel in `project_ext.h` gets its own gtest against a composed CPU reference at the per-op tolerance, with the same NaN-fill and finite checks.

### M7. Standard gap: there is no Risks & Mitigations section
**Whole range; standard sections "Risks & Limits" and "Requirements"**

The standard says the spec must "explicitly call out its own constraints … failure modes, security implications, scalability limits, and how they will be mitigated". Risks are scattered in the text instead (lines 306-311, 363-368, 348-352), and several are never mitigated:

- **Schedule.** The deadline is unknown (line 129) and the student is a single CUDA beginner. Yet only the v3 PRs can be dropped (cross-reference, lines 591-598).
- **Cluster access.** The plan depends on OAR queue time, exclusive `alakazam` nodes, and nodes possibly being different or unavailable.
- **Upstream kit changes.** Changes merged from upstream after PR 0.5 could undo the hardening edits to `test/*` or conflict with them.
- **Clock variance.** The GPU clock cannot be locked, and the document gives no rule for when a spread is too wide to report a speedup.
- **Fixed sizes.** No scalability limit is stated. All conclusions hold only for the fixed B/T/C. Size sweeps are only a future idea (line 565).

**Recommendation:** Add a "Risks & Mitigations" section that lists each risk with its trigger, impact and mitigation.

### M8. The professor's ruling and every relative link cannot be followed
**Lines:** 6-7, 51-53, 435-436, 548-559

The standard forbids attributing a decision to a maintainer without a link to evidence. Alternative B's rejection rests on "The professor said …" (line 435), and the only evidence is `LOGS.md` (line 559). From `docs/designs/`, that link and all the other relative links do not resolve: `concepts_brief.md`, `docs/ROADMAP.md`, `README.md`, `docs/research/prior-art.md` and the rest. A fresh reader therefore cannot check:
- the predecessor document;
- the "supersedes" claim;
- the professor's ruling;
- the measured baselines (232 GB/s, 1.3 TB/s, 1.4-3 µs).

**Recommendation:** Fix the link paths (for example `../../LOGS.md`). Quote the professor's reply inline, with its date and channel.

### M9. Running the timing build only catches launch errors
**Line:** 230

`cudaGetLastError()` after the timed loop catches launch-configuration errors. It does not catch errors that happen while a kernel runs, such as an illegal address, unless a synchronize comes before it. A kernel that faults while running in a Release build could be recorded as very fast.

**Recommendation:** Call `cudaDeviceSynchronize()` (or synchronize on the stop event), then check both `cudaGetLastError()` and the synchronize return code.

---

## 🟢 Nits

### N1. The scope of "Supersedes" is vague
**Line:** 7

"Where the two disagree" makes the reader diff two documents. List the specific items that are overridden.

### N2. G3 has no rule for "faster"
**Lines:** 88-89

"Faster than the all-v1 pipeline" needs a rule, given the unlocked clock. For example: the medians differ and the min-max ranges do not overlap.

### N3. Cold-L2 eviction has unstated side effects
**Line:** 330

The 96 MB scratch write can leave dirty lines being written back to DRAM while the measured kernel runs, and the write may not be finished when the start event fires. Order the work explicitly (eviction, then event record, then the kernel) and mention write-back pressure as a caveat.

### N4. "Best version per op" is chosen in isolation
**Lines:** 291, 594 (cross-reference)

If variant 1 is picked from bench numbers (isolated, warm L2), it may not be the best choice inside the pipeline. Say which measurement decides.

### N5. The `float4` versions assume alignment and size
**Line:** 263

The `float4` versions assume 16-byte alignment and an element count divisible by 4. State the tail handling, or assert the assumption.

### N6. Two claims have no citation
**Lines:** 412, 497, 519-520

- Line 412: "the order of work does not change the grade" assumes there are no checkpoints for each phase.
- Lines 497 and 519-520: "llm.c's tiled version lost to its naive one at similar sizes" has no citation or numbers.

### N7. Two operational claims are unchecked
**Lines:** 170, 344

- Line 170 (CUJ 3): "within the run-to-run spread" may not hold on a different node or at a different clock. Qualify it as same node, or use a tolerance band.
- Line 344: the document does not confirm that OAR allows exclusive node reservation on this shared cluster.

---

## Part B: Structural (egm-structural)

I read the persona file, the standard and lines 1-572 of the target. The only lines I read past 572 were the headings and lines 991-995, to check cross-references.

# Structural Goldfish Review: Stage 7, round 1

**Target:** `/Users/radeshgovind/dev/nova-fct/parallel-computation/deliverables/cuda-gpt2-block/docs/designs/cuda-gpt2-block.md`, lines 1-572
**Standard:** `/Users/radeshgovind/.claude/plugins/cache/egm/egm/0.2.0/resources/document_standards/feature-spec-standard.md`
**Persona:** `/Users/radeshgovind/.claude/plugins/cache/egm/egm/0.2.0/agents/structural.md` (Mode: REVIEW)

## Structure map (in scope)

- H1 `# CUDA GPT-2 Block: Design and Build Plan` (L1), then a metadata list (L3-7) and a rule (L9).
- H2 sections: Overview (L11), The Problem (L32), Goals (L71), Non-Goals (L110), Open Questions (L127), Critical User Journeys (CUJs) (L142), Technical Plan (Architecture) (L181), Alternatives Considered (L415), Non-Functional Requirements (L526).
- H3 sections: CUJ 1-4; Technical Plan sections 1-7; Alternatives A-J.
- After a rule at L544: H3 Additional Resources (L546) and H3 Future Improvements (L561), then a rule at L571.

The standard's requirements map like this:

| Standard requirement | Where it is |
|---|---|
| Problem Statement | "The Problem" |
| Goals & Non-Goals | "Goals" and "Non-Goals" |
| Proposed Architecture | "Technical Plan (Architecture)" |
| Alternatives Considered | "Alternatives Considered" |
| Risks & Mitigations | **no section** |

Headings never skip a level. No code block or table is left unclosed or has broken borders, and bullets use `*` throughout.

---

## Findings

### 🟡 Major 1: There is no "Risks & Mitigations" section

- **Scope:** the whole range. Risk content is spread over L39-64, L230, L306-311, L348-352, L363-368, L373-374 and L537-539.
- **Discrepancy:** The standard's "Risks & Limits" section says the spec must "explicitly call out its own constraints… failure modes, security implications, scalability limits, and how they will be mitigated". Its requirements list names "Risks & Mitigations" as an expected area. The document has no heading for this.
- **Where the risks actually are:**
  - The only paragraph with an explicit "Risk:" label is inside the QKV paragraph (L306).
  - Input drift is in Decision D1 (L363).
  - Clock locking and timer resolution are in the run protocol (L348-352).
  - Secrets are under Non-Functional Requirements (L537).
  - The four problems at L39-64 are risks with fixes, but they sit under "The Problem".
- **Rationale:** A reader new to the project cannot confirm that all major risks were handled without collecting them from five sections. Add an H2 "Risks & Mitigations" with a risk / mitigation / where-addressed table that points back to these places. Scalability limits (fixed T = 128, a single GPU model) are never stated as limits at all.

### 🟡 Major 2: The labels "Option A" and "Option C" clash with Alternatives A and C

- **Scope:** L375-376, L499, L507.
- **Discrepancy:**
  - L375 says "Options A (extend the tests) and C (scripts only) are recorded under Alternatives Considered."
  - In that section, "Alternative A" (L417) is the PDF phase order and "Alternative C" (L442) is changing launcher signatures.
  - The D1 options are actually filed as Alternative H (L499) and Alternative I (L507), with "(D1 option A/C)" added to their headings.
  - The chosen option B is never named as "Option B" anywhere.
- **Rationale:** A reader who follows L375 lands on two unrelated alternatives. Rename the D1 options (for example D1-a, D1-b, D1-c) and make L375 point to "Alternatives H and I".

### 🟡 Major 3: Alternatives H and I give no trade-off in their "Reason for Rejection" lines

- **Scope:** L504-505, L513.
- **Discrepancy:** The Alternatives Rule says rejection rationales "must state concrete technical or scope trade-offs". Both reasons only say "Rejected by author (2026-12-04, decision D1)", which points to a decision rather than giving a reason.
  - Alternative H's reason says "in favour of the separate `bench/bench_kernels.cu`" with no "because".
  - Alternative I's reason has no rationale at all.
  - Every other alternative (A-G, J) states its reason inside the Reason field.
- **Rationale:** The Cons lines hold the trade-offs, but the Reason field has a different format here than in the other eight alternatives. State the deciding trade-off in the field, for example "cold-L2 numbers cannot be produced".

### 🟡 Major 4: The relative links do not resolve from `docs/designs/`

- **Scope:** L6, L7, L548-556, L559.
- **Discrepancy:** The links are written as if the document sat at the repository root:
  - `concepts_brief.md`, `brainstorm_review_report.md`, `README.md` and `LOGS.md` resolve to `docs/designs/<file>`.
  - `docs/ROADMAP.md` and `docs/research/prior-art.md` resolve to `docs/designs/docs/...`.
  - From this folder they should be `../../README.md`, `../ROADMAP.md`, `../research/prior-art.md`, and so on. The current links fail in any Markdown renderer.
  - L557 gives the starter kit as a bare relative path, `../prof-repo/compar2627_project2`, without saying what it is relative to. From `docs/designs/` it does not point to the kit either.
- **Rationale:** This is a link compliance gap. The "Predecessor" and "Supersedes" metadata and the whole Additional Resources section depend on these links.

### 🟡 Major 5: "Additional Resources" and "Future Improvements" sit under the wrong H2

- **Scope:** L544-571.
- **Discrepancy:** Both are H3 headings placed after `## Non-Functional Requirements`. In the heading outline they become subsections of Non-Functional Requirements; the rule at L544 does not end an H2 section. Neither is a non-functional requirement.
- **Rationale:** The outline and table of contents will put them in the wrong place. Make them H2, or put them under an H2 such as "Appendix". This is a heading-hierarchy issue.

### 🟡 Major 6: The order-of-work diagram leaves out PR 0.6

- **Scope:** L400-409; cross-checked against L746.
- **Discrepancy:** The diagram at L403-408 runs PR 0 → PR 0.5 → Phase 1. The Detailed Implementation Plan has a "PR 0.6: extension header, stream launchers, bench" (L746), which delivers `project_ext.h` and `bench/bench_kernels.cu`. Sections 1, 3 and 5 depend on both of those, and Phase 1 testing and measurement need them.
- **Rationale:** The architecture's own order of work disagrees with the PR plan it is supposed to summarize. A reader of the in-scope part would not know the bench is built before Phase 1.

### 🟢 Nit 7: Section name used in cross-references does not match the heading

- **Scope:** L130, L259.
- **Discrepancy:** Both lines say "the Detailed Implementation section", but the heading is "Detailed Implementation Plan" (L573).
- **Rationale:** Use the exact heading text, ideally as an anchor link.

### 🟢 Nit 8: Decisions and sub-topics use bold lead-ins instead of headings

- **Scope:** L302 ("**QKV without copies.**"), L313 ("**Streams and Graphs.**"), L354-355 ("**Decision D1 …**").
- **Discrepancy:** Decision D1 is referred to elsewhere (L499, L504, L507, L513), but it has no heading or anchor.
- **Rationale:** An H4 such as `#### Decision D1: separate measurement program` would make it linkable and show up in the outline.

### 🟢 Nit 9: The nsys version is written two ways

- **Scope:** L51 ("nsys 2022.4"), L434 ("nsys 2022.4.2.1").
- **Rationale:** Use one form throughout.

### 🟢 Nit 10: "the PDF" and "the brief" are never defined

- **Scope:**
  - "the PDF": L412, L431, L523.
  - "the brief": L511.
- **Discrepancy:** Elsewhere the document says "the assignment" (L35, L49). "The PDF" first appears at L412 and is never defined as the assignment handout. "The brief" depends on the unresolved `concepts_brief.md` link.
- **Rationale:** A fresh reader has to guess what these refer to. Pick one term and use it throughout.

### 🟢 Nit 11: An inline code span is broken across lines

- **Scope:** L540-542.
- **Discrepancy:** The `git diff upstream/main -- src/reference …` command is one inline code span that wraps over three source lines and splits right after `--`. It renders, but it is hard to copy, and it is a long command that needs to be exact.
- **Rationale:** Put it in a fenced `text`/`sh` block, as at L189 and L273.

### 🟢 Nit 12: The problem section heading does not use the standard's wording

- **Scope:** L32.
- **Discrepancy:** The heading is "## The Problem"; the standard calls this area "Problem Statement".
- **Rationale:** It is easy to map, but the standard's exact wording makes compliance checks direct.

---

## Verdict

Revise before approval. There are no Blockers and 6 Majors (1 to 6). Major 1 is a gap in standard compliance, Majors 2 and 6 are cross-reference or consistency errors, Major 3 is a gap in the Alternatives Rule, Major 4 is broken links, and Major 5 is a heading-hierarchy violation. The six Nits are cosmetic or about consistent terms.

The required content for problem, goals, non-goals, architecture and ten alternatives is present and mostly in a consistent format. Majors 2 and 6 aside, the in-scope cross-references checked here are correct: "Technical Plan section 4/5/6" at L439, L475 and L495 point to the right places, and L552 "replaced below" resolves to the PR template at L991-995.

---

## Part C: Style (egm-style)

# Style Goldfish review: CUDA GPT-2 Block design doc, lines 1-572 (Stage 7, round 1)

**Review status:** Complete. I read the persona file and the target document. No style standard was supplied, so the audit uses the persona's own audit vectors. I read lines 573 onward only to check cross-references (K = 11 and R = 100 at lines 772 and 779; the PR template note at line 991). Severities are written as text, without emoji symbols.

**Verdict:** No Blockers. 7 Major and 19 Nit findings. Most Majors are claims that go further than the document's own method supports, or rules that contradict each other.

---

## Major

**M1. Lines 286-287 vs 298-300: the claim "exactly one change" contradicts the fallback rule.**
- Lines 286-287 say "variant N is variant N-1 plus exactly one change. This makes the speedup of each row the effect of one change."
- Lines 299-300 say the next variant "is built on the faster of the two." Once a change is rejected, variant N+1 is no longer variant N plus one change.
- Variant 1, "best version per op" (line 291), changes up to five ops at once. So it is not one change either.
- Action: CALIBRATE. Say that each row's baseline is the variant it was built on, and say that variant 1 combines the per-op version choices.

**M2. Lines 335-336: "Replaces" claims more than the substitutes measure.**
- Theoretical occupancy from `cudaOccupancyMaxActiveBlocksPerMultiprocessor` does not replace achieved occupancy.
- Finding `LDG.E.128` or `SHFL` in the SASS shows that an instruction was emitted. It does not measure load/store efficiency.
- The report will inherit this framing.
- Action: CALIBRATE. Use "Substitute for (not equivalent to)" and name what each substitute cannot show.

**M3. Lines 96-100, 324 vs 371-374: the "Every number" claims have an exception.**
- G4 and line 324 say every number in the report comes from one method that includes warm and cold L2.
- Lines 373-374 exclude the pipeline from cold-L2 runs.
- The reason given ("one pass moves more data through L2 than any single kernel") does not explain why cold runs are skipped or meaningless. A reader cannot follow it.
- Action: CALIBRATE G4 to name the pipeline exception, and state the actual reason in one plain sentence.

**M4. Lines 375-376 vs 417-513: the option letters clash with the Alternative letters.**
- Line 375 says "Options A (extend the tests) and C (scripts only) are recorded under Alternatives Considered."
- In that section, Alternative A is "Follow the PDF order" and Alternative C is "Change the launcher signatures." The D1 options are actually Alternatives H and I.
- The chosen option (B) is never labeled.
- Fix: point to "Alternatives H and I" directly, or label the D1 options D1-A, D1-B and D1-C everywhere.

**M5. Lines 191, 196, 206-208, 217, 540-542: the rules for protected files disagree.**
- Lines 206-208 protect only "the existing declarations in `include/project.h`", which implies additions are allowed.
- Line 217 ("byte-for-byte") and the conformance diff at lines 540-542 require the whole file to be unchanged.
- Line 191 marks `include/linear_forward.h` unchanged, and line 196 marks `src/common/` unchanged. Neither appears in the protected list (206-208) or in the conformance `git diff` (540-542).
- Fix: state one list and use it in all three places.

**M6. Lines 518-519: the shared-memory reason for rejecting FlashAttention is imprecise.**
- "One head's K and V (64 KB) barely exceed the static shared-memory limit." The 64 KB figure is correct (2 x 128 x 64 x 4 B).
- "Barely" is a judgment: 64 KB is 33% over the 48 KB static limit.
- Opt-in dynamic shared memory on sm_89 allows about 99 KB per block, so the limit is not binding.
- Action: CALIBRATE. Name the static-vs-dynamic limit, or drop the point and keep the complexity argument.

**M7. Lines 7, 6, 548-559: the relative links do not resolve from `docs/designs/`.**
- For example, `docs/ROADMAP.md` resolves to `docs/designs/docs/ROADMAP.md`.
- The "Supersedes" line (7) and the whole Additional Resources section depend on these links.
- A fresh reader cannot reach any cited source. This review also could not check any claim attributed to them, such as the bandwidth baselines or the professor's reply.

---

## Nit

**N1. Lines 15, 78, 291: three names for version 1.** v1 is called "simple", "naive" and "kit baseline". Pick one term.

**N2. Lines 37, 299: subjective words.** "Producing those numbers honestly" and "an honest negative result" are subjective. Replace with the concrete property: "verifiably" or "a measured negative result". Action: DROP the adjective.

**N3. Lines 55-59: unclear heading and vague figures.**
- "The timings measure L2 cache, not DRAM, unless we say otherwise" is unclear. It means "unless the method evicts L2."
- "A kernel that runs for a few µs" (line 59) should match the threshold at line 350 ("less than about 10 µs").

**N4. Point of view changes between "we/our" and "the student/the author".**
- "We/our" appears at lines 55, 193, 234, 332, 385 and 495.
- "The student" or "the author" appears at lines 19, 106, 148 and 424.
- Choose one point of view.

**N5. Lines 51 vs 434: two versions given for the same nsys.** "nsys 2022.4" and "nsys 2022.4.2.1" refer to the same install. Use one.

**N6. Line 66: filler.** "In short" adds nothing. DROP.

**N7. Lines 81, 89: the tolerance metric is not named.** "Passes at 2e-2" does not say what is compared. State it, as lines 79-80 do for the kernels.

**N8. Line 89: "faster than the all-v1 pipeline" has no threshold.** Given that the GPU clock cannot be locked (line 348), state "by more than the min-max spread." Action: CALIBRATE.

**N9. Line 98: "several runs" is vague.** The values (K = 11, R = 100) appear only at line 772. State them here or point to line 772.

**N10. Line 100: unclear antecedent.** In "stated in the report as a limitation", the limitation is the lack of hardware counters, not the method itself.

**N11. Lines 122-124: nsys cannot supply these metrics.** "Unless counter access or a working nsys appears" implies nsys could provide `gld_efficiency` or achieved occupancy. nsys is a timeline tool and does not. Action: CALIBRATE.

**N12. Lines 130-131, 259: outdated wording.**
- "Will mark which PRs can be dropped" is out of date: the "Drop if late" column already exists (lines 578 and 581).
- The section is called "Detailed Implementation section", but its heading is "Detailed Implementation Plan."

**N13. Line 168: misleading example.** `./bin/block_forward 1 gpu 4` passes a kernel version, yet line 284 says the kernel version is ignored when the variant is 1 or higher. The "1" suggests it has an effect.

**N14. Line 222: the claim "so that a wrong result cannot pass" is too broad.** Output that is wrong but within tolerance still passes. Say instead that the five listed holes can no longer hide a wrong result. Action: CALIBRATE.

**N15. Line 265: "online single-pass softmax" is inaccurate.** Online softmax combines max and sum into one pass, but writing the output still takes a second pass. Action: CALIBRATE.

**N16. Lines 298, 306-308: informal or redundant phrasing.**
- "A plan, not a promise" is informal.
- "The variant is measured, not assumed" repeats the sentence before it.
- The GEMM shape "1024 x 256 x 256" does not say which number is M, N or K.

**N17. Undefined terms.**
- "DI cluster" (line 20).
- The symbols B, T, C, NH and HS (lines 265, 304, 518). Of these, only T is given a value (128, at line 265). HS is never defined.
- "The PDF" (first at line 412) and "the brief" (line 511) are never introduced. Elsewhere the document calls the same things "the assignment" and the concepts brief.
- "Supplement" (line 139) and "bonus" (line 439) both describe the role of nsys.

**N18. Speculative or subjective wording.**
- Lines 412-413 and 426: "does not change the grade" is stated as fact but is unverified. Mark it as an assumption. Action: CALIBRATE.
- Lines 491-492: "the instructor almost certainly knows llm.c" is speculation. The integrity risk stands without it. Action: DROP.
- Line 479: "classic" and "easy to show" are subjective.
- Line 517: "best-known" and "strong report material" are subjective.
- Lines 520-521: "a lot of code" is vague.
- Line 363: "the main way this option fails" ranks failure modes without evidence.

**N19. Mixed spelling and small wording issues.**
- British spellings ("behaviour" at line 255, "favour" at line 505) appear alongside American "optimized".
- Line 354: "Decision D1 (decided by the author...)" says "decided" twice.
- Line 465: "one cuBLAS call stays one call" says the same thing twice.

---

**Files read:**
- /Users/radeshgovind/.claude/plugins/cache/egm/egm/0.2.0/agents/style.md
- /Users/radeshgovind/dev/nova-fct/parallel-computation/deliverables/cuda-gpt2-block/docs/designs/cuda-gpt2-block.md
