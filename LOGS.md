# LOGS

A session-by-session log of decisions, sources, measurements and surprises. It is the raw material for the report and for a future blog post. Each entry is dated and lists:
* **Decisions:** what was decided, and why.
* **Sources:** what was used from where, and what was adapted.
* **Measurements:** numbers, with where they came from.
* **Surprises / open questions:** what didn't match expectations.

Newest entries at the bottom.

---

## Session 1 — 2026-12-04 — planning, research, environment

**Decisions**
* Work solo (instructor authorized). Keep the GitHub repo public.
* Use the professor's starter kit (`../prof-repo/compar2627_project2`) as the specification. Where the PDF and the starter kit differ, the starter kit wins.
* Order of work: Phase 1 (naive kernels) -> Phase 3 (optimized kernels) -> Phase 2 (pipeline) -> report. Phase 2's first lever is "pick the best version of each kernel", which needs Phase 3 first. The PDF numbers them 1, 2, 3, but the order does not affect grading.
* One PR per kernel version or per pipeline change. Each PR records the goal, a code snippet with explanation, proof (test + timings), why the number is what it is, oral-exam questions, and a report paragraph (template in `docs/ROADMAP.md` section 7).
* Prior work, especially llm.c, is used openly: understand the core idea, write our own code, and record source / what was taken / what was changed (README section 4).
* Plan to split work across sessions to keep context small. This file plus the docs carry the state between sessions.

**Sources**
* Read all 11 lectures (summaries via subagents). The most relevant are Lec 08 (CUDA basics), Lec 09 (execution and memory model), Lec 10-12 (optimization: streams, coalescing, shared-memory tiling, warp shuffles, CUDA Graphs), the Optimization Example (Harris reduction, which is the report template), and Lec 07 (speedup and Amdahl vocabulary). Lec 04 and Lec 06 are not relevant.
* Prior-art research (4 parallel agents), in `docs/research/prior-art.md`. Key finding: the starter kit mirrors llm.c `dev/cuda/`. llm.c's tiled attention v2 was ~3x slower than naive v1, which is worth reproducing and explaining on the L4.

**Measurements** (tools/probe, node alakazam-06, single runs)
* The GPU is an NVIDIA L4, sm_89, 58 SMs, 48 MiB L2, 300 GB/s theoretical.
* Copy, 1 GiB: ~232 GB/s (DRAM, 77% of theoretical).
* Copy, 4 MiB repeated: ~1250-1450 GB/s (L2-resident).
* Empty kernel launch: ~1.4-3 us.

**Surprises / open questions**
* The starter-kit README says to use nvprof, but nvprof refuses compute capability 8.0+ ("not supported on devices with compute capability 8.0 and higher").
* `ncu` 2022.3 is installed but fails with ERR_NVGPUCTRPERM (counters are restricted to admins). Ask the cluster admins or the professor whether profiling permission can be enabled on alakazam nodes.
* `nsys` 2022.4.2.1 crashes: "No GPU associated to the given UUID". Try a newer Nsight Systems CLI installed in `~/opt`, or the professor's remote-GUI route.
* All tensors fit in L2, so warm timings measure L2, not DRAM. The report must show warm vs cold.
* First probe-job attempt failed: `\x27` inside single quotes is not interpreted by the shell. Fix: put the `oarsub -p "cluster='alakazam'"` command in a script file.

### Session 1 (cont.) — Goldfish review round 1

* Ran `/egm:egm-brainstorm` Step 2: 7 fresh-context reviewers. Result: 4 blockers, 18 major, 10 nits, 3 contradictions (`brainstorm_review_report.md`). Summary and decisions are in `concepts_brief.md`.
* Verified by hand: `test/gelu_forward_test.cu` calls `check_tensor` but never asserts its result, so the GELU test cannot fail. `check_tensor` also passes NaN output (`d > maxdiff` is false for NaN). These are starter-kit test bugs, to fix in a "harness hardening" PR and report to the professor.

* Decisions accepted by the student:
  * `block_forward` gets a 3rd argument (pipeline variant);
  * QKV copies are removed via 3 sliced cuBLAS calls;
  * minimal, logged starter-kit edits.
* Drafted the email to the professor in PT-PT (`docs/email-professor-2026-12-04.md`). Not sent yet; the student sends it.
* Next session: `/egm:egm-draft concepts_brief.md`.
* Email shortened on student feedback: profiling only. The other points are the student's own decisions and go in the report.

### Professor's reply (2026-12-04)

> "essa máquina não está no ambiente de produção, logo não tem o software todo. Pode usar nsys profile ou recorrer a cudaEvents no programa"

* Reading: alakazam-06 is not a "production" node, so it is missing software. Use `nsys profile` or cudaEvents.
* No counter access (ncu) is offered, so per-kernel hardware metrics are off the table. Measurement = cudaEvents + GB/s, plus nsys timelines if a node with working nsys is found.
* nsys test across alakazam-01..08 (2026-12-04): only alakazam-06 was free. The others are busy with long jobs, and the earliest free slot was 2026-12-05. On alakazam-06, nsys 2022.4.2.1 crashes ("No GPU associated to the given UUID") even with minimal flags (`--trace=cuda --sample=none --cpuctxsw=none`). No report file is produced.

### Session 1 wrap-up (2026-12-04)

* Email to the professor: shortened at the student's request to the profiling issue only. The fallback is described as "velocidade de acesso à memória (GB/s)" instead of "largura de banda efetiva" (effective bandwidth = bytes read + written / kernel time), which is plainer. Sent by the student.
* Repo: lecture slides and the assignment PDF are committed (the student's choice: keep all material in one place). The professor email is excluded via `.gitignore` (private correspondence).
* GitHub rejected the first push (GH007: private email in the commit). Fix: set this repo's `user.email` to the GitHub noreply address (`<id>+<login>@users.noreply.github.com`), which the initial commit already used, then amend and push. The global git config was not changed.
* PR #1 "Planning: roadmap, research and L4 environment" opened and merged by the student: https://github.com/radeshgovind-2005/cuda-gpt2-block/pull/1
* Working preferences captured this session: short macro answers; details in files; short, direct emails to the professor about blockers only; open attribution of llm.c with "what was taken / what was changed".
* Next session: `/egm:egm-draft concepts_brief.md` -> `docs/designs/cuda-gpt2-block.md`, then `/egm:egm-review`, then PR 0 (import the starter kit and add the cluster scripts).

## Session 2 — 2026-12-04 — design doc (`/egm:egm-draft`)

**Decisions**
* Design doc written: [`docs/designs/cuda-gpt2-block.md`](docs/designs/cuda-gpt2-block.md). It is now the build plan; `docs/ROADMAP.md` points to it and keeps only the course rules and the lecture map.
* **D1: timing code lives in a separate program, `bench/bench_kernels.cu`** (not in the starter-kit tests, not scripts only). It uses the tests' sizes and seed and refuses to time an output that fails `check_tensor`, so its inputs cannot drift from the tests'.
* PR plan: 0 (import kit, scripts, ceilings, try newer nsys), 0.5 (harness hardening), 0.6 (`project_ext.h`, `_stream` launchers, bench), 1-4 (Phase 1), 5-8 (Phase 3), 9-13 (Phase 2 variants 1-5), 14 (report). Only LayerNorm v3 and softmax v3 are marked "drop if late".
* `block_forward [version] [gpu|cpu] [pipeline-variant]`: variants are cumulative (each = previous + one change) and fix their own per-op versions; variant 0 = the kit's behaviour.
* Sliced QKV (3 cuBLAS calls) is measured, not assumed; fallback = attention reading the packed buffer (variant 2b).
* PR 0 tries a newer nsys in `~/opt` (as the brief said). Supplement if it works, never a dependency. No request to the admins.
* Starter-kit test holes are **not** emailed to the professor (emails = blockers only); they go in the PR and the report's extra page.

**Sources**
* Starter kit `README.md`, `include/project.h`, `include/linear_forward.h`, `src/assemble/block_forward.cu`, `CMakeLists.txt`, tests (read-only).
* Found while drafting: the kit's README lists `test/` and `block_forward.cu` as editable, so hardening and the third argument need no permission; only `CMakeLists.txt` edits are outside the list. `linear_forward_cublas` has no bias, so slicing `qkv_w` by `d_W + i*C*C` is enough. The kit's `CMakeLists.txt` hard-codes `bin/`, so separate check/timing builds must copy `bin/` rather than override the output folder.

**Open**
* Deadline and report template still unknown.
* Course slides and the assignment PDF are in a public repo: check the course policy before submitting the commit ID.
* Next: `/egm:egm-review docs/designs/cuda-gpt2-block.md` (fresh-context review), then PR 0.

### Session 2 (cont.) — 2026-12-04 — design review (`/egm:egm-review`)

**Decisions**
* Ran the full interactive review (Stages 5-9). Reports: `zoom_out_report.md`, `comprehension_report.md`, `critic_report.md`, `intermediate_zoom_out_report.md` and `implementation_readiness_report.md`. Result: the design is sound, but 3 blockers and many gaps in the details.
* Fixed in the design doc:
  * **Safety net.** New `include/check_ext.h` with one check, used by the tests, the bench and `block_forward`: NaN-fill, sync, count non-finite values, then `check_tensor`.
  * **Dropped the post-loop `cudaGetLastError()`.** It can never fire, because the kit's launchers already clear the error.
  * **Phase 2 simplified.** An explicit variant table with a base for each variant, and a rule for "faster" (the median must be below the other's minimum). The 2b packed-attention fallback is dropped. Variant 4 always uses the sliced QKV calls, with one cuBLAS handle per stream.
  * **Attention v2 tile sweep** limited to 16 and 32 (tile 64 needs 64 KB of shared memory).
  * **Cosmetic fixes:** links, a dimensions table, and definitions of "the PDF" and "the brief".
* This supersedes two Session 2 entries above. "Cumulative, each = previous + one change" is now "each variant names its base". The variant 2b fallback is dropped.
* Correction to D1 above: the bench gate catches broken code, not inputs that drift from the tests (the sizes are copied). The bench now prints its sizes on each run.

**Sources**
* Verified in the starter kit by hand:
  * `block_forward.cu:301` uses a bare `check_tensor` (passes NaN).
  * `include/project.h:17`: `CUDA_CHECK(call)` is `(call)` without `-DCHECK`.
  * Every launcher ends with `CUDA_CHECK(cudaGetLastError())`.
  * `block_forward.cu:193` creates the cuBLAS handle and passes it in, so `cublasSetStream` is reachable.
  * Problem sizes: B=8, T=128, C=256, NH=4, HS=64, MAX_T=256.

**Open**
* Later the same session: Phase 1 now comes before PR 0.6 (graded work first), the doc lists 5 droppable extras, and the bench times the CPU reference (`mode = cpu`) for the per-kernel table.
* Left for PR 0: the cluster scripts are underspecified (`submit.sh` working directory and quoting, CSVs never copied back, rsync `--delete` wipes build trees), and the `-DCMAKE_CUDA_ARCHITECTURES=89` fallback may be ineffective (unconfirmed).

## Session 3 — 2026-12-04 — PR 0 (import kit, cluster scripts)

**Decisions**
* The starter kit is merged with its history (`git merge upstream/main --allow-unrelated-histories`). Our `README.md` is kept, and the kit's README moved to `docs/starter-kit-README.md`. Google Test is the kit's submodule, checked out on the laptop and synced to the node, because the node has no `.git`.
* Cluster scripts: `submit.sh` queues a job and returns, and `fetch.sh` copies the results back later. The review's 3 script bugs are fixed: oarsub runs inside `scripts/oar.sh` (no quotes over ssh), the job runs from the repo folder, and `results/` plus the build trees survive `rsync --delete`.
* `-DCMAKE_CUDA_ARCHITECTURES=89` is dropped from `build.sh`. The kit's CMake sets it as a normal variable, so the flag would have no effect, and auto-detection runs on the GPU node anyway.
* Deferred: `measure.sh` moves to PR 4, where the Phase 1 gate first needs it. `try_nsys.sh` is cut (first item on the drop-if-late list).

**Surprises / open questions**
* The cluster accepts only whole-node jobs (`'core' resource is not allowed`). All 8 alakazam nodes are held by other users' long jobs (walltimes of 100-1300 h), so a 20-minute job can wait about a day. This is a real schedule risk for every PR that needs the GPU.
* Proof job 47702 (`all`, sha 1569729) is queued. Run `scripts/fetch.sh` once it ends.
* Decision: no email about GPU access yet. Wait for job 47702. If the next job also waits about a day, send a short email asking for a course queue or a reserved node.

### Session 3 (cont.) — 2026-12-05 — PR 0 proof

**Results** (job 47702, `alakazam-06`, sha 1569729; it started at 10:48, not at the predicted 18:06)
* Both build trees (`bin-check/`, `bin-time/`) built. Full output: [`docs/env/pr0-job-47702.txt`](docs/env/pr0-job-47702.txt).
* Stub tests: attention, LayerNorm, residual and softmax FAIL, as expected. GELU prints FAIL but gtest reports PASS (the known kit hole; fixed in PR 0.5).
* `block_forward 1 gpu`: FAIL (stubs), 0.18 ms. `block_forward 1 cpu`: 601 ms.
* Ceilings, median of 11 ([`results/ceilings.csv`](results/ceilings.csv)): DRAM copy 232.0 GB/s, L2 copy 1457 GB/s, launch 1.42 us, 96 MB L2 flush 0.42 ms. Spreads are under 1% except L2 max (+3%).

**Decisions**
* README updated: measured baselines with spread, the scripts workflow (section 3.3), the real layout.
* Queue wait: submitted 2026-12-04 20:55, started 10:48 (about 14 h), ran 1.5 min. Still no email; send one if waits like this block a PR.

## Session 4 — 2026-12-05 — PR 0.5 (harness hardening)

**Decisions**
* New `include/check_ext.h` (NaN fill, non-finite count, sync check), used by all 5 tests and `block_forward`. GELU test now has its missing `EXPECT_TRUE`.
* `scripts/negatives.sh` (job mode `neg`, also in `all`) breaks GELU in a temp copy on the node, so broken kernels never touch the repo. This replaces the design's "local-only stubs" with something re-runnable.
* The "broken `block_forward` timed path" negative is deferred to PR 4: with stub kernels the block fails anyway, so it proves nothing yet.

**Results** (job 47714, alakazam-06, sha 51f6584, [output](docs/env/pr0.5-job-47714.txt); queued and ran within a minute)
* Correct GELU: PASS. Empty, NaN, zeros, 2048-thread launch (both builds): all FAIL. 0 mismatches.
* Surprise that confirms the NaN hole: on all-NaN output the kit's `check_tensor` prints "PASS (max abs diff = 0)". Only the new non-finite count fails it.
* `block_forward`: FAIL via "262144 non-finite values", so the post-warm-up NaN fill works.

## Session 4 (cont.) — 2026-12-05 — PR 1 (GELU v1, residual v1)

* Both kernels: one thread per element, block 256, bounds guard. GELU copies the CPU reference's tanh formula and constants. Written from the CUDA basics (index = blockIdx * blockDim + threadIdx); nothing taken from llm.c.
* Job 47715 ([output](docs/env/pr1-job-47715.txt)): GELU PASS (max diff 2.4e-7), residual PASS (max diff 0). The other 3 still FAIL (stubs).
* Test timings (bin-check, warm L2, average of 100): GELU 7.1 us, residual 6.5 us. Not report numbers: the bench (PR 0.6) re-measures them with median/min/max.

## Session 4 (cont.) — 2026-12-05 — PR 2 (LayerNorm v1)

* One thread per row, same three passes and order as the CPU reference (mean, two-pass variance, normalize). Block 128 as the kit ships (the design said 256; kept the kit's value, Phase 3 sweeps sizes).
* Job 47716 ([output](docs/env/pr2-job-47716.txt)): PASS, max diff 7.2e-7. Time 79.8 us (test average, warm L2): ~11x slower than GELU on a quarter of the data. Expected reasons: only 1024 threads on a GPU that holds ~89k, and uncoalesced loads (a warp touches 32 rows). This is v2's target.

## Session 4 (cont.) — 2026-12-05 — PR 3 (softmax v1)

* One thread per row (4096 rows of 128), same three passes as the CPU reference (max, exp + sum, divide). Uses `fmaxf`/`expf`.
* Job 47717 ([output](docs/env/pr3-job-47717.txt)): PASS, max diff 1.5e-8. Time 90.6 us (test average, warm L2). Same weak points as LayerNorm v1 (uncoalesced row reads, few threads), and it reads the row twice and writes it twice.
* Note for the report: the pipeline never calls softmax (attention does its own), so softmax appears only in the per-kernel table.

## Session 4 (cont.) — 2026-12-05 — PR 4 (attention v1, Phase 1 gate)

* Attention v1: one thread per (b, h, t) query row, `scores[MAX_T]` per thread, same loops as the CPU reference. ptxas: 40 registers, **1024-byte stack frame** (scores[] is in local memory, as the design predicted), no spills.
* **Phase 1 gate passed** (job 47718, alakazam-05, [output](docs/env/pr4-job-47718.txt)): all 5 V1 tests PASS in bin-check; `block_forward 1 gpu` PASS (max diff 8.1e-6, tol 2e-2).
* `results/pipeline.csv` (K=11, separate processes): GPU 0.8495 ms (min 0.8489, max 0.8500); CPU 596.2 ms (min 594.1, max 599.5). Speedup ~700x. Attention is ~0.49 ms of the 0.85 ms pass (test timing), so it is the main Phase 3 target.
* New: `scripts/measure.sh` (pipeline part; kernel part waits for the bench in PR 0.6), job modes `measure` and `ptxas`.
* The block_forward negative (skip the last residual on timed passes) now runs in `negatives.sh`. **Surprise:** the first try "passed" because `sed` read the `*` in "ROWS * C" as a regex, so the line was never changed. Fixed with a plain-text awk replace plus a grep that fails if the edit did not apply. Re-run (job 47719, [output](docs/env/pr4-job-47719-neg.txt)): FAIL with "262144 non-finite values", 0 mismatches. That job's sha shows "-dirty" only because `results/pipeline.csv` was not committed yet.

## Session 4 (cont.) — 2026-12-05 — PR 0.6 (stream launchers, bench)

* `include/project_ext.h`: `*_forward_stream` (launcher + stream) and `*_kernel_info` (kernel, block, smem) for all 5 ops. The required launchers call the stream form with stream 0; unknown versions exit with an error.
* `bench/bench_kernels.cu`: same sizes, seed and input ranges as the tests; gate = the tests' check; then cpu / warm (R=100) / cold (96 MB scratch write first) with K=11. Prints theoretical occupancy. CMake target `bench_kernels` (EXCLUDE_FROM_ALL) and an optional `-DPTXAS_VERBOSE=ON`.
* `scripts/sass.sh` + job mode `sass`; `measure.sh` now also writes `results/kernels.csv`.
* **Calibration** (job 47722): the bench's copy kernel gives 230.2 GB/s cold (ceilings: 232.0) and 1511 GB/s warm (ceilings: 1457, max 1503). DRAM agrees within 1%; the L2 number is ~3.5% higher, likely because the bench times 1000 launches per sample vs the probe's method. Good enough to trust the arithmetic; noted for the report.
* **Surprises**
  * The kit's `check_tensor` prints to stdout, which put a "[gelu] PASS" line into the CSV. Fixed by sending it to stderr during the gate (job 47720 had it; rerun 47722 is clean).
  * The sass check first showed 0 for every pattern, which could have meant "awk never found the kernel". Added `LDG.E` as a positive control: GELU 1, residual 2, LayerNorm 145, softmax 40, attention 93 loads (job 47721), so the tool works and v1 really has no float4 loads or shuffles.
  * Cold GELU (264 GB/s) and residual (251 GB/s) are above the 232 GB/s DRAM ceiling. Likely reason: the output writes land in L2 and reach DRAM after the timer stops. The report must say "cold" is an upper bound for write-heavy small kernels.
  * Warm residual (1926 GB/s) is above the warm copy (1511 GB/s): 2 reads per write vs copy's 1:1. Not investigated further.
  * The `-dirty` sha on job 47722: uncommitted results files at sync time; code was at ac4538b.

## Session 4 (cont.) — 2026-12-05 — PR 5 (GELU v2, residual v2)

* v2 for both: float4 loads/stores, grid-stride loop (grid = SMs x resident blocks, capped by the work), scalar tail for N % 4, alignment assert in -DCHECK builds. Standard CUDA technique (NVIDIA "CUDA Pro Tip: Increase Performance with Vectorized Memory Access" and "grid-stride loops"); written from the idea, not copied.
* Job 47724 ([output](docs/env/pr5-job-47724.txt)): V1 and V2 PASS for both. SASS: v2 kernels use LDG.E.128 / STG.E.128, v1 do not.
* Bench (warm, median [min,max]): GELU v1 7.1 us [7.1, 7.3] -> v2 6.0 us [6.0, 6.2]: **faster** (v2 median < v1 min). Residual v1 6.5 us [6.5, 6.7] -> v2 6.9 us [6.9, 7.1]: **slower**, a negative result. Cold: GELU 31.7 -> 29.7 us, residual 50.2 -> 51.2 us.
* Why (hypotheses, not measured: no counters): GELU does real math (tanhf), so fewer load instructions and fewer threads with more work each help. Residual is pure memory traffic already at L2 speed; v2's 348 blocks give fewer independent loads in flight than v1's 4096 blocks, and the extra registers (34 vs 12) do not buy anything. Matches the design's prediction: "small or no gain warm".
* The test's N = 2^20 is a multiple of 4, so the tail loop is never run by the tests. Known gap.
* Fix: `negatives.sh` now runs only the V1 test, because its broken GELU file has no v2 (job 47725: 0 mismatches).

## Session 4 (cont.) — 2026-12-05 — PR 6 (LayerNorm v2, v3)

* v2: one warp per row, 8 values per lane kept in registers, mean and variance by `__shfl_xor_sync` butterfly (two-pass). v3: one block per row (256 threads, one value each), warp shuffles + 8 partial sums in shared memory, two `__syncthreads` per reduction. Sources: the standard warp-reduction pattern (NVIDIA blog "Faster Parallel Reductions on Kepler"; llm.c `layernorm_forward` kernels use the same warp-per-row idea). Written from the idea.
* Job 47729 ([output](docs/env/pr6-job-47729.txt)): V1, V2, V3 PASS (max diff 7e-7, 1.2e-6, 1.4e-6). SASS: v1 0 SHFL, v2 and v3 10 SHFL each (2 reductions x 5 steps).
* Bench, median [min, max]:
  * warm: v1 79.9 us -> **v2 3.8 us [3.8, 3.9]** (21x) ; v3 5.8 us [5.8, 5.8]
  * cold: v1 89.1 us -> v2 16.4 us [16.4, 17.4] ; **v3 13.3 us [12.3, 14.3]**
* So: **v2 wins warm, v3 wins cold.** Hypothesis (no counters): v2 launches only 1024/8 = 128 blocks, while the GPU has 58 SMs x 6 = 348 block slots, so ~2/3 of the GPU is idle; that matters most when waiting on DRAM. v3 launches 1024 blocks (all slots full, many more loads in flight) but pays two block barriers per reduction, which dominate when the data is already in L2.
* Choice for the pipeline (Phase 2 variant 1): the pipeline runs warm (data from the previous op is in L2), so v2. Possible v4 idea (not planned): warp per row with smaller blocks (e.g. 64 threads = 2 rows) to fill all SMs.

## Session 4 (cont.) — 2026-12-05 — PR 7 (softmax v2, v3)

* v2: one warp per row (4 values per lane at C = 128), row in registers, warp-shuffle max and sum. v3: online softmax (Milakov & Gimelshein 2018, "Online normalizer calculation for softmax"): one reduce pass with running (max, sum), warp merge of (m, s) pairs, then a write pass that re-reads the input. Written from the paper's idea.
* Job 47730 ([output](docs/env/pr7-job-47730.txt)): V1, V2, V3 PASS (max diff 1.5e-8, 4.1e-8, 3.7e-8). SASS: v2 and v3 10 SHFL each.
* Bench, median [min, max]:
  * warm: v1 91.1 us -> **v2 4.1 us [4.0, 4.1]** (22x) ; v3 5.5 us [5.4, 5.5]
  * cold: v1 101.4 us -> v2 17.4 us [16.4, 18.4] ; v3 18.1 us [17.4, 19.5] (not different from v2 by the min/median rule)
* v2 cold = 241 GB/s, about the DRAM ceiling (232; the write-in-L2 caveat from PR 0.6 applies). So softmax v2 is memory-bound and close to the limit.
* Why online (v3) loses here: its advantage is one fewer read pass when the row does **not** fit in registers. At C = 128 the row fits (4 floats per lane), so v2 already reads once. v3 reads twice and does ~3 expf per value (rescale + term + final) instead of 1. Expected; it would matter for long rows or inside a fused attention kernel (the FlashAttention idea).

## Session 4 (cont.) — 2026-12-05 — PR 8 (attention v2/v3, Phase 3 gate)

* v2/v3: one block per (query tile, head, batch); 4 threads per query row, each owning 16 interleaved head dims (part + 4s, to avoid bank conflicts); K and V tiles in shared memory, scores in shared memory (rows padded to T + 1), key tiles past the diagonal skipped. Dynamic shared memory: 32.9 KB at tile 32, 16.4 KB at tile 16 (formula `4*(2*TILE*64 + TILE*(T+1))`). v2 = tile 32, v3 = tile 16. Sources: the standard shared-memory tiling idea (CUDA C Programming Guide, matrix-multiply example) applied to Q·Kᵀ and P·V; written from that idea.
* Job 47731 ([output](docs/env/pr8-job-47731.txt)): V1, V2, V3 PASS (max diff 1.8e-7). SASS: v1 has 13 LDL (local memory = scores[]), 0 LDS; tiled kernels have 0 LDL, 100 LDS, 8 SHFL. ptxas: no stack frame for the tiled kernels.
* Bench, median [min, max]:
  * warm: v1 493.4 us -> **v2 (tile 32) 66.3 us [66.2, 66.4]** (7.4x) ; v3 (tile 16) 70.6 us [70.5, 70.7]
  * cold: v1 690.2 us -> **v2 91.1 us [84.0, 92.2]** ; v3 98.3 us [97.3, 99.3]
  * Tile 32 is faster than tile 16 by the min/median rule, so **v2 is the choice**.
* Why (hypotheses): K/V traffic drops ~32x (each tile loaded once per block, reused by 32 queries); scores move from local memory (LDL) to shared memory; causal tile skipping removes ~3/8 of the tiles. Limits now: occupancy is only 25% (3 blocks/SM, shared memory bound: 3 x 32.9 KB ≈ 99 KB of 100 KB) and the grid is small (T/32 x NH x B = 128 blocks for 58 SMs), with load imbalance (the last query tile does 4 key tiles, the first does 1).
* llm.c comparison: the design noted llm.c's dev/cuda attention found tiling not paying off; I did not re-check that claim in this PR. On the L4 at T = 128 tiling wins 7.4x. To verify before the report.
* **Phase 3 gate passed**: every V2+ test passes; `results/kernels.csv` has cpu / v1 / v2+ warm and cold for all five ops.

## Session 5 — 2026-12-06 — PR 9 (Phase 2 starts: variant table, variant 1)

* `block_forward` takes an optional third argument `pipeline-variant`; a `VARIANTS` table holds each row's base and per-op versions. Variant 0 = the kit's pipeline. The two-argument form prints exactly the kit's line.
* Variant 1 = best version per op from `results/kernels.csv` (warm median): LayerNorm v2 (3.8 us), attention v2 (66.3 us), residual **v1** (6.5 us; v2 was slower), GELU v2 (6.0 us). Caveat: the pipeline's residual is 262,144 elements, 4x smaller than the bench's, so the choice was measured at a different size.
* Job 47732 ([output](docs/env/pr9-job-47732.txt)): all variants PASS at 2e-2. `block_forward 2 gpu` (two arguments) still PASSes with the kit's output line. Negatives: 0 mismatches (the block case's anchor line was updated for the new code).
* `results/pipeline.csv` (K=11): variant 0 = 0.8505 ms [0.8497, 0.8511]; **variant 1 = 0.2686 ms [0.2682, 0.2691]**, 3.2x faster. CPU 601.7 ms -> GPU speedup now ~2240x.

## Session 5 (cont.) — 2026-12-06 — PR 10 (variant 2: sliced QKV)

* Variant 2 = variant 1 + QKV as three cuBLAS GEMMs on row slices of `qkv_w` (`d.qkv_w + i*C*C`), writing Q, K, V straight into their buffers; no `qkv` buffer and no `cudaMemcpy2D`.
* Job 47738 (alakazam-08, GPU 0: NVIDIA L4; [output](docs/env/pr10-job-47738.txt)): PASS (max diff 8.6e-6).
* pipeline.csv (K=11): variant 1 = 0.2665 ms [0.2659, 0.2669]; **variant 2 = 0.2779 ms [0.2769, 0.2784]: slower by ~11 us** (negative result, kept).
* Why (hypothesis): one [1024 x 768] GEMM becomes three [1024 x 256] GEMMs. Each is a small problem that fills the GPU less well, and there are 2 more launches. The three copies it removes are only 1 MB each and run from L2, so they cost less than that. 
* Per the design rule: variant 3 now takes **variant 1** as its base. Variant 4 (streams) still uses the sliced calls, because running Q, K, V on three streams needs them.
* First job on alakazam-08 (all earlier Phase 2/3 jobs ran on -05/-06). Same GPU model; variant 0 and 1 times match the earlier node within 1%.

## Session 5 (cont.) — 2026-12-06 — sources checked for PRs 8 and 10

Read from the llm.c source on GitHub (master), 2026-12-06:
* **QKV (PR 10):** `train_gpt2.cu` does QKV as **one** matmul with 3*C outputs: `matmul_forward_cublaslt(..., l_qkvw, l_qkvb, B, T, C, 3*C, ...)`, and the q/k/v split happens inside `attention_forward`. So llm.c keeps the single GEMM too, which matches our result that three sliced GEMMs are slower. It is a design choice there, **not** a published measurement of the sliced alternative. No NVIDIA blog source checked for this.
* **Tiled attention (PR 8, the open gap):** `dev/cuda/attention_forward.cu` header says: "sadly, this flash attention version seems about 3X slower than the naive version" (its v2), and its v3 (cuBLAS-based) is "~20X faster than (1)". Their slow version is a flash-attention-style kernel, not the same as our shared-memory tiling, and no hardware is given. On the L4 at T = 128 our tiled v2 is 7.4x faster than our naive v1. The report states both and says they are different kernels.

## Session 5 (cont.) — 2026-12-06 — PR 11 (variant 3: fused residual + LayerNorm)

* New kernel `fused_resid_ln_kernel` (`src/project/residual_layernorm_forward.cu`, declared in `project_ext.h`): LayerNorm v2's layout (one warp per row, 8 values per lane in registers, shuffle reductions) with the residual add in front. It writes both `resid1` (still needed by the last residual) and `ln2_out`. Memory passes over the [1024 x 256] tensor drop from 5 to 4 and launches from 2 to 1. Idea: map fusion (Lecture 03, slide 14); llm.c has a fused residual + LayerNorm kernel too (`fused_residual_forward` in `dev/cuda`), not read for this PR, so not checked against ours.
* Kernel name chosen so `scripts/sass.sh`'s substring match for `layernorm_forward_kernelP` does not also count it.
* New test `residual_layernorm_forward_test` (kit layout + PR 0.5 hardening, both outputs NaN-filled and checked). Variant 3's base is **1**, not 2 (PR 10: 2 was slower).
* Job 47740 (alakazam-08, [output](docs/env/pr11-job-47740.txt)): every test PASS; fused test resid max diff 0, LN max diff 1.4e-6; `block_forward 1 gpu 3` PASS (max diff 9.1e-6). Negatives as expected. SASS: 32 LDG.E, 10 SHFL, 0 LDL; ptxas 26 registers, no spills.
* pipeline.csv (K=11): variant 1 = 0.2674 ms [0.2671, 0.2678]; **variant 3 = 0.2651 ms [0.2644, 0.2655]**: faster by the min/median rule (median below variant 1's min), ~2.3 us or ~0.9%.
* Why so small: the two fused kernels were ~4 + ~4 us of a 267 us pass, both from L2. The fused kernel takes 4.6 us in its test (100 launches), so the saving is about one launch plus one 1 MB L2 read. Attention (~66 us) and the GEMMs dominate, so fusion of small ops cannot move the total much (Amdahl).
* Gap: no bench row (warm/cold) for the fused kernel; its only kernel timing is the test's average. The other fusion candidate (GELU into the FFN1 GEMM epilogue) needs cuBLASLt and was not tried.

## Session 6 — 2026-12-07 — PR 12 (variant 4: Q, K, V GEMMs on three streams)

* Sources first: the cuda-researcher agent checked the CUDA Programming Guide 11.8 (concurrent kernels, implicit sync of the NULL stream), the cuBLAS docs ("Parallelism with Streams", `cublasSetStream` resets the workspace), the Runtime API (`cudaEventDisableTiming`), the NVIDIA strided-batched blog and GOLDYLOC. Lecture 10-12 slides 20 and 28-29 read by me (Ghostscript text export on the cluster; `pdftoppm` is not installed locally). All in `docs/research/prior-art.md`, "Streams (PR 12)".
* Variant 4 = variant 3 + sliced QKV + three non-blocking streams. Base 3 did not slice, so slicing and streams switch on together (design rule, row 4). Fork after LN1 with an event, Q on s0, K on s1, V on s2, each with its own cuBLAS handle; s0 waits for both before attention. All other ops moved to the `_stream` launchers on s0; for variants 0-3, s0 is stream 0, so they run as before.
* New: `fill_nan_device` (a `cudaMemset` on the legacy stream) is now followed by `cudaDeviceSynchronize`, because a non-blocking s0 does not wait for the legacy stream.
* New probe `tools/probe/qkv_streams.cu`: the QKV step alone, R = 200, K = 11 → `results/qkv.csv`.
* Job 47741 (alakazam-08, [output](docs/env/pr12-job-47741.txt)): everything PASS, but two harness bugs, both mine: the probe did not compile (the `CK` macro's local `e` shadowed my loop variable), and the negatives' `block_skip_last_residual` case reported "anchor line not found" because its anchor named the old `residual_forward(...)` line. The guard did its job: it failed loudly instead of passing silently. Fixed both.
* Job 47744 (alakazam-05, [output](docs/env/pr12-job-47744.txt)): status 0. `block_forward 1 gpu 4` PASS (max diff 8.6e-6). Negatives: 0 mismatches.
* pipeline.csv, K = 11, median [min, max], two runs on two nodes:
  * alakazam-08: variant 3 = 0.2643 [0.2638, 0.2654]; variant 4 = 0.2654 [0.2649, 0.2658]
  * alakazam-05: variant 3 = 0.2678 [0.2675, 0.2682]; variant 4 = 0.2686 [0.2679, 0.2693]
  * **Negative result**: variant 4 is ~1 us slower than its base on both nodes (base median below variant 4's min).
* qkv.csv (alakazam-05), QKV step alone, median [min, max]: one GEMM [1024x768] 37.6 us [34.8, 38.0]; three GEMMs, one stream 60.6 us [59.4, 66.7]; three GEMMs, three streams 47.7 us [42.4, 48.5].
* Why: the streams do overlap (three GEMMs go from 60.6 to 47.7 us, -21%), so concurrency is real. But one bigger GEMM is still faster (37.6 us): cuBLAS tunes each GEMM to run alone on the whole GPU (GOLDYLOC), so three small ones fill the GPU worse than one large one. In the pipeline, streams + slicing (no copies) just about cancels one GEMM + three copies; the events add ~6 API calls per pass. The slicing loss of variant 2 (~11 us) is mostly recovered, but not beaten.
* Absolute times differ by ~1% between nodes -08 and -05; each comparison uses rows from one job on one node.
* Not tried (future work): one `cublasSgemmStridedBatched` call with batch 3 and stride 0 on the input (the NVIDIA blog's recommendation over streams).
* **cuda-reviewer on PR 12** (2026-12-07): no must-fix; ordering, cross-iteration reuse and timing judged correct. Fixed: cuBLAS create/setStream/destroy now checked (`CUBLAS_OK`, and `CB` in the probe); `resolve_variant` refuses streams without slicing (the copies run on the legacy stream); new negative case `block_skip_last_residual variant 4`; new probe config `qkv_fused_copies` measures the copy cost instead of inferring it; PR body wording (why non-blocking streams; partial overlap; inferences marked; nsys claim narrowed to "2022.4 crashed on alakazam-06").
* Job 47746 (alakazam-05, sha 9848f7f, [output](docs/env/pr12-job-47746.txt)): status 0; negatives 0 mismatches, including the new variant-4 case. pipeline.csv: variant 3 = 0.2673 [0.2667, 0.2680]; variant 4 = 0.2691 [0.2686, 0.2695] → slower by 1.8 us (third run, third "slower"). qkv.csv: fused 37.7 [34.8, 39.8]; **fused + copies 48.1 [47.4, 49.8]**; serial 59.4 [58.6, 63.4]; streams 47.4 [41.9, 47.8]. So "3 GEMMs on 3 streams ≈ 1 GEMM + 3 copies" is now measured, not inferred.
* Harness slip (PR 13, job 47745): I submitted from a git worktree, which has no googletest submodule checkout; `sync.sh --delete` then emptied `third_party/googletest` on the cluster and CMake failed. Rule: submit only from the main checkout. The next sync restored it.

## Session 6 (cont.) — 2026-12-07 — PR 13 (variant 5: CUDA Graph)

* Sources first (cuda-researcher, 2026-12-06): CUDA Programming Guide 11.8 3.2.7.6 (capture rules, cross-stream fork/join, legacy stream invalid during capture), cuBLAS 11.8 2.1.12 (capture works; give the handle a workspace with `cublasSetWorkspace`, ≥ 4 MiB), NVIDIA blogs (Gray; llama.cpp: GPU-side launch gaps, ≤ 1.2x), PyTorch blog, llm.c (mainline has no graphs; open PR #89). Lecture 10-12 slide 30 read by me. In `prior-art.md`, "CUDA Graphs (PR 13)".
* Variant 5 = variant 4's pass captured once on s0 (`cudaStreamCaptureModeGlobal`), instantiated with `cudaGraphInstantiateWithFlags`, launched once untimed, then 10 timed `cudaGraphLaunch`. The three cuBLAS handles get our own 4 MiB workspaces (after `cublasSetStream`, which resets it). Guard: graph needs streams. New printed line for every variant (three-argument form): host time to enqueue the 10 passes; `measure.sh` stores it as `block_host` rows (unit us).
* Job 47745 failed at CMake (submitted from a worktree, see PR 12 entry; [output](docs/env/pr13-job-47745-buildfail.txt)).
* Job 47747 (alakazam-05, sha c46d997, [output](docs/env/pr13-job-47747.txt)): status 0. `block_forward 1 gpu 5` PASS (max diff 8.6e-6, same as variant 4). Negatives 0 mismatches, including the new variant-5 case (graph captured from the broken second call: every replay leaves NaN, caught).
* `graph: 13 nodes; capture + instantiate 0.445 ms, first launch 0.272 ms (once, untimed)`. The pass has 11 kernel launches; what the other 2 nodes are was not checked.
* pipeline.csv, K = 11: variant 4 = 0.2688 [0.2685, 0.2692]; **variant 5 = 0.2598 [0.2591, 0.2604] → faster by 9.0 us (3.3%)**, the median far below the base's min. Best pass so far: 0.2598 ms vs kit 0.8495 ms (3.3x) and CPU 602.8 ms.
* Host enqueue per pass (median): variants 1-4 = 29.4-34.3 us; variant 5 = 5.4 us. The GPU pass is ~268 us, so even without a graph the CPU queues work ~8x faster than the GPU runs it: CPU launch cost was already hidden. So the 9 us gain is not CPU time. Hypothesis (consistent with the llama.cpp blog: "the overheads are due to GPU-side activities associated with each kernel launch"): the graph removes part of the GPU-side gap between consecutive kernels and the event fork/join; 9 us over ~11 kernel boundaries ≈ 0.8 us each. Not measured directly (no timeline).
* (Corrected after review, see below.) ~~Capture + instantiate + first launch ≈ 0.72 ms → ~80 passes~~: the first launch includes running one pass, so the one-off cost is ≈ 0.47 ms → ~50 passes.
* Not tried: graph on variant 3 (one stream, fused GEMM + copies), which may be faster still, since variant 4 was not faster than 3.
* **cuda-reviewer on PR 13** (2026-12-07): capture judged correct. Must-fix: the CSV rows of jobs 47746 and 47747 were never committed. The fetch's rsync had left the top-level CSVs stale (raw/ was copied; cause not found). Fixed: rows committed on the right branches, and `fetch.sh` now warns when a measure job's sha has no rows in `pipeline.csv`. Other fixes: variant 4 now gets the same cuBLAS workspaces as variant 5 (the A/B differed in two things); the graph prints its node types; `measure.sh` refuses to record a run that fails its check; the variant-4/5 negative cases require the "non-finite" message, not just any failure; break-even corrected (~50 passes); prior-art launch numbers corrected (1.4-1.6 µs by node; host ~1.6 µs per call vs slide 30's 5-10 µs). Citation section numbers re-checked against the 11.8 docs by the cuda-researcher: all correct; llm.c PR #89 is open and gives no graphs-only number.
* Job 47748 (alakazam-05, sha a94d90a, [output](docs/env/pr13-job-47748.txt)): status 0, negatives 0 mismatches. `graph: 13 nodes (11 kernel, 2 memset, 0 other)`: 11 kernels = our 11 launches; the 2 memsets must come from cuBLAS (the pass has no memset of ours). pipeline.csv: variant 3 = 0.2670 [0.2665, 0.2677]; variant 4 (now with workspaces) = 0.2682 [0.2677, 0.2684], still slower than 3 (fifth run); **variant 5 = 0.2588 [0.2580, 0.2593], faster than 4 by 9.4 us (3.5%)**. Workspace effect on variant 4: 0.2682 vs 0.2688 in job 47747, within run-to-run spread. Host enqueue: variant 4 28.2 us, variant 5 4.2 us.

## Session 6 (cont.) — 2026-12-07 — PR 14 (report, draft)

* Template: the PDF asks for the course's LaTeX template in `report/`; the kit repo still has no `report/` (checked 2026-12-07), so `report/report.tex` is a plain article with the same limits (4 pages + 1). Built with tectonic; pgfplots/TikZ draw the figures from `report/figures/data/*.dat`.
* `scripts/plots.py` (stdlib only) reads `results/*.csv` for ONE job (default: newest sha with every variant and kernel; refuses duplicate keys or mixed nodes) and writes the figure data, the per-version table and `numbers.tex` (248 macros). The text uses only those macros for measured numbers; hand-typed facts (sizes, SASS counts, job IDs) were checked by the cuda-reviewer. Report numbers: job 47748, sha a94d90a, alakazam-05.
* Local tooling: no pip/venv/poppler here. PDF pages and the lecture slides were rendered or text-extracted with Ghostscript on the cluster's login node (temp files removed).
* Sources: cuda-researcher re-checked every bibliography entry (prior-art section 5). The Ada whitepaper's L4 appendix could not be read, so the report cites the L4 product page plus our probe instead.
* report-newcomer, two passes. Pass 1: undefined terms (kit, QKV, heads, occupancy, map fusion), "almost all" overclaim, missing job IDs, unreadable figures → rewrite. Pass 2: no yardstick (added: the GEMMs' FLOPs at peak = 53 us floor; pass = 4.9x), the GELU text contradicting Fig 2, rule only defined "faster", lineage hard to follow (caption tree), truncated bar axis (now points), duplicate References heading.
* cuda-reviewer on the numbers, two passes. All arithmetic correct. Conclusions fixed: (1) by our rule the QKV probe has three streams about as fast as (a hair faster than) one GEMM + copies, yet variant 4 loses in the pipeline, so the loss is likely outside the GEMMs; PR 12's body said "tie" and was corrected. (2) Shared memory cannot limit attention v2 here: 128 blocks < 174 slots; v2 and v3 both run 512 warps of 2784 slots. (3) The residual v2 "fewer blocks" reason was wrong (and the bench size is 4x the pipeline's): now "unexplained". (4) Probe numbers marked as stand-ins. (5) Graph gaps: the longest chain is 9 kernels, 8 gaps (~1.2 us each). (6) Kernel verdicts are now macros from the same rule as the pipeline.
* **Layout pass** (2026-12-07, on request; content, numbers and claims unchanged): short paragraphs, a subsection or `\paragraph` per idea, facts/steps/findings as one-line lists, more white space, a highlighted "Key takeaway" line under each figure (text taken from the existing captions), figures pinned with `[H]` so each stays next to its takeaway, Table 1 moved next to Figure 2. Page limit ignored for now: **5 → 10 pages** (9 + 1 references/comments). Check: the set of numbers and macros in the body is identical before/after (only minipage widths changed). report-newcomer, one readability-only pass: applied heading splits (yardstick, probe, attention), list splits, takeaway placement, an "Attribution" heading. Not applied, because they would change content: pairing each test hole with its fix, shortening Figure 3's caption, relabelling the kit as "variant 0".
* **Zero-background rewrite** (2026-12-07, on request; every number, result and claim kept): new section 1 "The 2-minute background" (GPU, kernel, GPT-2/transformer block, why memory beats math here, what "faster" means); a one-line *Problem:* at the start of each section; every term explained on first use, plus a glossary; everyday pictures that lead to each fix before it is named (coalescing, shuffles, float4, shared-memory tiles, occupancy, fusion, streams, graphs). New TikZ figures in `report/figures.tex`: the block (our kernels vs cuBLAS, skip connections, the two steps variant 3 fuses; op order checked against `gpu_forward`), a warp shuffle reduction (8 lanes), and a streams sketch (marked "not measured"). Figure labels: "memory ceiling" → "reference rate", "sliced QKV" → "three QKV GEMMs". 10 → 15 pages.
* report-newcomer told "you know nothing about GPUs or machine learning", three passes; its third 5-line summary matched the results (wins and the six losses). Fixes worth noting: Learning 3 said *all* losses came from launches, hand-overs or an empty GPU, which contradicted "What did not work" (barriers, extra math, one unexplained); it now says "the losses we could explain ... or extra steps that saved no memory traffic". Variant 2's cost now also gives the fair comparison (one GEMM + copies, 49.0 µs). The variant 5 problem line no longer implies the gain is CPU time. Derived counts are now shown: 18 calls = 11 launches + 7 event calls; 11 launches = 10 steps − 1 fused + 2 extra QKV GEMMs; 48 warp slots = 1536 / 32; LayerNorm v2 128 blocks × 8 warps vs v3 1024 × 8.
* **Final report** (2026-12-11): `report/report.tex` is now the 4 + 1 page report on the course template (`acmart`, `sigconf`, with `acm.bst` and a new `refs.bib`), rewritten outside this repo and approved by the author. Numbers still come from `report/figures/numbers.tex` (job 47748, sha a94d90a). The long draft's `report/figures.tex` is removed; it is in git history. Build: `cd report && tectonic report.tex`. LaTeX build files are now in `.gitignore`.
* Repo tidy: the design-stage review reports and `concepts_brief.md` moved from the top level to `docs/reviews/`; links in the design doc updated. Mentions of them in older LOGS entries are left as written.
