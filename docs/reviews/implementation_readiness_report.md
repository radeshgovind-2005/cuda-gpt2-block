# Stage 9: Implementation Readiness Test (round 1)

Target: `docs/designs/cuda-gpt2-block.md`. Scope: DetailedRange, lines 573-1051.

Reviewers:
- egm-implementation-readiness (implementation-readiness-standard): completed
- egm-codebase-details (implementation-readiness-standard, checked against the kit at `../prof-repo/compar2627_project2`): completed
- egm-style (no standard): completed

GoldfishContext: none.

**Verdict: not ready for implementation.** There are 2 distinct Blockers and about 15 distinct Majors after deduplication.

## Orchestrator check against the starter kit

**codebase-1-B1 is confirmed.**
- `include/project.h:17` defines `#define CUDA_CHECK(call) (call)` when `CHECK` is not set.
- Every kit launcher ends with `CUDA_CHECK(cudaGetLastError());`, for example `src/project/gelu_forward.cu:24` and `attention_forward.cu:42`.
- So in a timing build, the launcher itself reads and clears a launch-configuration error. The `cudaGetLastError()` that PR 0.5 adds after the timed loop then always sees `cudaSuccess`.
- The 2048-threads negative run still FAILs, but only because the output stays NaN, not because the error check caught anything.

This matters together with Stage 7's design-1-B1. In `block_forward`, a skipped launch leaves the NaN-filled output untouched, and bare `check_tensor` passes NaN. So in a `block_forward` timing build, neither mechanism catches a failed launch. Stage 8's U1 fix (one shared helper that NaN-fills, synchronizes, counts non-finite values, then calls `check_tensor`) closes the gap through the finite count. The plan's text about how `CUDA_CHECK` behaves still needs correcting.

## Consolidated findings (deduplicated)

| ID | Sev | Finding | Raised by | Lines |
|---|---|---|---|---|
| codebase-1-B1 | 🔴 | The post-loop `cudaGetLastError` cannot see launch errors: the kit's launchers already consumed them through `CUDA_CHECK(...)` = `(call)`. The proof does not test this mechanism. | codebase (confirmed) | 725-739 |
| style-1-B1 / codebase-1-M6 / ir-1-M5 | 🔴/🟡 | Attention v2 at tile 64 needs 64 KB of shared memory, which is over the 48 KB static limit and will not compile. The tile-selection mechanism is also undefined. (Also raised in Stages 5, 6 and 7.) | all three | 889-899 |
| ir-1-M1 / codebase-1-M3 | 🟡 | The usage of `job.sh`, `measure.sh` and `submit.sh` is undefined. `submit.sh` runs from `~`, quotes inline (the bug recorded in LOGS.md), and has no rule for reading the job ID. | ir, codebase | 645-669 |
| codebase-1-M2 | 🟡 | The measured CSVs never come back to the laptop, and `rsync --delete` overwrites them on the node. | codebase | 625-669 |
| codebase-1-M1 / ir-N1 | 🟡 | `.gitignore` and the rsync excludes miss the build-check/time trees, the bin-check/time folders and `GIT_SHA`. Because of `--delete`, every sync wipes the node's build trees and googletest. The shared `bin/` can be relinked from the wrong build. | codebase, ir | 620-643 |
| ir-1-M2 | 🟡 | Pipeline rows have no correctness gate: `measure.sh` parses the ms without checking PASS or the exit code. | ir | 665-667 |
| ir-1-M3 / codebase-1-M5 / style-1-M2 | 🟡 | `*_kernel_info` has no signature and is missing from items 13 and 14. (Stage 5 also recommended dropping it.) | all three | 748-789 |
| ir-1-M4 / style-1-M1 / codebase-1-M10 | 🟡 | The bench's units are wrong: `gbps = bytes / median_ms` gives bytes per ms. The sources of sha, node and date are unspecified. The bench cannot include `test/test_util.h`. | all three | 783-804 |
| ir-1-M6 / style-1-M9 | 🟡 | Variant 2b has no index or struct field, and the rule for which of 2 or 2b wins is ambiguous. (Stage 8's U2 proposes dropping 2b.) | ir, style | 913-934 |
| ir-1-M7 | 🟡 | There is no rule for deciding which measurement "wins" when the min-max ranges overlap. | ir | 299, 897, 921-934 |
| ir-1-M8 | 🟡 | `Variant` has no softmax field. The kit's `gpu_forward` never calls softmax (Stage 8), and the plan should say so. | ir | 913 |
| ir-1-M9 / codebase-1-M8 / codebase-1-M9 | 🟡 | No script produces the `-Xptxas -v` output, and `ceilings.cu` has no build path, job mode or CSV columns. | ir, codebase | 671-679, 799-808 |
| codebase-1-M4 | 🟡 | The `-DCMAKE_CUDA_ARCHITECTURES=89` fallback has no effect, because the kit's CMake sets a normal variable that hides it. (The reviewer did not run CMake to confirm.) | codebase | 637-638 |
| codebase-1-M7 / ir-N6/N7 | 🟡 | Variant 4: `gpu_forward` has no way to receive the streams. The plan says "two events" but needs three. Sharing one cuBLAS handle across streams shares its workspace. | codebase, ir | 948-966 |
| ir-1-M10 | 🟡 | Launch settings are not pinned for softmax, LayerNorm v3 and the grid-stride loops. The fused-kernel test sizes are missing, and its 1e-3 tolerance is looser than the kit's 1e-4 for residual. The report tooling (Python, LaTeX) is not specified. | ir | 838-982 |
| style-1-M5 / codebase-N5 | 🟡 | "Behaves as the kit's" contradicts the changed output line. | style, codebase | 919-920, 970-971 |
| style-1-M6 / M7 / M8 / M10, M3, M4 | 🟡 | Wording problems: a dangling cross-reference ("What you must be able to explain"), "the editable list" never defined, an uncited llm.c claim, the overclaim "validates the bench's arithmetic", and the claim of "one measured change" per PR. | style | various |

The nits (about 40 in total) are listed in full below. The main themes are kit-accuracy details (GELU test name `Gelu`/`gelue_test`, LayerNorm block size 128, the `T > MAX_T` guard, `EXCLUDE_FROM_ALL` targets) and vague criteria ("well under", "small or no gain").

---

## Part A: Implementation Readiness (egm-implementation-readiness)

**Implementation Readiness Review: `cuda-gpt2-block.md`, lines 573-1051 (EGM Stage 9, round 1)**

**Result: not ready. 0 Blockers, 10 Majors, 9 Nits.**

I read the persona, the standard and the whole scope. I read lines 1-572 to resolve references. No extra context files were supplied, and the document's relative links don't resolve, so I treated them as unavailable. Where the plan relies on the starter kit (buffer names, test structure, file names), I took it as written and did not check it.

The plan is mostly actionable. Every PR is split into numbered file items, there are phase gates, and there's a verification plan. The weak spots are the interfaces between pieces: script command lines, the `*_kernel_info` API, variant numbering and CSV layouts. Rules for picking a winner between measured options are also missing. Each of these leaves a design choice to the implementer, which the Zero-Decision Rule doesn't allow.

---

### Major

**M1. The command lines of `measure.sh` and `job.sh` are not defined (lines 645-669, 1027).**
- `job.sh` takes only a mode (`test|bench|block|all`).
- It never says which op, version or variant `bench` and `block` run, or what `all` runs.
- `measure.sh` says what it does but not its arguments, so it's unclear how the user picks op, version, variant, warm/cold, K or R.
- `submit.sh` passes only `<mode>`, so it can't ask for "layernorm v2" or "variant 4". CUJ 3 (re-run any report row with one printed command) depends on this.
- `results/pipeline.csv` has no column list, unlike `kernels.csv` (line 783), and no rule for who writes the CSV header lines.
- **Guidance:** give exact usage lines for `job.sh`, `measure.sh` and `submit.sh`, the pipeline CSV columns, and the header rule. Every kernel PR from PR 1 on depends on these scripts.

**M2. Pipeline timings have no correctness gate (lines 665-667, 1038-1039).**
- The verification plan says every timing row has a passing correctness gate.
- But `measure.sh` only "parses the printed ms" from `block_forward`. It doesn't check the PASS line or the exit code.
- Item 12 only adds `exit 1` for launch errors, not for a failed comparison.
- For variant 5, `block_forward` prints an extra capture-time line (line 965), so the parse rule is ambiguous.
- **Guidance:** say which line is parsed, and require PASS plus exit code 0 before a row is appended. Otherwise abort.

**M3. The `*_kernel_info` API is undefined and missing from the file items (lines 785-789).**
- No parameter types are given for `func`, `block` or `smem`, and no return value.
- It isn't listed in item 13 (`project_ext.h` declarations) or item 14 (`*_forward.cu` changes).
- It isn't defined for the fused kernel (PR 11), the packed attention (PR 10), or versions that depend on size (the grid-stride kernels).
- **Guidance:** add the exact declaration, for example `void gelu_kernel_info(int version, const void** func, int* block, size_t* smem)`, to item 13. Add its implementation to item 14, including what happens for unknown versions.

**M4. The bench doesn't say where it gets `sha`, `node` and `date` (line 783, with lines 529, 649).**
- `.git` is not synced, and the `GIT_SHA` file is only mentioned in `job.sh` (line 649).
- Item 3 (`sync.sh`) never says it writes `GIT_SHA`.
- **Guidance:** in item 3, have `sync.sh` write `GIT_SHA`. State whether `bench_kernels` reads that file and `gethostname()`, or whether `measure.sh` adds those columns in front of the bench output. Also give the unit conversion for `gbps = bytes / median` (median is in ms).

**M5. The attention v2 tile sweep can't be built as specified (lines 889-898).**
- At tile 64: K tile 16 KB + V tile 16 KB + scores (64 x 128 x 4 B) 32 KB = 64 KB.
- That is over the 48 KB static shared-memory limit the plan relies on ("no opt-in needed").
- It's also undefined how the three tile sizes coexist:
  - separate `case`s or a template parameter;
  - thread count per tile (64, 128 or 256);
  - what "keeps the best" means, given that line 239 says earlier versions are never removed.
- **Guidance:** say how tile 64 fits (dynamic shared memory with `cudaFuncSetAttribute`, a different score layout, or drop it). Also give how tile sizes are selected and whether the losing tile sizes stay in the code.

**M6. Variant "2b" has no index, and `Variant` can't express it (lines 913-916, 929-934, 968).**
- `pipeline-variant` is an integer, and the struct has only `qkv_sliced`, with no packed-attention flag.
- If 2b is built, it's unclear whether it becomes index 3 (renumbering variants 3-5, which breaks CUJ 3's example on line 168) or is appended as 6.
- The table entries for variants 3-5 depend on which of 2 or 2b wins, so the struct rows can't be written in advance.
- The signature of `attention_packed_forward_stream` (stride parameter, which versions) and its test inputs are not given.
- **Guidance:** add a `qkv_packed` field, fix the numbering rule, and write out the full signature of the fallback.

**M7. No rule for deciding which measurement "wins" (lines 921-922, 929, 933-934, 897, 299).**
- "Slower than variant 1", "the faster of 2 and 2b", "keeps the best" tile size and "best version per op" are all left to judgement.
- None says what to do when the min-max ranges overlap.
- **Guidance:** fix one rule, for example: compare warm medians; a change counts as faster only if its median is below the other's min; otherwise keep the simpler option. These choices reshape the variant table.

**M8. `Variant` has no softmax field, and the pipeline's use of softmax is never stated (line 913).**
- The struct has `v_ln, v_attn, v_resid, v_gelu` only.
- Attention v1 and v2 do the softmax inline (lines 845-846, 895), so softmax may not be in `block_forward` at all. The plan never says so.
- **Guidance:** state whether `block_forward` calls `softmax_forward`. If it does, add `v_softmax`. If not, say in PR 9 and the report that the softmax kernel isn't in the pipeline.

**M9. Nothing produces the `-Xptxas -v` output, and `ceilings.cu` has no build path (lines 671-679, 799-808, 846-848).**
- `-Xptxas -v` only turns on with `-DPTXAS_VERBOSE=ON`, but `build.sh` (item 4) never passes it.
- Yet items 21 and 23 and the PR template require that output in every PR.
- `tools/probe/ceilings.cu` is not a CMake target, and line 806 says the bench target is the only CMake edit, so its compile command and how it runs through OAR are unspecified.
- `ceilings.csv` has no column list.
- **Guidance:** add a `build.sh` flag or a third tree for PTXAS output, the exact `nvcc` line and job mode for `ceilings.cu`, and its CSV columns.

**M10. Required launch settings and the report tooling are left open (lines 838-839, 865-866, 877-878, 882-885, 938-943, 975-982).**
- **Launch settings:**
  - softmax v1 and v2: no block size;
  - softmax v3: no thread mapping;
  - LayerNorm v3: no block size;
  - GELU and residual v2: no grid size for the grid-stride loop;
  - the fused kernel: no versions it accepts, no block size, and no test sizes or seed.
- **Fused-kernel tolerance:** the test checks both outputs at 1e-3, but the kit's residual tolerance is 1e-4 (line 79).
- **Report tooling:** `plots.py` has no libraries chosen (matplotlib or pandas), and there is no Python setup or LaTeX build command. The standard names "selecting a dependency" as a design decision.
- **Guidance:** pin each of these.

---

### Nit

1. **Ignore rules and sync settings don't match the build trees (lines 622, 628-630, 642).** `.gitignore` and the `rsync` excludes don't cover `build-check/`, `build-time/`, `bin-check/`, `bin-time/` or `GIT_SHA`. Because of `--delete`, every sync wipes the node's build trees and forces a full rebuild in each job.
2. **`build.sh` order (lines 640-643).** After both builds, `./bin/` holds whichever tree was built last. Say which one should be left there for the grader.
3. **Overriding the kit's flags (lines 635-636).** `-DCMAKE_CUDA_FLAGS=-DCHECK` may replace flags the kit sets. Say whether to append instead.
4. **`submit.sh` details (lines 655-660).** It doesn't say:
   - the remote working directory (a `cd ~/cuda-gpt2-block` is needed);
   - how the job ID is parsed from the `oarsub` output;
   - where the out/err files land.

   It also passes the mode inline, while it cites the `LOGS.md` lesson about not quoting commands inline.
5. **`MAX_T` (lines 845-848).** Its value isn't defined. "1 KB per thread" implies 256 floats, but T = 128 gives 512 B.
6. **Event count (line 950).** It says "two events", but the steps record three (ln1 done, s1 done, s2 done). It also doesn't say to set cuBLAS back to s0 after the projections, or whether one cuBLAS handle is shared across concurrent streams.
7. **CUDA Graph variant (lines 961-966).** Nothing says to run one untimed `cudaGraphLaunch` or `cudaGraphUpload` first, so the first timed launch includes upload cost. cuBLAS under stream capture on CUDA 11.8 (workspace allocation) is not addressed.
8. **Unhandled inputs.** No behaviour is set for an out-of-range or non-numeric `pipeline-variant` (line 911), or for unknown op names in `bench_kernels` (line 771).
9. **Verification plan (lines 1027-1043).**
   - "No warnings" with no warning flags set.
   - No job mode for `compute-sanitizer`.
   - The spec-conformance diff leaves out `include/linear_forward.h`, which line 191 also protects.
   - The `try_nsys.sh` download (version, URL) isn't pinned. This is acceptable since nsys is optional.

---

### Standard checklist
- **Zero-Decision Rule:** fails (M1, M3, M5, M6, M7, M8, M10).
- **Phasing and checkpoints:** passes. Each PR has a proof and each phase has a gate. The conditional 2b path (M6) is the only phase-ordering risk.
- **Target scope and file boundary:** mostly present, with gaps:
  - `_kernel_info` is missing from items 13 and 14;
  - `GIT_SHA` and the extra build trees are missing from the ignore and exclude lists;
  - `ceilings.cu` has no build;
  - `docs/starter-kit-README.md` and `third_party/googletest` appear only in item 1's text, not as file items.
- **Actionable steps:** strong for the test hardening and the v1 kernels; weak for the scripts and the Phase 2 conditionals.
- **Test plan:** the negative runs and the new TESTs are named. The fused and packed tests lack inputs, and the pipeline rows lack a correctness gate (M2).

Reviewed file: `/Users/radeshgovind/dev/nova-fct/parallel-computation/deliverables/cuda-gpt2-block/docs/designs/cuda-gpt2-block.md`

---

## Part B: Codebase Details (egm-codebase-details)

# Implementation Readiness Review (EGM Stage 9, round 1): codebase details

**What was reviewed:** lines 573-1051 of `/Users/radeshgovind/dev/nova-fct/parallel-computation/deliverables/cuda-gpt2-block/docs/designs/cuda-gpt2-block.md`. I read Technical Plan sections 1-4 (lines 183-322) only to resolve references.

**Checked against:** the persona file, the implementation-readiness standard, the kit at `/Users/radeshgovind/dev/nova-fct/parallel-computation/deliverables/prof-repo/compar2627_project2`, and this repo's `README.md`, `.gitignore`, `LOGS.md`, `docs/ROADMAP.md` and `tools/probe/*`. I read every file the plan names as existing. The review is complete.

**Verdict: not ready.** There is 1 Blocker, 10 Majors and 13 Nits. The plan fails the Zero-Decision Rule in several places: the cluster scripts, the stream variant and the bench interface.

**Claims that match the code:**
- The kit's remote is `MEI-ParallelComputingLabs/compar2627_project2`.
- The only files both trees have are `README.md` and `.gitignore`, and the kit has `.gitmodules`.
- `CMAKE_RUNTIME_OUTPUT_DIRECTORY` is fixed to `bin/`, and `block_forward` is `EXCLUDE_FROM_ALL`.
- The `GpuBuffers` fields `ln1_out`, `qkv`, `q`, `k`, `v` and `resid2` exist, and so do `run_gpu`, `gpu_forward`, the `cublas` handle and `d.qkv_w`.
- `linear_forward_cublas` takes its arguments in the order the plan uses, and the `d.qkv_w + i*C*C` slicing is correct.
- `MAX_T` is 256, so `scores[MAX_T]` is 1 KB per thread.
- Attention v1 uses B·NH·T = 4096 threads with block 128.
- Only the GELU test is missing `EXPECT_TRUE`.
- The constants and loop order of the reference GELU, LayerNorm and softmax match items 18-20.
- The softmax test is sized C = T = 128 and LayerNorm uses C = 256.
- The kit's README lists which files may be edited.
- `tools/probe/probe.cu` exists.

---

### 🔴 Blocker

**B1. The plan misreads what `CUDA_CHECK` does without `-DCHECK`, so the timing-build error check catches nothing (lines 725-726, 733-734, 738-739; relies on line 230)**

- **What the plan says:** after the timed loop, add `EXPECT_EQ(cudaGetLastError(), cudaSuccess)`, "so a failed launch fails the test even without `-DCHECK`". The same check is added to `block_forward`. The negative-run proof expects a launch with 2048 threads per block in `bin-time` to FAIL.
- **What the kit does:** in `include/project.h`, without `CHECK`, `#define CUDA_CHECK(call) (call)`. That is not a no-op: the call still runs. Every kit launcher ends with `CUDA_CHECK(cudaGetLastError());`, so in a timing build each launcher calls `cudaGetLastError()` itself.
- **Why it fails:** `cudaGetLastError()` reads and clears the error. A bad launch configuration is not a sticky error, so it is cleared inside the launcher. The post-loop check then always sees `cudaSuccess`.
- **Why the proof can't show this:** the 2048-thread negative run will still FAIL, but only because the output was filled with NaN and never written. The proof never exercises the mechanism it claims to prove.
- **Severity:** the plan states kit behaviour that the source does not have, which is a Blocker under the persona's rules.
- **Fix the plan needs to choose:** for example, the `_stream` launchers return or record the error, or the timing builds check `cudaPeekAtLastError()` per launch.

### 🟡 Major

**M1. The build trees, `sync.sh` and `.gitignore` use different names (lines 620-643)**

- **`.gitignore`:** item 2 adds `build/` and `bin/`, which are already in this repo's `.gitignore`. It does not add the directories `build.sh` actually creates (`build-check/`, `build-time/`, `bin-check/`, `bin-time/`) or the generated `GIT_SHA` file.
- **`sync.sh`:** it excludes only `build/`, `bin/` and `.git/`. Because it uses `rsync --delete`, every sync deletes `build-check`, `build-time`, `bin-check` and `bin-time` on the node. It would also delete a node-side `third_party/googletest` clone, which is exactly the fallback item 1 prescribes.
- **Shared `bin/`:** both trees link into `${CMAKE_SOURCE_DIR}/bin`. If the trees are ever kept (excluded from rsync), an incremental build of one tree will not relink targets whose `bin/` binary is newer than its objects. The plan copies `bin/` to `bin-check/` or `bin-time/` after each build, so the wrong build's binaries can land in the wrong folder without any error.
- **Fix:** spell out the ignore and exclude lists, and either run `rm -rf bin/` before each build or force a relink.

**M2. The measured CSVs never get back to the laptop (lines 625-669)**

- `measure.sh` and `bench_kernels` append to `results/pipeline.csv` and `results/kernels.csv` on the node.
- `submit.sh` copies back only the OAR `out`/`err` files into `results/raw/`.
- The next `sync.sh --delete` overwrites the node's `results/` with the laptop's copy.
- No step moves the CSV rows into the tracked `results/*.csv`.

**M3. The `submit.sh` command is wrong (lines 655-661)**

- **Working directory:** `ssh dicluster oarsub ... "./scripts/job.sh <mode>"` runs from `~`, so OAR cannot find `./scripts/job.sh`. The `-O`/`-E` files also land in `~`, and the plan never says where to copy them from. The existing `tools/probe/job.sh` handles this with a `cd`.
- **Quoting:** the inline form `ssh ... oarsub -p "cluster='alakazam'"` loses a layer of quotes on the remote shell, so oarsub receives `cluster=alakazam`. This is the quoting failure that `LOGS.md` records. The plan claims to follow that lesson ("command in a script file, not inline") but then shows the command inline.
- **Job ID:** how to read the job id from oarsub's `OAR_JOB_ID=` output for `oarstat -s -j` is not specified.

**M4. The `-DCMAKE_CUDA_ARCHITECTURES=89` fallback is dead (lines 637-638)**

- The kit runs `SET(CMAKE_CUDA_ARCHITECTURES ${CUDA_ARCH_LIST})`, a normal variable that hides the `-D` cache value.
- `CUDA_DETECT_INSTALLED_GPUS` falls back to a list of common architectures rather than an empty value. My understanding of CMake's `select_compute_arch` module is that the override never takes effect; I did not run CMake to confirm it.
- The plan itself recognises this override pattern for `bin/` (lines 640-641) but not for the architecture.
- The fallback would need a CMake edit, which item 16 says will not happen.

**M5. `*_kernel_info` is declared in two inconsistent ways (lines 748-757 vs 785-789)**

- Item 15 puts `*_kernel_info(version, &func, &block, &smem)` in `project_ext.h`, with one per `*_forward.cu`.
- Item 13, which owns `project_ext.h`, lists only the `_stream` launchers. Item 14, which modifies all five `.cu` files, does not mention `kernel_info` either.
- No exact signature is given: the parameter types (`const void**`, `int*`, `size_t*`?) and whether grid size is returned are left to the implementer.

**M6. Attention v2 tile sizes 64 and up break the 48 KB static shared-memory limit (lines 889-898)**

- At tile 32 the plan's own numbers are K 8 KB + V 8 KB + scores 16 KB = 32 KB.
- The PR "measures 16, 32, 64". At tile 64 that becomes 16 + 16 + 32 = 64 KB, or at least 48 KB if only the query tile grows.
- That is above the 48 KiB static limit recorded in `README.md` section 2.1, so it will not compile as static shared memory. This contradicts "under 48 KB, so no opt-in needed".
- The plan must either limit the sweep or specify dynamic shared memory with `cudaFuncSetAttribute`.

**M7. Variant 4 (streams) is underspecified (lines 948-957)**

- **Signature:** the streams and events are created in `run_gpu`, but `gpu_forward(int, cublasHandle_t, const Params&, const GpuBuffers&)` has no way to receive them. The signature change is not decided.
- **Event count:** "two events" are created, but the flow needs three: ln1-done, s1-done and s2-done.
- **Shared cuBLAS handle:** one `cublas` handle is switched between s0, s1 and s2 with `cublasSetStream` while work runs on them concurrently. cuBLAS shares the handle's workspace across streams, so this needs either a separate handle per stream or a separate workspace per stream (`cublasSetWorkspace`). The plan does not choose.
- **Variant 5 (CUDA Graph):** capture with cuBLAS 11.8 has the same workspace concern. `cudaGraphInstantiate` has the 5-argument form on the 11.8 toolkit; the plan should name the call.

**M8. No script builds or runs `-Xptxas -v` (lines 805-806, 846-848, 1007)**

- The flag is gated behind `-DPTXAS_VERBOSE=ON`.
- `build.sh` (item 4) passes it to neither tree, yet item 21 and every PR's Proof section require the ptxas output.
- Which tree and which script produce it is left undecided, as is how the option is implemented (`option()` plus `$<COMPILE_LANGUAGE:CUDA>`).

**M9. `tools/probe/ceilings.cu` has no build or run path (lines 671-679, 701-704)**

- It is not a CMake target; item 16 says `bench_kernels` is the only CMake edit.
- `job.sh` has only the modes `test|bench|block|all`.
- Yet the PR 0 proof requires `results/ceilings.csv`. The compile command, the job mode and how the CSV gets back to the laptop are all missing.

**M10. `bench_kernels` cannot reach `test/test_util.h` (lines 767-778, 801-804)**

- The bench uses `count_nonfinite`, which item 10 defines in `test/test_util.h`.
- The kit's only include directory is `include/`, and the `bench_kernels` target does not add `test/`.
- The include path, or moving the header to `include/`, needs to be decided.
- The bench's CSV also needs `sha`, but how a C++ program obtains the SHA (the `GIT_SHA` file, an environment variable, an argument) is not specified.

### 🟢 Nits

- **N1 (lines 764-765):** the kit's launchers already print `Unknown version number N` and call `std::exit(1)`. The rationale "so a typo cannot time an empty switch" describes a gap that does not exist, and the proposed message ("unknown version N") differs from the kit's.
- **N2 (lines 852-853):** the kit's GELU test is `TEST(Gelu, V1)` in function `gelue_test`, not `GeluForward`. The plan should say whether new GELU tests use `Gelu` or `GeluForward`, so one op's tests don't end up split across two suites.
- **N3 (lines 831, 838):** the kit's LayerNorm and softmax v1 launchers use block 128. Item 19 silently changes LayerNorm to 256, and item 20 gives no block size for softmax.
- **N4 (lines 759-765):** the `T > MAX_T` guard in the attention launcher is not mentioned. It must move into `attention_forward_stream` so that stream callers keep it.
- **N5 (lines 919-920 vs 970-971):** the printed line changes even when only two arguments are given. This contradicts "`./bin/block_forward 2 gpu` still behaves as the kit's". The "kernel-version ignored" note from line 284 is also missing from item 27, and the behaviour of `cpu` combined with a variant argument is unspecified.
- **N6 (lines 639, 650):** both `bench_kernels` and `block_forward` are `EXCLUDE_FROM_ALL`, so `build.sh` needs explicit `--target` calls. The plan should list them.
- **N7 (lines 649, 628):** the `GIT_SHA` file is described under `job.sh` but is not among `sync.sh`'s changes.
- **N8 (lines 857-858):** `measure.sh` has no `cpu` mode, but the Phase 1 gate records `block_forward 1 cpu` in `results/pipeline.csv`.
- **N9 (lines 732-733):** item 12 doesn't say how `b.resid2` gets its NaN fill. `block_forward` does not include `test/test_util.h`, so presumably a direct `cudaMemset`.
- **N10 (line 850):** `results/kernels.csv`, `results/pipeline.csv` and `results/ceilings.csv` are first created in PR 0 or PR 1 but are never marked `Create`.
- **N11 (lines 986-991):** the status line of `docs/ROADMAP.md` already says it is superseded and names the nvprof, `gld_efficiency`, PR 10 and section 7 items. Only the sections 4-5 edits and the section 7 template swap remain to be done.
- **N12 (lines 616-618):** the kit's README gives two contradictory GoogleTest instructions (`git submodule update --init`, and "not included; clone it"). The plan handles both, but `.git` is not synced, so `git submodule update` cannot run on the node. Say it runs on the laptop.
- **N13 (lines 1034-1036):** the spec-conformance diff leaves out `include/linear_forward.h`, which line 191 also lists as unchanged.

---

## Part C: Style (egm-style)

# Style Review: Implementation Readiness Test, Stage 9, round 1

**Target:** `/Users/radeshgovind/dev/nova-fct/parallel-computation/deliverables/cuda-gpt2-block/docs/designs/cuda-gpt2-block.md`, lines 573-1051. I read lines 1-572 only to check references.
**Persona:** `/Users/radeshgovind/.claude/plugins/cache/egm/egm/0.2.0/agents/style.md`, in REVIEW mode.
**Context:** None was supplied, and no style standard was supplied. I treated linked files (`LOGS.md`, the brief, `ROADMAP.md`) as unavailable.

The section is mostly dry and direct. The findings below are claims that go beyond what can be checked, terms with no definition, and wording that contradicts itself and would leave an implementer guessing.

---

## 🔴 Blocker

**B1. Lines 889-899: the shared-memory claim is wrong for one of the tile sizes the plan tells you to measure**
- **Discrepancy:** "Total static shared memory under 48 KB, so no opt-in needed" only holds at tile 32: 8 KB K + 8 KB V + 16 KB scores = 32 KB. The same item then says "the PR measures 16, 32, 64". At tile 64 the total is 16 KB K + 16 KB V + (64 x 128 x 4 B = 32 KB) scores = 64 KB. That is over the 48 KB static limit, so the build fails to compile.
- **Rationale:** This states a property for every tile size when it was only checked for one. An implementer following the text will hit a compile error at tile 64 and has no instruction for what to do next.
- **Action:** CALIBRATE. Limit the claim to tiles 16 and 32, and for tile 64 either name the dynamic shared memory opt-in (`cudaFuncSetAttribute`) or drop 64 from the sweep.

## 🟡 Major

**M1. Line 784: the `gbps` formula has the wrong units**
- **Discrepancy:** "`gbps = bytes / median`", but the median is in ms (`median_ms`), so this gives bytes per millisecond, not GB/s.
- **Rationale:** The column name promises a unit the formula does not produce. Every GB/s figure and every "% of ceiling" in the report depends on this line.
- **Fix:** Write the scaling out, for example `gbps = bytes / (median_ms * 1e6)`.

**M2. Lines 748-757 against lines 787-789: the contents of `project_ext.h` are incomplete**
- **Discrepancy:** Item 13 describes `project_ext.h` as "for each op, the stream form of its launcher" and lists every function it will hold. Item 15 later adds `*_kernel_info(version, &func, &block, &smem)` to the same header.
- **Rationale:** An implementer working from item 13 (PR 0.6) will not create these functions. The word "small" in "a small `*_kernel_info` ... function" is filler.
- **Fix:** List `*_kernel_info` in item 13 and give its signature there.

**M3. Lines 816-818 (repeated at 1037-1038): "which validates the bench's arithmetic" claims more than the test shows**
- **Discrepancy:** A copy kernel matching the ceilings only checks the timing and the bytes/time arithmetic for a copy. It does not check the per-op byte formulas in the table at lines 791-797.
- **Rationale:** This is a verification claim that goes beyond its evidence.
- **Action:** CALIBRATE. Write "validates the timing and GB/s arithmetic for the copy case". Also say how the copy kernel gets past the correctness gate at line 776-778, since it has no CPU reference.

**M4. Line 643: "`./bin/` keeps the kit's meaning for the grader" is vague**
- **Discrepancy:** The script builds both trees into `bin/` one after the other, and the text does not say which tree's binaries end up in `bin/`.
- **Rationale:** "Keeps the kit's meaning" cannot be checked. State the result, for example "`bin/` holds the `build-time` (Release, no `-DCHECK`) output, matching the kit's default build".

**M5. Lines 919-920 against lines 970-971: "still behaves as the kit's" contradicts the new output line**
- **Discrepancy:** PR 9 changes the printed line to `GPU (version V, variant P: <name>) ...`. The Phase 2 gate then requires `./bin/block_forward 2 gpu` to "behave as the kit's".
- **Rationale:** "Behaves as" has no testable criterion, and as written the output format no longer matches the kit.
- **Fix:** Say exactly what must match: the exit code, PASS/FAIL, and either the output line format or only the variant 0 code path.

**M6. Lines 602-603: a cross-reference that points to nothing**
- **Discrepancy:** "through its 'What you must be able to explain' list". No such list exists anywhere in the document; this phrase appears only at line 603.
- **Fix:** Either add the list to each kernel item, or point to the PR template's "Oral prep" section (line 1013), which seems to be the intended reference.

**M7. Lines 1021-1023 (also line 799, "Modify, logged"): "the editable list" is never defined**
- **Discrepancy:** It is unclear whether "(`CMakeLists.txt`)" names the editable list or gives an example of a file outside it. The plan also edits `test/*_test.cu` (item 11) and `src/assemble/block_forward.cu` (items 12, 27-31), and does not say whether those edits count as "outside the editable list" and need logging.
- **Rationale:** The implementer cannot tell which edits need a `LOGS.md` entry.
- **Fix:** List the editable files explicitly. Replace "logged" at line 799 with "recorded in `LOGS.md`".

**M8. Lines 898-899: "llm.c's finding (tiled slower than naive)" has no source**
- **Discrepancy:** It does not name the llm.c file, kernel, or measurement. "Explained on the L4" does not say what the explanation must cover.
- **Rationale:** This is a factual claim about prior work with nothing to check it against.
- **Action:** CALIBRATE. Cite the file or kernel version and the numbers quoted.

**M9. Lines 928-934: what "Variants 3-5 build on the faster of 2 and 2b" means is unclear**
- **Discrepancy:** Variant 2b exists only if variant 2 loses to variant 1. If variant 2 wins, "the faster of 2 and 2b" has nothing to compare. The rule at line 286 ("variant N is variant N-1 plus exactly one change") does not cover a branching variant.
- **Fix:** State both branches explicitly, for example "If 2b is built and is faster than 2, variants 3-5 use 2b; otherwise they use 2."

**M10. Lines 577-579: "one goal, and one measured change" does not hold for every PR**
- **Discrepancy:** PRs 0, 0.5, 0.6 and 14 have no measured change. PRs 6 and 7 each ship two versions (v2 and v3).
- **Action:** CALIBRATE to "one goal per PR; kernel and variant PRs carry one measured change each".

## 🟢 Nit

- **N1. Line 584:** "makes G1-G3 trustworthy" is a subjective judgment. State what it does, for example "tests fail on unwritten, NaN or failed-launch output". The wording should also match line 585, "none (G4)".
- **N2. Line 611:** "Type / Scope: specification code" is jargon. Calling a starter-kit merge "specification code" does not tell the reader anything.
- **N3. Lines 637-638:** "in case auto-detection fails" is a hedge for a flag that is always passed. DROP it, and give the reason as "L4 is sm_89".
- **N4. Lines 660-661 and 683:** "Builds on the quoting lesson in `LOGS.md`" and "as the brief decided" point to files a reader cannot open. The parenthetical at 660-661 already states the rule. DROP the reference to authority at line 683 or state the decision itself.
- **N5. Line 678:** "Extends the existing ... approach" is vague. Name what is reused.
- **N6. Line 687:** "stubs are fine" is conversational. Write "stubs suffice; the run only checks that nsys finishes".
- **N7. Line 704:** "exists with spreads" is vague. Write "with median, min and max columns".
- **N8. Lines 742-744 and 981:** The email policy is a process note, and it sits inside a proof block. RELOCATE it to `LOGS.md` or to the report item. "Holes" is informal: define it once, for example "test gaps: missing `EXPECT_TRUE`, no NaN prefill, no launch-error check", and use "test gaps" at line 981.
- **N9. Line 780:** In "with a simple kernel", "simple" is filler. Name the kernel, for example "a grid-stride store kernel".
- **N10. Line 806:** "so default builds look like the kit's" should say "so default compiler flags match the kit's".
- **N11. Lines 833-834:** "well under 1e-3" cannot be measured. Give a target, or drop "well".
- **N12. Line 869:** "small or no gain" in the stated-in-advance prediction should have a threshold, for example "< 10% warm", so the result can be scored against it.
- **N13. Line 878:** "to show when a block per row loses" assumes the outcome. Write "to compare block per row against warp per row at C = 256".
- **N14. Lines 916-917:** "nothing else on" and "branches per change" are informal. Write "all flags false" and "branches on each `Variant` flag".
- **N15. PASS / PASSES** (lines 856-857, 901, 968, 1030, 1032): the status token is used inconsistently. Use the literal output token `PASS` throughout.
- **N16. Line 993:** Item 34 is marked "Create, in PR 0" but is missing from PR 0's file list (items 1-9). Add it there or cross-reference it.
- **N17. Lines 1028-1029:** "no warnings from our files" has no definition of "our files". List the paths, for example `src/project/`, `bench/`, `test/test_util.h`.
- **N18. Line 1033:** "`block_forward 1 cpu` runs" is a weak criterion. Write "exits 0 and prints its time".
- **N19. Lines 1040-1043:** "none planned beyond compiler warnings and `-Xptxas -v`" is immediately followed by planned `compute-sanitizer` runs. Reword to list all three. "(it needs no counter access)" is a claim about this cluster that has not been checked: CALIBRATE it to "to be confirmed in PR 0", or cite a test.
- **N20. Lines 597-598:** "PDF" is never named in the range. Write "the assignment PDF" on first use.

---

**Verdict:** Not ready for implementation as written. Fix B1 (tile 64 overruns static shared memory) and M1-M2 (the GB/s units and the incomplete header contents), because each one produces a wrong build or wrong numbers if followed literally. The other Majors are wording that a reader could interpret in more than one way, or claims that need narrowing.
