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
