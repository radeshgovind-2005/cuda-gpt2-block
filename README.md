# cuda-gpt2-block

A GPT-2-style transformer block (forward pass) written in CUDA. The inputs are synthetic, and every kernel is checked against a CPU reference.

The project compares naive kernels with optimized ones, then optimizes the whole pipeline. Every change is measured and explained.

* **Context:** Computação Paralela 2026/27 (NOVA FCT), Project 2. Solo work, authorized by the instructor.
* **Status:** planning. See [`docs/ROADMAP.md`](docs/ROADMAP.md) for the plan, [`LOGS.md`](LOGS.md) for the session-by-session log, and [`docs/research/prior-art.md`](docs/research/prior-art.md) for prior work and sources.

---

## 1. What is being built

One pre-LayerNorm GPT-2 block, forward pass only:

```
x -> LayerNorm -> QKV projection (cuBLAS) -> causal multi-head attention -> output projection (cuBLAS) -> + x
  -> LayerNorm -> FFN1 (cuBLAS) -> GELU -> FFN2 (cuBLAS) -> + residual
```

* **Sizes:** batch B = 8, sequence T = 128, model width C = 256, heads NH = 4, head size HS = 64, FFN width = 4C = 1024. All values are fp32.
* **Kernels written here:** GELU, residual add, LayerNorm, softmax, and causal attention. The matrix multiplications use cuBLAS and are not part of the work.
* **Versions:** each kernel has a naive version 1 and optimized versions 2 and up. The pipeline (`block_forward`) is then optimized as a whole.

---

## 2. Hardware and software environment

Measured on **2026-12-04** on node `alakazam-06`. The raw output is in [`docs/env/probe-2026-12-04.txt`](docs/env/probe-2026-12-04.txt) and the probe source is in [`tools/probe/`](tools/probe/). Every number in the report should come from this environment.

### 2.1 GPU: NVIDIA L4

| Property | Value | Source |
|---|---|---|
| GPU | NVIDIA L4 (Ada Lovelace, AD104) | nvidia-smi |
| Compute capability | **8.9** (`sm_89`) | `cudaGetDeviceProperties` |
| Streaming multiprocessors (SMs) | 58 (128 FP32 cores each, 7424 total) | probe; Ada whitepaper |
| Max SM clock | 2040 MHz | probe |
| Memory | 22.5 GiB usable GDDR6 (24 GB nominal), 192-bit bus, memory clock 6251 MHz | probe |
| **Theoretical DRAM bandwidth** | **300 GB/s** (= 2 x 6251 MHz x 192 bit / 8) | probe; whitepaper |
| **L2 cache** | **48 MiB** (50,331,648 bytes); up to 36 MiB can be set aside as "persisting" | probe |
| Shared memory | 48 KiB per block by default (static); **99 KiB per block with opt-in**; 100 KiB per SM | probe |
| Registers | 65,536 per SM and per block | probe |
| Threads | 1024 per block max; 1536 per SM (48 warps); max 24 blocks per SM | probe |
| Warp size | 32 | probe |
| Copy engines / concurrent kernels | 2 async engines; concurrent kernels supported | probe |
| FP32 peak | 30.3 TFLOPS | NVIDIA Ada whitepaper v2.1, appendix D |
| Power limit | 72 W | nvidia-smi |
| PCIe | Gen 4 x16 | nvidia-smi |

### 2.2 Measured baselines (our own micro-benchmarks)

| Measurement | Result | Why it matters |
|---|---|---|
| Copy kernel, 1 GiB (much larger than L2, so it goes to DRAM) | **~232 GB/s** (77% of theoretical) | The realistic ceiling for kernels limited by DRAM bandwidth. Use this, not 300 GB/s, for "% of peak". |
| Copy kernel, 4 MiB (fits in L2, repeated) | **~1250-1450 GB/s** | Our tensors are 1-4 MB, so with repeated timing they live in L2 and run ~5-6x faster than DRAM. Timings must say whether they are "warm" (L2) or "cold" (L2 flushed). |
| Empty kernel, back-to-back launches | **~1.4-3 us per launch** | The cost of launching a kernel. A naive elementwise kernel on 1 MB may take only a few us, so launch overhead is a large fraction. This motivates fusion and CUDA Graphs. |

These are single runs. They will be re-measured with several runs and the spread reported in PR 0.

### 2.3 Host node

| Property | Value |
|---|---|
| CPU | 2 x AMD EPYC 9124 (16 cores each, 64 threads), 2 NUMA nodes |
| RAM | 251 GiB |
| GPU attached to | NUMA node 0 (CPUs 0-15, 32-47) |
| OS | Debian 12 (bookworm), kernel 6.1 |

The CPU reference timings in the report come from this CPU, running single-threaded.

### 2.4 Software

| Tool | Version | Status on the L4 |
|---|---|---|
| `nvcc` (CUDA toolkit) | 11.8 (V11.8.89) | Works. 11.8 is the **first** toolkit with Ada (`sm_89`) support. |
| NVIDIA driver | 525.147.05 (supports CUDA 12.0) | OK |
| `cmake` | 3.25.1 | OK (the starter kit needs 3.18 or newer) |
| `gcc` / `g++` | 12.2.0 | OK |
| `nvprof` | 11.8 | **Does not work.** Message: "nvprof is not supported on devices with compute capability 8.0 and higher". The starter-kit README's nvprof instructions do not apply here. |
| `ncu` (Nsight Compute) | 2022.3.0 | Installed and supports Ada, but **blocked**: `ERR_NVGPUCTRPERM`. The driver lets only admins read the GPU's hardware counters. Only the cluster admins can change this. |
| `nsys` (Nsight Systems) | 2022.4.2.1 | **Crashes** at the end of profiling: "No GPU associated to the given UUID". Likely this old nsys version does not handle the L4. A newer nsys in the home folder is an option to try. |

**Consequence for the measurement plan.** Until counter access or a working nsys is available, the measurements are:
* cudaEvent timings (the tests already do this);
* effective bandwidth = bytes moved / time, compared with the measured 232 GB/s (DRAM) and the L2 numbers;
* compiler resource reports (`-Xptxas -v`: registers and shared memory per kernel);
* theoretical occupancy from `cudaOccupancyMaxActiveBlocksPerMultiprocessor`.

This is a known limitation and is stated as such in the report.

---

## 3. Cluster workflow (DI cluster, OAR scheduler)

You edit code on a laptop (macOS, which has no NVIDIA GPU). The code is compiled and run on a GPU node of the DI cluster.

### 3.1 Access

```sshconfig
# ~/.ssh/config
Host dicluster
    HostName cluster.di.fct.unl.pt
    User <login>
    Port 12034
    IdentityFile ~/.ssh/id_rsa
```

* Run `ssh-copy-id -i ~/.ssh/id_rsa.pub dicluster` once. After that, `ssh dicluster` works without a password.
* The login node (`frontend`) has **no GPU**. Never run GPU code there; always go through OAR.
* `/home` is shared by NFS across all nodes and is **not backed up**. Git (GitHub) is the backup.

### 3.2 OAR cheat-sheet

| Task | Command |
|---|---|
| Interactive shell on a node (default walltime 1 h) | `oarsub -I` |
| Interactive shell on an L4 node | `oarsub -I -p "cluster='alakazam'"` |
| Batch job with walltime and output files | `oarsub -p "cluster='alakazam'" -l nodes=1,walltime=0:20:00 -O out.txt -E err.txt ./job.sh` |
| Job status | `oarstat -u` (yours), `oarstat -fj <id>` (details), `oarstat -s -j <id>` (state only) |
| Cancel | `oardel <id>` |
| Extend walltime | `oarwalltime <id> +0:30` |
| Node list / live usage | `oarnodes`; Gantt chart: https://cluster.di.fct.unl.pt/drawgantt-svg/drawgantt.php |

Notes:
* An admission rule restricts `cp` accounts to permitted nodes. Interactive jobs land on `alakazam-*` nodes (8 nodes, 64 threads, 252 GB RAM each).
* **Pin the node type** (`-p "cluster='alakazam'"`) so that every benchmark in the report runs on the same GPU model.
* `walltime` must be the **last** item in `-l`.
* OAR writes the `-O`/`-E` files a few seconds after the job ends, so wait for the `Terminated` state before reading them.
* The OAR docs are at https://cluster.di.fct.unl.pt/docs/usage/getting_started/. The hardware page needs a login.

### 3.3 Build and run (starter kit)

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release        # GPU arch auto-detected; if not: -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build                                   # the five kernel tests
cmake --build build --target block_forward            # the assembled pipeline
./bin/layernorm_forward_test                          # correctness (PASS/FAIL) + timing
./bin/block_forward 2 gpu                             # whole block, kernel version 2
./bin/block_forward 1 cpu                             # CPU baseline
```

* Use `-DCMAKE_CUDA_FLAGS="-DCHECK"` while developing; it turns on CUDA error checking.
* Remove it for timing runs.

---

## 4. Sources, attribution and how prior work is used

This project builds openly on public work, and every use is recorded.

* **Starter kit.** The course starter kit (`MEI-ParallelComputingLabs/compar2627_project2`) provides the CPU reference, the tests, the cuBLAS linear layer and the pipeline driver.
* **llm.c.** The starter kit's structure closely follows Andrej Karpathy's [llm.c](https://github.com/karpathy/llm.c) (`dev/cuda/`), which has kernels of the same names with numbered versions.
* **The rule.** Prior work is studied for its *core idea*. The kernels here are then written from that understanding, not copied.
* **What gets recorded.** For every kernel version, [`LOGS.md`](LOGS.md) and the PR description record:
  * which source the idea came from;
  * what was taken (the idea, the algorithm, or a specific trick);
  * what was changed or adapted, and why;
  * how our measured result compares with the source's claim.
* **Bibliography.** The full list is in [`docs/research/prior-art.md`](docs/research/prior-art.md).

---

## 5. Repository layout (planned, after PR 0)

```
include/ src/ test/      starter kit (kernels live in src/project/, pipeline in src/assemble/)
scripts/                 sync / build / run-on-cluster helpers
tools/probe/             hardware probe used for section 2
docs/ROADMAP.md          stages, PRs, grading map
docs/research/           prior art and sources
docs/env/                raw environment captures
results/                 benchmark CSVs and figures (per PR)
LOGS.md                  session log: decisions, sources, measurements, surprises
```
