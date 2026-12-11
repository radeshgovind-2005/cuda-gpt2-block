#!/usr/bin/env python3
"""Turn results/*.csv into the report's figure data and number macros.

Usage: python3 scripts/plots.py [sha]

Reads only results/kernels.csv, pipeline.csv, qkv.csv and ceilings.csv.
Uses the rows of ONE measurement job (one git sha, one node), so every figure
and every number in the report comes from the same run. Default sha: the
newest one that has every pipeline variant and every kernel.

Writes (the LaTeX report draws the figures from these with pgfplots):
  report/figures/data/kernels.dat   per op: CPU, v1, best version (warm), speedups
  report/figures/data/ceiling.dat   per op and version: % of the copy ceiling, warm and cold
  report/figures/data/pipeline.dat  per variant: median, min, max ms, change vs its base
  report/figures/kernel_table.tex   rows of the per-version table (warm, cold, bandwidth)
  report/figures/numbers.tex        \\newcommand macros for every number the text cites

Standard library only, so it runs anywhere Python 3 runs.
"""
import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "report", "figures")
OPS = ["gelu", "residual", "layernorm", "softmax", "attention"]
OP_LABEL = {"gelu": "GELU", "residual": "Residual", "layernorm": "LayerNorm",
            "softmax": "Softmax", "attention": "Attention"}
N_VARIANTS = 6
# Kernel versions the pipeline uses (block_forward.cu, VARIANTS rows 1-5).
# Softmax is not in the pipeline: attention computes its own.
PIPELINE_VERSION = {"gelu": 2, "residual": 1, "layernorm": 2, "attention": 2}
# Base of each variant (block_forward.cu, VARIANTS table).
BASE = {1: 0, 2: 1, 3: 1, 4: 3, 5: 4}
VARIANT_LABEL = {0: "0 kit (all v1)", 1: "1 best kernels", 2: "2 sliced QKV",
                 3: "3 fused res+LN", 4: "4 three streams", 5: "5 CUDA Graph"}


def read(name):
    with open(os.path.join(RES, name), newline="") as f:
        return list(csv.DictReader(f))


def pick_sha(kern, pipe):
    full = [r["sha"] for r in pipe if r["target"] == "block_gpu" and r["variant"] == str(N_VARIANTS - 1)]
    have_k = {r["sha"] for r in kern if r["op"] == "attention"}
    for sha in reversed(full):
        if sha in have_k:
            return sha
    sys.exit("no sha has every variant and every kernel")


def fmt(x, nd):
    return f"{x:.{nd}f}"


def main():
    kern, pipe = read("kernels.csv"), read("pipeline.csv")
    sha = sys.argv[1] if len(sys.argv) > 1 else pick_sha(kern, pipe)
    kern = [r for r in kern if r["sha"] == sha]
    pipe = [r for r in pipe if r["sha"] == sha]
    qkv = [r for r in read("qkv.csv") if r["sha"] == sha]
    if not kern or not pipe:
        sys.exit(f"no rows for sha {sha}")
    # One job per sha: refuse duplicate keys or mixed nodes (a re-run of the same
    # commit would otherwise mix rows from two jobs silently).
    for rows, key in ((kern, ("op", "version", "mode")), (pipe, ("target", "variant")), (qkv, ("config",))):
        keys = [tuple(r[k] for k in key) for r in rows]
        if len(keys) != len(set(keys)):
            sys.exit(f"sha {sha}: duplicate rows for {key}; pass rows of one job only")
    nodes = {r["node"] for r in kern + pipe + qkv}
    if len(nodes) != 1:
        sys.exit(f"sha {sha}: rows from several nodes {nodes}")
    os.makedirs(os.path.join(OUT, "data"), exist_ok=True)
    macros = {}

    def mac(name, value):
        macros[name] = value

    node = pipe[0]["node"]
    mac("runSha", sha)
    mac("runNode", node)

    def krow(op, version, mode):
        for r in kern:
            if r["op"] == op and r["version"] == str(version) and r["mode"] == mode:
                return r
        return None

    # Ceilings measured in the same job by the bench's copy kernel.
    dram = float(krow("copy", 0, "cold")["gbps"])
    l2 = float(krow("copy", 0, "warm")["gbps"])
    # Launch spacing of back-to-back empty kernels (tools/probe/ceilings.cu). The
    # file is rewritten by every job, so use it only if it is from this job.
    for r in read("ceilings.csv"):
        if r["sha"] == sha and r["node"] != node:
            sys.exit(f"ceilings.csv: sha {sha} on node {r['node']}, kernels on {node}")
        if r["sha"] == sha and r["metric"] == "launch":
            mac("ceilLaunch", fmt(float(r["median"]), 1))
        if r["sha"] == sha and r["metric"] == "l2_copy":
            mac("ceilLtwoAlt", fmt(float(r["median"]), 0))  # same job, the ceilings probe
    mac("ceilDram", fmt(dram, 0))
    mac("ceilLtwo", fmt(l2, 0))

    # --- kernels.dat: CPU, v1 and best version, warm medians in microseconds.
    lines = ["op label cpu_us v1_us best_us best_v v1_speedup best_speedup cpu_speedup"]
    for op in OPS:
        versions = sorted({int(r["version"]) for r in kern if r["op"] == op})
        warm = {v: float(krow(op, v, "warm")["median_ms"]) * 1000 for v in versions}
        best = min(versions, key=lambda v: warm[v])
        cpu = float(krow(op, 1, "cpu")["median_ms"]) * 1000
        lines.append(f"{op} {OP_LABEL[op]} {cpu:.3f} {warm[1]:.3f} {warm[best]:.3f} {best} "
                     f"{cpu / warm[1]:.1f} {warm[1] / warm[best]:.2f} {cpu / warm[best]:.0f}")
        key = OP_LABEL[op].replace("GELU", "Gelu")
        mac(f"k{key}Cpu", fmt(cpu, 0) if cpu >= 100 else fmt(cpu, 1))
        for v in versions:
            r_w, r_c = krow(op, v, "warm"), krow(op, v, "cold")
            vn = "ABCD"[v - 1]  # macro names cannot hold digits: v1 -> A, v2 -> B, v3 -> C
            mac(f"k{key}{vn}Warm", fmt(float(r_w["median_ms"]) * 1000, 1))
            mac(f"k{key}{vn}WarmMin", fmt(float(r_w["min_ms"]) * 1000, 1))
            mac(f"k{key}{vn}WarmMax", fmt(float(r_w["max_ms"]) * 1000, 1))
            mac(f"k{key}{vn}Cold", fmt(float(r_c["median_ms"]) * 1000, 1))
            mac(f"k{key}{vn}ColdGbps", fmt(float(r_c["gbps"]), 0))
            mac(f"k{key}{vn}WarmGbps", fmt(float(r_w["gbps"]), 0))
            mac(f"k{key}{vn}ColdPct", fmt(100 * float(r_c["gbps"]) / dram, 0))
            mac(f"k{key}{vn}WarmPct", fmt(100 * float(r_w["gbps"]) / l2, 0))
        mac(f"k{key}Best", str(best))
        mac(f"k{key}SpeedupBest", fmt(warm[1] / warm[best], 1))
        mac(f"k{key}SpeedupCpu", fmt(cpu / warm[best], 0))
    with open(os.path.join(OUT, "data", "kernels.dat"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # --- ceiling.dat: % of the copy ceiling (cold vs DRAM copy, warm vs L2 copy).
    lines = ["label op version warm_pct cold_pct"]
    for op in OPS:
        for v in sorted({int(r["version"]) for r in kern if r["op"] == op}):
            w = 100 * float(krow(op, v, "warm")["gbps"]) / l2
            c = 100 * float(krow(op, v, "cold")["gbps"]) / dram
            lines.append(f"{OP_LABEL[op]}-v{v} {op} {v} {w:.1f} {c:.1f}")
    with open(os.path.join(OUT, "data", "ceiling.dat"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # --- kernel_table.tex: one LaTeX row per (op, version), all from the CSV.
    rows = []
    for op in OPS:
        for v in sorted({int(r["version"]) for r in kern if r["op"] == op}):
            w, c = krow(op, v, "warm"), krow(op, v, "cold")
            wm = float(w["median_ms"]) * 1000
            cm = float(c["median_ms"]) * 1000
            vname = f"\\textbf{{v{v}}}" if PIPELINE_VERSION.get(op) == v else f"v{v}"
            rows.append(f"{OP_LABEL[op] if v == 1 else ''} & {vname} & {wm:.1f} [{float(w['min_ms'])*1000:.1f}, "
                        f"{float(w['max_ms'])*1000:.1f}] & {cm:.1f} & {float(c['gbps']):.0f} & "
                        f"{100 * float(c['gbps']) / dram:.0f}\\\\")
        rows.append("\\addlinespace[2pt]")
    with open(os.path.join(OUT, "kernel_table.tex"), "w") as f:
        f.write("% Generated by scripts/plots.py. Do not edit.\n"
                "\\begin{tabular}{llrrrr}\n\\toprule\n"
                "op & version & warm $\\mu$s & cold $\\mu$s & cold GB/s & \\% of DRAM copy\\\\\n"
                "\\midrule\n" + "\n".join(rows[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")

    # --- pipeline.dat: one row per variant, change vs its base in microseconds.
    def prow(target, variant):
        for r in pipe:
            if r["target"] == target and r["variant"] == str(variant):
                return r
        return None

    med = {v: float(prow("block_gpu", v)["median"]) for v in range(N_VARIANTS)}
    lines = ["x variant label median_ms min_ms max_ms base delta_us verdict host_us verdict_txt"]
    for v in range(N_VARIANTS):
        r = prow("block_gpu", v)
        lo, hi = float(r["min"]), float(r["max"])
        h = prow("block_host", v)
        host = h["median"] if h else "nan"
        if v in BASE:
            b = BASE[v]
            rb = prow("block_gpu", b)
            delta = (med[v] - med[b]) * 1000
            # The project's rule: faster only if the median is below the other's minimum.
            if med[v] < float(rb["min"]):
                verdict = "faster"
            elif med[b] < lo:
                verdict = "slower"
            else:
                verdict = "equal"
        else:
            b, delta, verdict = -1, 0.0, "base"
        txt = f"{{{verdict} than {b}}}" if verdict in ("faster", "slower") else (f"{{same as {b}}}" if b >= 0 else "{kit}")
        lines.append(f"{v} {v} {{{VARIANT_LABEL[v]}}} {med[v]:.4f} {lo:.4f} {hi:.4f} {b} {delta:.1f} {verdict} {host} {txt}")
        vn = "ABCDEF"[v]  # variant 0 -> A, ..., 5 -> F
        mac(f"p{vn}Ms", fmt(med[v], 4))
        mac(f"p{vn}Us", fmt(med[v] * 1000, 1))
        mac(f"p{vn}Round", fmt(med[v] * 1000, 0))
        mac(f"p{vn}Min", fmt(lo, 4))
        mac(f"p{vn}Max", fmt(hi, 4))
        mac(f"p{vn}Delta", fmt(abs(delta), 1))
        mac(f"p{vn}Verdict", verdict)
        if h:
            mac(f"p{vn}Host", fmt(float(host), 1))
    with open(os.path.join(OUT, "data", "pipeline.dat"), "w") as f:
        f.write("\n".join(lines) + "\n")
    cpu = float(prow("block_cpu", 0)["median"])
    mac("pCpuMs", fmt(cpu, 0))
    mac("pSpeedupKit", fmt(cpu / med[0], 0))
    mac("pSpeedupBest", fmt(cpu / min(med.values()), 0))
    mac("pSpeedupGpu", fmt(med[0] / min(med.values()), 1))
    mac("pBestVariant", str(min(med, key=med.get)))

    for r in qkv:
        name = {"qkv_fused_1gemm": "qFused", "qkv_fused_copies": "qFusedCopies",
                "qkv_serial_3gemm": "qSerial", "qkv_streams_3gemm": "qStreams"}[r["config"]]
        mac(name, fmt(float(r["median"]), 1))
        mac(name + "Min", fmt(float(r["min"]), 1))
        mac(name + "Max", fmt(float(r["max"]), 1))

    # Kernel verdicts by the same rule as the pipeline: "faster" only if the
    # median is below the other's minimum, "slower" if the other's median is
    # below this one's minimum, else "equal". Macro: k<Op><a>vs<b><Warm|Cold>.
    def kverdict(op, a, b, mode):
        ra, rb = krow(op, a, mode), krow(op, b, mode)
        if float(ra["median_ms"]) < float(rb["min_ms"]):
            return "faster"
        if float(rb["median_ms"]) < float(ra["min_ms"]):
            return "slower"
        return "equal"
    for op in OPS:
        versions = sorted({int(r["version"]) for r in kern if r["op"] == op})
        key = OP_LABEL[op].replace("GELU", "Gelu")
        for a in versions:
            for b in versions:
                if a != b:
                    for mode in ("warm", "cold"):
                        mac(f"k{key}{'ABCD'[a-1]}vs{'ABCD'[b-1]}{mode.capitalize()}", kverdict(op, a, b, mode))

    # Yardstick: the four GEMMs' FLOPs at the L4's peak FP32 rate (30.3 TFLOPS,
    # NVIDIA L4 product page). Sizes from block_forward.cu: rows 1024, C 256, FFN 1024.
    rows_, c_, ffn_ = 1024, 256, 1024
    flops = 2 * rows_ * c_ * (3 * c_) + 2 * rows_ * c_ * c_ + 2 * rows_ * c_ * ffn_ + 2 * rows_ * ffn_ * c_
    mac("gemmGflop", fmt(flops / 1e9, 2))
    mac("gemmFloorUs", fmt(flops / 30.3e12 * 1e6, 0))
    mac("passOverFloor", fmt(min(med.values()) * 1000 / (flops / 30.3e12 * 1e6), 1))
    if qkv:
        qf = float([r for r in qkv if r["config"] == "qkv_fused_1gemm"][0]["median"])
        mac("qFusedTflops", fmt(2 * rows_ * c_ * 3 * c_ / (qf * 1e-6) / 1e12, 1))
        mac("qFusedPctPeak", fmt(100 * 2 * rows_ * c_ * 3 * c_ / (qf * 1e-6) / 30.3e12, 0))
        qrow = {r["config"]: r for r in qkv}
        st, fc = qrow["qkv_streams_3gemm"], qrow["qkv_fused_copies"]
        mac("qStreamsVsCopies", "faster" if float(st["median"]) < float(fc["min"]) else
            ("slower" if float(fc["median"]) < float(st["min"]) else "equal"))

    # Derived numbers the text uses (each from the rows above).
    q = {r["config"]: float(r["median"]) for r in qkv}
    if "qkv_fused_copies" in q:
        mac("qCopies", fmt(q["qkv_fused_copies"] - q["qkv_fused_1gemm"], 0))
    att = lambda v: float(krow("attention", v, "warm")["median_ms"]) * 1000
    ln = lambda v: float(krow("layernorm", v, "warm")["median_ms"]) * 1000
    mac("kAttentionSaved", fmt(att(1) - att(2), 0))
    mac("kLayerNormSavedTwice", fmt(2 * (ln(1) - ln(2)), 0))   # the block runs LayerNorm twice
    mac("pBSaved", fmt((med[0] - med[1]) * 1000, 0))

    with open(os.path.join(OUT, "numbers.tex"), "w") as f:
        f.write(f"% Generated by scripts/plots.py from results/*.csv (sha {sha}). Do not edit.\n")
        for k in sorted(macros):
            f.write(f"\\newcommand{{\\{k}}}{{{macros[k]}}}\n")
    print(f"sha {sha} on {node}: wrote {len(macros)} macros and 3 data files to {OUT}")


if __name__ == "__main__":
    main()
