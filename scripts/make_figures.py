"""Report figures from saved results (results/ -> figures/).

Every figure is drawn at the size it is printed in the report (text width 5.5 in), so the font sizes below
(8-9 pt) are the printed sizes. Style: one fixed colour per method, light grid, blue heatmaps with the values
written in the cells, descriptive titles and axis labels. Each figure is skipped if its inputs are missing.

    python scripts/make_figures.py
"""
from __future__ import annotations

import json
import statistics as S
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap, SymLogNorm  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pa4.common import read_jsonl  # noqa: E402

R, F = Path("results"), Path("figures")
W = 5.5  # NeurIPS text width in inches
# fixed method colours (blue, orange-red, green, gold, pink, purple), always used in this order
C = ["#2f74c0", "#e4572e", "#17a77a", "#e8a317", "#d6609c", "#7b5ea7"]
GREY = "0.35"
BLUES = "Blues"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.fontsize": 8, "legend.frameon": True, "legend.framealpha": 0.92, "legend.edgecolor": "0.8",
    "legend.fancybox": False, "legend.borderpad": 0.3, "legend.handlelength": 1.6, "legend.labelspacing": 0.25,
    "axes.linewidth": 0.6, "axes.edgecolor": "0.25", "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "axes.grid": True, "grid.color": "0.88", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "lines.linewidth": 1.3, "lines.markersize": 3.5, "figure.dpi": 150, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "figure.constrained_layout.use": True,
    "figure.constrained_layout.h_pad": 0.02, "figure.constrained_layout.w_pad": 0.03,
})
made = []


def save(fig, name):
    F.mkdir(exist_ok=True)
    fig.savefig(F / f"{name}.png")
    plt.close(fig)
    made.append(name)


def jl(p):
    return json.loads(Path(p).read_text())


PLAIN = FuncFormatter(lambda v, _: f"{v:g}")  # 0.5, 2, 40 instead of 5x10^-1


def plain_log_y(ax):
    ax.yaxis.set_major_formatter(PLAIN)
    ax.yaxis.set_minor_formatter(NullFormatter())


def title(ax, letter, text):
    ax.set_title(f"({letter}) {text}", loc="left", pad=3)


def heat(ax):
    """Heatmaps: no grid, full frame, no tick marks."""
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(True)
    ax.tick_params(length=0)


# ================================================================================== Task 1
def t1_p3_sensitivity():
    p = R / "task1/sensitivity/prune_probes.json"
    if not p.exists():
        return
    pr = jl(p)
    grid = pr["grid"]
    mat = [[d for _, d in c] for c in pr["curves"]]
    fig, axs = plt.subplots(1, 3, figsize=(W, 1.9), gridspec_kw={"width_ratios": [1.35, 1, 1]})
    ax = axs[0]
    im = ax.imshow([list(r) for r in zip(*mat)], aspect="auto", cmap=BLUES, origin="lower",
                   norm=SymLogNorm(linthresh=1e-3, vmin=0, vmax=max(max(r) for r in mat)))
    heat(ax)
    ax.set_yticks(range(len(grid)), [f"{g:.2f}" for g in grid])
    ax.set_xticks([0, 9, 18, 27])
    ax.set_xlabel("Transformer block")
    ax.set_ylabel("Sparsity of this block")
    title(ax, "a", "Wanda probe: $\\Delta$NLL")
    cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.06)
    cb.ax.tick_params(labelsize=8, length=2)
    cb.outline.set_linewidth(0.5)
    axs[1].plot(pr["owl_ratio"], color=C[0], marker="o", markersize=2)
    axs[1].set_xlabel("Transformer block")
    axs[1].set_xticks([0, 9, 18, 27])
    axs[1].set_ylabel("Outlier ratio")
    title(axs[1], "b", "OWL outlier ratio")
    for i, t in enumerate(("0.50", "0.75")):
        q = R / f"task1/sensitivity/p3_choice_{t}.json"
        if q.exists():
            ch = jl(q)
            axs[2].plot(ch["s_block"], color=C[i], marker="o", markersize=2,
                        label=f"{int(float(t) * 100)}% (" + ("OWL" if ch["rule"] == "linear" else "probe") + ")")
    axs[2].set_xlabel("Transformer block")
    axs[2].set_xticks([0, 9, 18, 27])
    axs[2].set_ylabel("Assigned sparsity")
    axs[2].set_ylim(0.15, 0.95)
    title(axs[2], "c", "Chosen P3 sparsity")
    axs[2].legend(loc="lower center")
    save(fig, "t1_p3_sensitivity_allocation")


def t1_q3_sensitivity():
    p = R / "task1/sensitivity/quant_probes_projection.json"
    if not p.exists():
        return
    pq = jl(p)
    projs = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    short = ["q", "k", "v", "o", "gate", "up", "down"]
    nl = 1 + max(int(u["key"].split(".")[0]) for u in pq["units"])
    d3 = [[0.0] * nl for _ in projs]
    for u in pq["units"]:
        i, n = u["key"].split(".")
        d3[projs.index(n)][int(i)] = max(u["dnll"]["3"], 0)
    panels = [("3-bit AWQ probe: $\\Delta$NLL", d3, "dnll")]
    for b in ("int4", "int3"):
        q = R / f"task1/sensitivity/q3_choice_{b}.json"
        if q.exists():
            m = [[float("nan")] * nl for _ in projs]
            for k, bits in jl(q)["bits"].items():
                i, n = k.split(".")
                for nn in (projs if n == "block" else [n]):
                    m[projs.index(nn)][int(i)] = bits
            panels.append((f"Q3 bits, {b.upper()} budget", m, "bits"))
    fig, axs = plt.subplots(1, len(panels), figsize=(W, 1.65), sharey=True)
    bcmap = ListedColormap(["#deebf7", "#9ecae1", "#4292c6", "#08306b"])
    bnorm = BoundaryNorm([1.5, 2.5, 3.5, 6, 9], bcmap.N)
    for k, (ax, (t, m, kind)) in enumerate(zip(axs, panels)):
        if kind == "dnll":
            im = ax.imshow(m, aspect="auto", cmap=BLUES, norm=SymLogNorm(linthresh=1e-3, vmin=0))
        else:
            im = ax.imshow(m, aspect="auto", cmap=bcmap, norm=bnorm)
        heat(ax)
        ax.set_yticks(range(len(short)), short)
        ax.set_xticks([0, 9, 18, 27])
        ax.set_xlabel("Transformer block")
        title(ax, "def"[k], t)
        if kind == "dnll":
            cb = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.06, ticks=[0, 1e-3, 1e-2, 1e-1])
            cb.ax.tick_params(labelsize=8, length=2)
            cb.outline.set_linewidth(0.5)
    axs[0].set_ylabel("Projection")
    if len(panels) > 1:
        cb = fig.colorbar(im, ax=list(axs[1:]), pad=0.02, fraction=0.04, ticks=[2, 3, 4.75, 7.5])
        cb.ax.set_yticklabels(["2", "3", "4", "8"])
        cb.ax.tick_params(labelsize=8, length=0)
        cb.outline.set_linewidth(0.5)
        cb.set_label("bits", labelpad=1)
    save(fig, "t1_q3_sensitivity_allocation")


LABELLED = {"P1_magnitude_0.75": ("mag. 75%", -3, "right"), "P2_wanda_0.75": ("Wanda 75%", -3, "right"),
            "P3_nonuniform_0.75": ("P3 75%", -3, "right"), "Q1_rtn_int8": ("INT8", 3, "left")}


def t1_storage_calibration():
    p = R / "task1/summary.json"
    if not p.exists():
        return
    rows = {r["condition"]: r for r in jl(p)["table"]}
    base = rows["baseline"]
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.0))
    groups = [("Pruning (sparse-16 storage)", [("P1 magnitude", "P1_magnitude_", ("0.25", "0.50", "0.75")),
                                                ("P2 Wanda", "P2_wanda_", ("0.25", "0.50", "0.75")),
                                                ("P3 nonuniform", "P3_nonuniform_", ("0.50", "0.75")),
                                                ("Wanda 2:4", "P2_wanda_", ("nm24",))]),
              ("Quantization (packed)", [("Q1 RTN", "Q1_rtn_int", ("8", "4", "3")),
                                         ("Q2 AWQ", "Q2_awq_int", ("8", "4", "3")),
                                         ("Q3 mixed", "Q3_mixed_int", ("4budget", "3budget"))])]
    marks = ["o", "s", "^", "D"]
    for k, (ax, (t, series)) in enumerate(zip(axs, groups)):
        for i, (lab, pre, tags) in enumerate(series):
            pts = [(rows[pre + g]["storage_bytes"] / 2**20, rows[pre + g]["wikitext2_ppl"]) for g in tags if pre + g in rows]
            if pts:
                ax.plot(*zip(*pts), marker=marks[i], color=C[i], label=lab, linestyle="-" if len(pts) > 1 else "none")
        ax.axhline(base["wikitext2_ppl"], color=GREY, linestyle="--", linewidth=0.8)
        if k == 0:
            ax.set_yscale("log")
        ax.set_xlabel("Packed storage (MiB)")
        title(ax, "ab"[k], t)
        ax.legend(loc="upper right")
    axs[0].set_ylabel("WikiText-2 perplexity")
    axs[1].text(0.97, 0.3, "dashed: FP16\n(16.1 at 2,944 MiB)", transform=axs[1].transAxes, fontsize=8, color=GREY, ha="right")
    pts = []
    for r in jl(p)["table"]:
        f = R / "task1" / r["condition"] / "projections.jsonl"
        if f.exists() and r["condition"] != "baseline":
            rel = [x["calib_output_error"]["rel_err"] for x in read_jsonl(f) if "calib_output_error" in x]
            if rel:
                pts.append((r["condition"], S.median(rel), r["wikitext2_ppl"]))
    ax = axs[2]
    for i, (lab, key, mk) in enumerate((("pruning", "P", "o"), ("quant.", "Q", "s"))):
        sub = [x for x in pts if x[0].startswith(key)]
        ax.scatter([x[1] for x in sub], [x[2] for x in sub], color=C[i], marker=mk, s=12, label=lab, zorder=3)
        for n, x, y in sub:
            if n in LABELLED:
                txt, dx, ha = LABELLED[n]
                ax.annotate(txt, (x, y), fontsize=8, xytext=(dx, 3 if ha == "left" else 0), textcoords="offset points",
                            ha=ha, va="bottom" if ha == "left" else "center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Median calibration error")
    ax.set_xlim(1e-5, 0.6)
    ax.set_xticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
    ax.xaxis.set_minor_formatter(NullFormatter())
    title(ax, "c", "Calibration vs held-out")
    ax.legend(loc="upper left", handletextpad=0.2, borderaxespad=0.3)
    save(fig, "t1_storage_calibration")


# ================================================================================== Task 2A
def t2a():
    p = R / "task2a/bench.jsonl"
    if not p.exists():
        return
    rows = [r for r in read_jsonl(p) if r["status"] == "ok"]
    meths = [("dense", "dense"), ("tiled_b128", "tiled (Python)"), ("sdpa_math", "SDPA math"), ("sdpa_default", "SDPA mem.-efficient")]
    marks = ["o", "s", "^", "D"]
    fig, axs = plt.subplots(1, 2, figsize=(W, 1.85))
    for i, (m, lab) in enumerate(meths):
        sub = sorted((r for r in rows if r["method"] == m and r["dtype"] == "float16"), key=lambda r: r["L"])
        Ls = [r["L"] for r in sub]
        axs[0].plot(Ls, [r["fwd_bwd"]["median"] for r in sub], marker=marks[i], color=C[i], label=lab)
        axs[1].plot(Ls, [r["fwd_bwd_mem"]["peak_allocated_MiB"] for r in sub], marker=marks[i], color=C[i], label=lab)
    for k, (ax, yl, t) in enumerate(((axs[0], "Forward+backward time (ms)", "Time vs sequence length"),
                                     (axs[1], "Peak allocated memory (MiB)", "Memory vs sequence length"))):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks([256, 512, 1024, 2048, 4096, 8192], ["256", "512", "1k", "2k", "4k", "8k"])
        ax.minorticks_off()
        ax.set_xlabel("Sequence length $L$")
        ax.set_ylabel(yl)
        title(ax, "ab"[k], t)
    axs[1].set_ylim(top=1.2e5)  # headroom so the legend does not cover the curves
    axs[1].legend(loc="upper left")
    save(fig, "t2a_latency_memory")


# ================================================================================== Task 2B
def t2b_overview():
    """(a) dev curves at K=16 for every mechanism; (b)-(f) test accuracy by distance bin and evaluated K."""
    base = R / "task2b"
    if not base.exists():
        return
    runs = [("dense_mixed_K16", "dense"), ("window_mixed_K16", "window $W$=64"), ("linear_mixed_K16", "linear (ELU+1)"),
            ("localdil_mixed_K16", "local+dilated"), ("linear_curric_K16", "linear + $K$ curriculum")]
    fig = plt.figure(figsize=(W, 2.5))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.45, 1, 1, 1])
    ax = fig.add_subplot(gs[:, 0])
    handles = []
    for i, (run, lab) in enumerate(runs):
        seeds = sorted((base / run).glob("seed*/dev_curve.jsonl"))
        if not seeds:
            continue
        curves = [read_jsonl(s) for s in seeds]
        xs = [r["update"] for r in curves[0]]
        for cv in curves:
            ax.plot(xs, [r["acc"] for r in cv], color=C[i], linewidth=0.6, alpha=0.45)
        h, = ax.plot(xs, [S.mean(cv[j]["acc"] for cv in curves) for j in range(len(xs))], color=C[i], marker="o",
                     markersize=2.5, label=lab)
        handles.append(h)
    ax.axhline(1 / 64, color=GREY, linestyle=":", linewidth=0.8)
    ax.set_xlabel("Optimizer update")
    ax.set_xticks([0, 1500, 3000, 4500])
    ax.set_xlim(0, 4700)
    ax.set_ylabel("Development accuracy ($K$=16)")
    ax.set_ylim(-0.02, 1.04)
    title(ax, "a", "Learning curves, $K$=16")
    hm = [("dense_mixed_K16", "Dense"), ("window_near_K16", "Window"), ("linear_mixed_K16", "Linear"),
          ("localdil_mixed_K4", "Local+dil."), ("linear_curric_K16", "Lin.+curric.")]
    bins = ["[0,32)", "[32,64)", "[64,128)", "[128,256)"]
    slots = [(0, 1), (0, 2), (0, 3), (1, 1), (1, 2)]
    for k, ((run, lab), (r_, c_)) in enumerate(zip(hm, slots)):
        files = sorted((base / run).glob("seed*/test_summary.json"))
        if not files:
            continue
        ss = [jl(f) for f in files]
        m = [[S.mean(x["acc"] for s in ss for x in s["distance_bins"]
                     if x["K"] == K and x["regime"] == "mixed" and x["bin"] == b) for b in bins] for K in (4, 8, 16)]
        a = fig.add_subplot(gs[r_, c_])
        a.imshow(m, cmap=BLUES, vmin=0, vmax=1.15, aspect="auto")
        heat(a)
        for i in range(3):
            for j in range(4):
                a.text(j, i, f"{m[i][j]:.2f}", ha="center", va="center", fontsize=7.5,
                       color="white" if m[i][j] > 0.6 else "black")
        a.set_xticks(range(4), ["0", "32", "64", "128"], fontsize=8)
        a.set_yticks(range(3), ["4", "8", "16"], fontsize=8)
        a.tick_params(pad=1.5)
        a.set_title(f"({'bcdef'[k]}) {lab}", loc="left", fontsize=8.5, pad=2)
        if c_ == 1:
            a.set_ylabel("evaluated $K$", fontsize=8, labelpad=1)
        if r_ == 1 or (r_, c_) == (0, 3):
            a.set_xlabel("distance (bin start)", fontsize=8, labelpad=1)
    lg = fig.add_subplot(gs[1, 3])
    lg.axis("off")
    lg.legend(handles=handles, loc="center", fontsize=8, title="mean of 3 seeds", title_fontsize=8)
    save(fig, "t2b_overview")


def t2b_all_curves():
    """Appendix: every trained MQAR model, dev accuracy (top) and smoothed training loss (bottom), all seeds."""
    base = R / "task2b"
    if not base.exists():
        return
    groups = [("Dense", ["dense_mixed_K4", "dense_mixed_K8", "dense_mixed_K16", "dense_near_K16"]),
              ("Window $W$=64", ["window_near_K4", "window_near_K8", "window_near_K16", "window_mixed_K16"]),
              ("Linear (ELU+1)", ["linear_mixed_K4", "linear_mixed_K8", "linear_mixed_K16", "linear_curric_K16"]),
              ("Local + dilated", ["localdil_mixed_K4", "localdil_mixed_K16"])]
    nice = lambda r: r.split("_")[1].replace("curric", "curric.") + ", $K$=" + r.split("_K")[1]  # noqa: E731
    fig, axs = plt.subplots(2, 4, figsize=(W, 4.45), sharex=True)
    for g, (t, runs) in enumerate(groups):
        for i, run in enumerate(runs):
            for k, sd in enumerate(sorted((base / run).glob("seed*"))):
                dv = read_jsonl(sd / "dev_curve.jsonl")
                axs[0, g].plot([r["update"] for r in dv], [r["acc"] for r in dv], color=C[i], linewidth=0.8,
                               marker="o", markersize=1.8, label=nice(run) if k == 0 else None)
                tr = read_jsonl(sd / "curve.jsonl")
                ys = [r["loss"] for r in tr]
                idx = range(0, len(ys), 25)
                axs[1, g].plot([tr[j]["update"] for j in idx], [S.mean(ys[max(0, j - 100):j + 1]) for j in idx],
                               color=C[i], linewidth=0.7)
        title(axs[0, g], "abcd"[g], t)
        axs[0, g].axhline(1 / 64, color=GREY, linestyle=":", linewidth=0.8)
        axs[0, g].set_ylim(-0.02, 1.04)
        axs[1, g].set_xlabel("Optimizer update")
        axs[1, g].set_xticks([0, 1500, 3000, 4500])
        axs[1, g].set_yscale("log")
        plain_log_y(axs[1, g])
        lo, hi = axs[1, g].get_ylim()
        if hi / lo < 100:
            axs[1, g].yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        axs[1, g].legend(*axs[0, g].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, -0.24), fontsize=8)
    axs[0, 0].set_ylabel("Development accuracy")
    axs[1, 0].set_ylabel("Training loss (100-update mean)")
    save(fig, "t2b_all_learning_curves")


# ================================================================================== Task 2C
def t2c():
    p = R / "task2c/cases.jsonl"
    if not p.exists():
        return
    rows = read_jsonl(p)
    meths = ["fp16", "evict_recent", "evict_qaware", "int4_token", "int4_kchan", "hybrid"]
    names = ["FP16", "sink+\nrecent", "question-\naware", "INT4\ntoken-K", "INT4\nchan.-K", "hybrid"]
    fig, ax = plt.subplots(figsize=(3.6, 1.75))
    w = 0.27
    for k, ps in enumerate(["start", "middle", "end"]):
        vals = [100 * S.mean(r["exact_match"] for r in rows if r["method"] == m and r["position"] == ps) for m in meths]
        xs = [i + (k - 1) * w for i in range(len(meths))]
        ax.bar(xs, vals, width=w * 0.92, color=C[k], label=("evidence at " if k == 0 else "at ") + ps)
        for x, v in zip(xs, vals):
            if v == 0:
                ax.text(x, 2, "0", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(meths)), names, fontsize=8)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Exact-match retrieval (%)")
    ax.set_ylim(0, 105)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.0, handlelength=1.2, frameon=False)
    save(fig, "t2c_exact_match_by_position")


# ================================================================================== Task 3
def t3_overview():
    p = R / "task3/summary.json"
    upd = sorted((R / "task3/distill").glob("*_s*/updates.jsonl"))
    if not p.exists() or not upd:
        return
    s = jl(p)
    fig = plt.figure(figsize=(W, 2.95))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], width_ratios=[1.25, 1])
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
    # (a) distillation loss
    ax = axs[0]
    w = 25
    for i, f in enumerate(upd):
        u = read_jsonl(f)
        xs = [x["teacher_scored_tokens_cum"] / 1000 for x in u]
        ys = [x["mean_kl"] for x in u]
        meth, seed = f.parent.name.split("_s")
        ax.plot(xs, [S.mean(ys[max(0, j - w + 1):j + 1]) for j in range(len(ys))], color=C[i],
                linestyle="-" if meth == "off" else "--", label=f"{meth}-{seed}")
    ax.set_xlabel("Teacher-scored tokens (thousands)")
    ax.set_ylabel("Forward KL per token")
    ax.set_ylim(0.07, 0.33)
    title(ax, "a", "Distillation loss (25-update mean)")
    ax.legend(loc="upper right", ncol=2, columnspacing=0.8)
    # (b) expected vs measured acceptance
    ax = axs[1]
    ea = [r for r in s.get("expected_vs_measured_acceptance", []) if r["workload"] != "all"
          and r["expected_accept_target_prefix_banks"] is not None]
    for i, g in enumerate(sorted({r["gamma"] for r in ea})):
        sub = [r for r in ea if r["gamma"] == g]
        ax.scatter([r["expected_accept_target_prefix_banks"] for r in sub], [r["measured_accepted_over_examined"] for r in sub],
                   color=C[i], marker="os"[i], s=10, label=f"$\\gamma$={g}", zorder=3)
    vals = [r["expected_accept_target_prefix_banks"] for r in ea] + [r["measured_accepted_over_examined"] for r in ea]
    lo, hi = min(vals) - 0.01, min(1.0, max(vals) + 0.01)
    ax.plot([lo, hi], [lo, hi], color=GREY, linestyle="--", linewidth=0.8)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Expected acceptance $1-$TV")
    ax.set_ylabel("Measured acceptance")
    title(ax, "b", "Prefix banks vs measured")
    ax.legend(loc="upper left")
    # (c) time decomposition, all five timed parts
    ax = axs[2]
    sp = sorted(s.get("speculative", []), key=lambda r: (r["gamma"], r["draft"] != "original", r["draft"]))
    parts = ["prefill", "draft", "verify", "accept", "rollback"]
    left = [0.0] * len(sp)
    for k, part in enumerate(parts):
        v = [r["time_decomposition_ms_mean"][part] for r in sp]
        ax.barh(range(len(sp)), v, left=left, color=C[k], height=0.75, label=part)
        left = [a + b for a, b in zip(left, v)]
    ax.set_yticks(range(len(sp)), [f"{r['draft'].replace('_s', '-')} $\\gamma$={r['gamma']}" for r in sp], fontsize=8)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.invert_yaxis()
    ax.set_xlabel("Mean time per request (ms, 64-token cap)")
    ax.set_xlim(0, max(left) * 1.02)
    title(ax, "c", "Speculative decoding time per request")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, handlelength=1.2)
    save(fig, "t3_overview")


if __name__ == "__main__":
    for fn in (t1_p3_sensitivity, t1_q3_sensitivity, t1_storage_calibration, t2a, t2b_overview, t2b_all_curves, t2c, t3_overview):
        try:
            fn()
        except Exception as e:  # noqa: BLE001 - one broken figure must not stop the others
            print(f"[skip] {fn.__name__}: {type(e).__name__}: {e}")
    print("made:", ", ".join(made))
