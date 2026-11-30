"""Write the report's appendix tables (LaTeX) straight from results/, so every number traces to a file.

    python scripts/make_report_tables.py [--hf-cache ~/.cache/huggingface/datasets]

Outputs report/tables/*.tex. HellaSwag/GSM8K texts for the qualitative tables are read from the local
Hugging Face cache (same revisions as results/local_source_revisions.json) when available.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import math
import os
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = ROOT / "report" / "tables"
MIB = 1024 ** 2


def jl(p):
    p = Path(p)
    op = gzip.open if p.suffix == ".gz" else open
    with op(p, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def js(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def tex(s: str, n: int | None = None) -> str:
    s = str(s).replace("\n", " ").replace("\r", " ")
    if n is not None and len(s) > n:
        s = s[: n - 3].rstrip() + "..."
    rep = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$", "&": r"\&", "#": r"\#",
           "^": r"\^{}", "_": r"\_", "%": r"\%", "~": r"\~{}"}
    return "".join(rep.get(c, c) for c in s)


def f(x, d=2):
    if x is None:
        return "--"
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return "--"
    if abs(x) >= 1e5:
        return f"{x:.2e}".replace("e+0", "e").replace("e+", "e")
    return f"{x:,.{d}f}"


def sg(x, d=2):
    return ("+" if x >= 0 else "$-$") + f"{abs(x):,.{d}f}"


def ci(c, d=2):
    return "{\\scriptsize[" + f"{c[0]:.{d}f}".replace("-", "$-$") + ", " + f"{c[1]:.{d}f}".replace("-", "$-$") + "]}"


READABLE = [  # run/file identifiers -> the names used in the report text
    (r"student\\_(off|on)\\_s(\d+)", r"student \1-\2 rollouts"),
    (r"unmerged\\_(off|on)\\_s(\d+)", r"\1-\2 (unmerged)"),
    (r"\b(off|on)\\_s(\d+)", r"\1-\2"),
    (r"exact\\_spec\\_original\\_gamma4", r"exact spec.\\ ($\\gamma{=}4$)"),
    (r"original\\_draft", "original draft"),
    (r"linear\\_curric K(\d+)", r"Linear + curriculum, $K{=}\1$"),
    (r"(dense|window|linear|localdil)\\_(mixed|near) K(\d+)",
     lambda m: {"dense": "Dense", "window": "Window", "linear": "Linear", "localdil": "Local+dilated"}[m.group(1)]
     + f", {m.group(2)}, $K{{={m.group(3)}}}$"),
    (r"tiled\\_b(\d+)", r"tiled (block \1)"),
    (r"sdpa\\_default", "SDPA default"),
    (r"\\tiny\b", lambda m: "\\scriptsize"),
]


def readable(s):
    for pat, rep in READABLE:
        s = re.sub(pat, rep, s)
    return s


def table(name, caption, label, colspec, header, rows, size="\\scriptsize", resize=True, note=None):
    if size == "\\tiny":  # nothing below scriptsize, so every table stays readable in print
        size = "\\scriptsize"
    body = readable("\n".join(" & ".join(r) + " \\\\" if isinstance(r, (list, tuple)) else r for r in rows))
    caption = readable(caption)
    tab = f"\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{header} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}"
    if resize:
        # shrink only when wider than the text; never enlarge small tables
        tab = "\\begin{adjustbox}{max width=\\linewidth}\n" + tab + "\n\\end{adjustbox}"
    s = (f"\\begin{{table}}[!htbp]\n\\centering\n\\caption{{{caption}}}\n\\label{{{label}}}\n{size}\n{tab}\n"
         + (f"\n\\smallskip\n\\begin{{minipage}}{{\\linewidth}}\\scriptsize\\raggedright {note}\\end{{minipage}}\n" if note else "")
         + "\\end{table}\n")
    (OUT / f"{name}.tex").write_text(s, encoding="utf-8")
    print("wrote", name)


def arrow_rows(cache, pattern):
    try:
        import pyarrow as pa
    except ImportError:
        return None
    hits = glob.glob(os.path.join(os.path.expanduser(cache), pattern), recursive=True)
    if not hits:
        return None
    with open(hits[0], "rb") as fh:
        return pa.ipc.open_stream(fh).read_all().to_pylist()


# ============================================================================== Task 1
T1_ORDER = ["baseline", "P1_magnitude_0.25", "P1_magnitude_0.50", "P1_magnitude_0.75", "P2_wanda_0.25",
            "P2_wanda_0.50", "P2_wanda_0.75", "P3_nonuniform_0.50", "P3_nonuniform_0.75", "P2_wanda_nm24",
            "Q1_rtn_int8", "Q1_rtn_int4", "Q1_rtn_int3", "Q2_awq_int8", "Q2_awq_int4", "Q2_awq_int3",
            "Q3_mixed_int4budget", "Q3_mixed_int3budget"]
T1_NAME = {"baseline": "FP16 baseline", "P2_wanda_nm24": "Wanda 2:4", "Q3_mixed_int4budget": "Q3 $\\le$INT4 budget",
           "Q3_mixed_int3budget": "Q3 $\\le$INT3 budget"}


def t1_name(c):
    if c in T1_NAME:
        return T1_NAME[c]
    a, m, b = c.split("_")
    return f"{a} {m} {b if a.startswith('Q') else str(int(float(b) * 100)) + '\\%'}".replace("int", "INT")


def hs(c):
    return jl(R / "task1" / c / "hellaswag.jsonl.gz")


def task1(cache):
    base = js(R / "task1/baseline/eval.json")
    bhs = hs("baseline")
    rows = []
    for c in T1_ORDER:
        e = js(R / "task1" / c / "eval.json")
        sto = js(R / "task1" / c / "storage.json") if (R / "task1" / c / "storage.json").exists() else None
        h = hs(c)
        n = len(h)
        an = sum(r["acc_norm"] for r in h) / n
        dn = 100 * (an - sum(r["acc_norm"] for r in bhs[:n]) / n)
        bud = "--"
        if c == "baseline":
            bud, mib = "dense", 3087428608 / MIB
        elif sto and "achieved_sparsity" in sto:
            bud = f"{sto['eligible_nonzeros'] / sto['eligible_params']:.4f} nz"
            mib = sto["total_bytes"] / MIB
        elif sto:
            bud = f"{sto['effective_bits_per_eligible_weight']:.3f} b/w"
            mib = sto["total_bytes"] / MIB
        assert e["wikitext2"]["N_scored"] == 50000 and e["c4"]["N_scored"] == 50000
        rows.append([t1_name(c), bud, f(mib, 0),
                     f(e["wikitext2"]["mean_nll"], 4), f(e["wikitext2"]["ppl"]),
                     "--" if c == "baseline" else sg(e["wikitext2"]["ppl"] - base["wikitext2"]["ppl"]),
                     f(e["c4"]["mean_nll"], 4), f(e["c4"]["ppl"]),
                     "--" if c == "baseline" else sg(e["c4"]["ppl"] - base["c4"]["ppl"]),
                     str(n), f(100 * sum(r["acc"] for r in h) / n, 1), f(100 * an, 1),
                     "--" if c == "baseline" else sg(dn, 1)])
    table("t1_full", "Task~1, every condition (Qwen2.5-1.5B base). Perplexity on $N{=}50{,}000$ scored tokens per suite "
          "(WikiText-2 test, C4 validation; 512-token windows, first token of each document excluded); $\\Delta$ is "
          "the change from FP16. HellaSwag (validation, zero-shot, four endings scored by conditional log-likelihood; "
          "acc\\_norm divides by ending character length) on all 2{,}000 IDs or the first 512; $\\Delta$ acc\\_norm in "
          "points against FP16 on the same items. Budget: nonzero fraction of eligible weights (pruning) or effective "
          "bits per eligible weight including scale/zero metadata (quantization). Storage: packed bytes including all "
          "metadata and the 233.5M FP16 non-eligible parameters (tied embedding counted once). "
          "Source: \\texttt{results/task1/*/eval.json}, \\texttt{storage.json}.", "tab:a_t1full",
          "llrrrrrrrrrrr", "Condition & Budget & MiB & WT2 NLL & WT2 PPL & $\\Delta$ & C4 NLL & C4 PPL & $\\Delta$ & HS $n$ & acc & acc\\_n & $\\Delta$ acc\\_n", rows)

    # paired bootstrap
    s = js(R / "task1/summary.json")
    rows = []
    for p in s["paired_bootstrap"]:
        w, c4 = p["wikitext2"], p["c4"]
        rows.append([f"{t1_name(p['b'])} $-$ {t1_name(p['a'])}", sg(w["ppl_diff"]), ci(w["ppl_diff_ci95"]),
                     sg(w["nll_diff"], 4), sg(c4["ppl_diff"]), ci(c4["ppl_diff_ci95"]),
                     str(p["hellaswag_acc"]["n"]), sg(p["hellaswag_acc"]["diff"], 2), ci(p["hellaswag_acc"]["ci95"]),
                     sg(p["hellaswag_acc_norm"]["diff"], 2), ci(p["hellaswag_acc_norm"]["ci95"])])
    table("t1_boot", "Task~1 paired 95\\% bootstrap intervals (10{,}000 resamples). Perplexity: resample whole fixed "
          "evaluation windows (437 WikiText-2, 177 C4) and recompute pooled token NLL before exponentiating. HellaSwag: "
          "resample examples; differences in points. Source: \\texttt{results/task1/summary.json}.", "tab:a_t1boot",
          "lrrrrrrrrrr", "Comparison & $\\Delta$WT2 & CI & $\\Delta$NLL & $\\Delta$C4 & CI & HS $n$ & $\\Delta$acc & CI & $\\Delta$acc\\_n & CI", rows)

    # per-projection calibration error + jaccard
    projs = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    conds = ["P1_magnitude_0.50", "P2_wanda_0.50", "P3_nonuniform_0.50", "P2_wanda_nm24", "P1_magnitude_0.75",
             "P2_wanda_0.75", "P3_nonuniform_0.75", "Q1_rtn_int4", "Q2_awq_int4", "Q3_mixed_int4budget",
             "Q1_rtn_int3", "Q2_awq_int3", "Q3_mixed_int3budget"]
    rows = []
    for c in conds:
        pr = jl(R / "task1" / c / "projections.jsonl")
        by = defaultdict(list)
        for p in pr:
            by[p["proj"]].append(p["calib_output_error"]["rel_err"])
        allv = [p["calib_output_error"]["rel_err"] for p in pr]
        rows.append([t1_name(c)] + [f(st.median(by[q]), 4) for q in projs] + [f(st.median(allv), 4), f(max(allv), 3)])
    for sp in ["0.25", "0.50", "0.75"]:
        pr = jl(R / "task1" / f"P2_wanda_{sp}" / "projections.jsonl")
        by = defaultdict(list)
        for p in pr:
            by[p["proj"]].append(p["jaccard_magnitude_vs_wanda"])
        rows.append([f"Jaccard(mag., Wanda) {int(float(sp) * 100)}\\%"] + [f(st.mean(by[q]), 3) for q in projs] + ["", ""])
    table("t1_projerr", "Task~1 per-projection relative calibration output error "
          "$\\operatorname{tr}(\\Delta W G \\Delta W^\\top)/\\operatorname{tr}(W G W^\\top)$ on the 128 calibration "
          "sequences (median over 28 blocks), and the mean Jaccard overlap of the magnitude and Wanda masks. "
          "Source: \\texttt{results/task1/*/projections.jsonl}.", "tab:a_t1proj",
          "lrrrrrrrrr", "Condition / statistic & q & k & v & o & gate & up & down & median & max", rows)

    # selection grids
    rows = []
    sel = {t: jl(R / f"task1/sensitivity/p3_selection_{t}.jsonl") for t in ("0.50", "0.75")}
    ch = {t: js(R / f"task1/sensitivity/p3_choice_{t}.json") for t in ("0.50", "0.75")}
    for a, b in zip(sel["0.50"], sel["0.75"]):
        key = f"{a['rule']}" + (f", {a['sensitivity']}" if a["sensitivity"] else "") + (f", $\\lambda{{=}}{a['lambda']}$" if a["rule"] == "linear" else "")
        mark = lambda r, t: "\\textbf{" + f(r["dev"]["ppl"]) + "}" if (r["rule"] == ch[t]["rule"] and r["sensitivity"] == ch[t]["sensitivity"] and r["lambda"] == ch[t]["lambda"]) else f(r["dev"]["ppl"])
        rows.append([key, mark(a, "0.50"), mark(b, "0.75")])
    table("t1_p3sel", "Task~1 P3 candidate allocations and their C4-development perplexity (separate 32-sequence "
          "manifest, 16{,}352 scored tokens); bold = selected (lowest among nonuniform candidates), fixed before any "
          "test evaluation. Source: \\texttt{results/task1/sensitivity/p3\\_selection\\_*.jsonl}.", "tab:a_t1p3",
          "lrr", "Rule, sensitivity & dev PPL @50\\% & dev PPL @75\\%", rows, resize=False)
    rows = []
    for b in ("int4", "int3"):
        c = js(R / f"task1/sensitivity/q3_choice_{b}.json")
        rows.append([b.upper(), "uniform (Q2 reference)", f(c["uniform_dev"]["ppl"], 3), "--", f(c["budget_bytes"] / MIB, 1)])
        for r in jl(R / f"task1/sensitivity/q3_selection_{b}.jsonl"):
            chosen = r["unit"] == c["unit"]
            rows.append([b.upper(), f"knapsack, {r['unit']}-level" + (" (= uniform)" if r["equals_uniform"] else ""),
                         ("\\textbf{" + f(r["dev"]["ppl"], 3) + "}") if chosen else f(r["dev"]["ppl"], 3),
                         f(r["predicted_sum_dnll"], 3), f(r["total_bytes"] / MIB, 1)])
    table("t1_q3sel", "Task~1 Q3 candidates on the C4 development set at the two packed-byte budgets (bold = selected: "
          "best non-uniform candidate). Predicted $\\sum\\Delta$NLL is the sum of isolated probe values. "
          "Source: \\texttt{results/task1/sensitivity/q3\\_*}.", "tab:a_t1q3", "llrrr",
          "Budget & Candidate & dev PPL & pred.\\ $\\sum\\Delta$NLL & MiB", rows, resize=False)

    # bit histogram + AWQ alpha
    rows = []
    for b in ("int4", "int3"):
        c = js(R / f"task1/sensitivity/q3_choice_{b}.json")
        byp = defaultdict(list)
        for k, v in c["bits"].items():
            byp[k.split(".")[1]].append(v)
        hist = defaultdict(int)
        for v in c["bits"].values():
            hist[v] += 1
        rows.append([f"Q3 {b.upper()} mean bits"] + [f(st.mean(byp[q]), 2) for q in projs] +
                    [", ".join(f"{k}b:{hist[k]}" for k in sorted(hist))])
    notes = []
    for b in ("int4", "int3"):
        a = jl(R / f"task1/Q2_awq_{b}/awq_scales.jsonl")
        byg = defaultdict(list)
        for r in a:
            byg[r["group"]].append(r["alpha"])
        gain = st.median([1 - r["sq_err"] / r["rtn_sq_err"] for r in a if r["rtn_sq_err"] > 0])
        notes.append(f"AWQ {b.upper()}: mean chosen $\\alpha$ " + ", ".join(f"{tex(g)} {st.mean(v):.2f}" for g, v in byg.items())
                     + f"; median calibration-error reduction over RTN per scale group {100 * gain:.0f}\\%")
    table("t1_bits", "Task~1 Q3 bit allocation: mean bits per projection type over the 28 blocks and the histogram of "
          "the 196 units. Source: \\texttt{q3\\_choice\\_*.json}, \\texttt{awq\\_scales.jsonl}.",
          "tab:a_t1bits", "lrrrrrrrl", "Allocation & q & k & v & o & gate & up & down & histogram", rows,
          note="; ".join(notes) + ". Scale groups: \\texttt{attn\\_in} (q/k/v, folded into the input RMSNorm), "
          "\\texttt{o\\_in} (folded into \\texttt{v} rows), \\texttt{mlp\\_in} (gate/up, folded into the post-attention "
          "RMSNorm), \\texttt{down\\_in} (folded into \\texttt{up} rows).")

    # resources
    res = js(R / "task1/resources.json")
    rows = []
    for k, lab in (("dense_fp16", "Dense FP16 baseline"), ("magnitude_0.50_executed_dense", "Magnitude 50\\% (zeros, dense kernels)")):
        v = res[k]
        rows.append([lab, f(v["prefill_512"]["median"], 1), f(v["prefill_2048"]["median"], 1),
                     f(v["decode_64_after_512"]["median"], 0), f(v["decode_64_after_512"]["per_token_ms"], 1),
                     f(v["prefill_2048"]["peak_allocated_MiB"], 0), str(v["reps"])])
    table("t1_res", "Task~1 measured latency on the T4 (ms, CUDA-synchronized, 2 warm-up + 5 timed repetitions, batch 1). "
          "No sparse or low-bit kernel is available, so every compressed model executes as dense FP16; the pruned model "
          "is shown as the representative measurement. Source: \\texttt{results/task1/resources.json}.", "tab:a_t1res",
          "lrrrrrr", "Execution & prefill 512 & prefill 2048 & decode 64 tok & ms/tok & peak MiB & reps", rows, resize=False)
    rows = []
    for c in T1_ORDER[1:]:
        e = js(R / "task1" / c / "eval.json")
        rows.append([t1_name(c), f(e.get("calibration_seconds"), 1), f(e.get("eval_seconds"), 1)])
    pp = js(R / "task1/sensitivity/prune_probes.json")
    qp = js(R / "task1/sensitivity/quant_probes_projection.json")
    qb = js(R / "task1/sensitivity/quant_probes_block.json")
    note = (f"One-time sensitivity probes: P3 {pp['total_seconds']:.0f}\\,s (OWL statistics {pp['stats_seconds']:.0f}\\,s); "
            f"Q3 projection-level {qp['seconds']:.0f}\\,s, block-level {qb['seconds']:.0f}\\,s.")
    half = (len(rows) + 1) // 2
    rows2 = [a + b for a, b in zip(rows[:half], rows[half:] + [["", "", ""]])]
    table("t1_time", "Task~1 compression/calibration and evaluation wall time per condition (s, T4). "
          "Source: \\texttt{results/task1/*/eval.json}.", "tab:a_t1time", "lrr|lrr",
          "Condition & calib.\\ s & eval s & Condition & calib.\\ s & eval s", rows2, note=note)

    # qualitative HellaSwag
    hsrows = arrow_rows(cache, "Rowan___hellaswag/**/hellaswag-validation.arrow")
    man = jl(ROOT.parent / "atml-pa4-datasets/data/public_manifests/hellaswag_val_ids.jsonl")
    cfg = ["baseline", "P1_magnitude_0.50", "P2_wanda_0.50", "P3_nonuniform_0.50", "Q2_awq_int3", "Q3_mixed_int3budget"]
    H = {c: hs(c) for c in cfg}
    rules = [("FP16, Wanda, P3 right; magnitude wrong", lambda i: H["baseline"][i]["acc_norm"] and not H["P1_magnitude_0.50"][i]["acc_norm"] and H["P2_wanda_0.50"][i]["acc_norm"] and H["P3_nonuniform_0.50"][i]["acc_norm"]),
             ("P2 right, P3 wrong", lambda i: H["P2_wanda_0.50"][i]["acc_norm"] and not H["P3_nonuniform_0.50"][i]["acc_norm"]),
             ("P3 right, P2 wrong", lambda i: H["P3_nonuniform_0.50"][i]["acc_norm"] and not H["P2_wanda_0.50"][i]["acc_norm"]),
             ("Q2-INT3 right, Q3-INT3 wrong", lambda i: H["Q2_awq_int3"][i]["acc_norm"] and not H["Q3_mixed_int3budget"][i]["acc_norm"]),
             ("every model wrong", lambda i: not any(H[c][i]["acc_norm"] for c in cfg))]
    rows = []
    for name, rule in rules:
        i = next(j for j in range(2000) if rule(j))
        idx = man[i]["row_index"]
        r = hsrows[idx] if hsrows else None
        if r is not None:
            assert int(r["label"]) == H["baseline"][i]["label"]
            ctx = tex(r["ctx"], 95)
            gold = tex(r["endings"][int(r["label"])], 60)
        else:
            ctx, gold = f"row {idx}", "--"
        L = "ABCD"
        preds = []
        for c in cfg:
            x = H[c][i]
            sc = [ll / cl for ll, cl in zip(x["loglik"], x["char_len"])]
            preds.append(L[x["pred_norm"]] + ("\\checkmark" if x["acc_norm"] else "") + f" {{\\tiny({sc[x['label']]:.2f})}}")
        rows.append([f"{i}", tex(name), f"{ctx} \\textit{{Gold {L[H['baseline'][i]['label']]}: {gold}}}"] + preds)
    table("t1_qual", "Task~1 qualitative HellaSwag cases (validation, rev.\\ 218ec52e). Selection rule fixed in advance: "
          "the first item in manifest order satisfying each pattern at 50\\% sparsity / INT3. Cells: acc\\_norm prediction "
          "(\\checkmark = correct) and, in brackets, the gold ending's length-normalized log-likelihood. "
          "Source: \\texttt{results/task1/*/hellaswag.jsonl.gz}.", "tab:a_t1qual",
          "rlp{6.2cm}llllll", "\\# & Pattern & Context and gold ending & FP16 & Mag.\\,50 & Wanda\\,50 & P3\\,50 & AWQ\\,3 & Q3\\,3", rows)


# ============================================================================== Task 2A
def task2a():
    b = jl(R / "task2a/bench.jsonl")
    rows = []
    for dt in ("float32", "float16"):
        for L in (256, 512, 1024, 2048, 4096, 8192):
            for m in ("dense", "tiled_b128", "sdpa_default"):
                r = next(x for x in b if x["dtype"] == dt and x["L"] == L and x["method"] == m)
                e = r.get("err_vs_dense_fp32") or {}
                rows.append([dt.replace("float", "FP"), str(L), tex(m), f(r["fwd"]["median"], 2), f(r["fwd_bwd"]["median"], 2),
                             f(r["fwd_mem"]["peak_allocated_MiB"], 0), f(r["fwd_bwd_mem"]["peak_allocated_MiB"], 0),
                             f(r["fwd_bwd_mem"]["peak_reserved_MiB"], 0),
                             f"{e['out']['max_abs']:.1e}" if e else "--", f"{e['dq']['max_abs']:.1e}" if e else "--",
                             f"{e['dk']['max_abs']:.1e}" if e else "--", f"{e['dv']['max_abs']:.1e}" if e else "--"])
            rows.append("\\addlinespace[1pt]")
    table("t2a_full", "Task~2A, every supported condition ($B{=}2$, $H{=}4$, $d{=}64$, causal; T4; median of 10 timed "
          "repetitions after warm-up). Errors are max-abs differences of the output and gradients from the FP32 dense "
          "reference (computed up to $L{=}4096$). \\texttt{sdpa\\_efficient} equals \\texttt{sdpa\\_default} (same "
          "dispatched kernel); \\texttt{sdpa\\_flash} and \\texttt{sdpa\\_cudnn} are unsupported at every shape. "
          "Source: \\texttt{results/task2a/bench.jsonl}.", "tab:a_t2afull", "lllrrrrrrrrr",
          "dtype & $L$ & method & F ms & F+B ms & F MiB & F+B MiB & F+B resv. & err out & err $dQ$ & err $dK$ & err $dV$", rows,
          size="\\tiny")
    # compact error-by-length table (required evidence: output and gradient error by dtype and sequence length)
    meths = [("float32", "tiled_b128"), ("float32", "sdpa_default"), ("float16", "dense"), ("float16", "tiled_b128"),
             ("float16", "sdpa_default")]
    rows = []
    for L in (256, 512, 1024, 2048, 4096):
        row = [str(L)]
        for dt, m in meths:
            e = next(x for x in b if x["dtype"] == dt and x["L"] == L and x["method"] == m)["err_vs_dense_fp32"]
            row += [f"{e['out']['max_abs']:.1e}", f"{max(e[k]['max_abs'] for k in ('dq', 'dk', 'dv')):.1e}"]
        rows.append(row)
    table("t2a_err", "Task~2A largest absolute error against the FP32 dense reference, by sequence length: output (out) "
          "and the largest of the $dQ$, $dK$, $dV$ errors (grad). FP32 dense is the reference itself; the reference is "
          "not computed at $L{=}8192$. Source: \\texttt{results/task2a/bench.jsonl}.", "tab:a_t2aerr", "r|rr|rr|rr|rr|rr",
          "& \\multicolumn{2}{c|}{FP32 tiled} & \\multicolumn{2}{c|}{FP32 SDPA} & \\multicolumn{2}{c|}{FP16 dense} & "
          "\\multicolumn{2}{c|}{FP16 tiled} & \\multicolumn{2}{c}{FP16 SDPA} \\\\\n$L$ & out & grad & out & grad & out & grad "
          "& out & grad & out & grad", rows)
    bk = jl(R / "task2a/backends.jsonl")
    rows = []
    for r in bk:
        rows.append([r["dtype"].replace("float", "FP"), tex(r["requested"]), "yes" if r["supported"] else "no",
                     {"efficient": "memory-efficient (CUTLASS)", "math": "math (unfused)"}.get(r.get("dispatched"), "none: no available kernel")
                     if r["supported"] else "none: no available kernel"])
    table("t2a_backend_short", "Task~2A SDPA backends on the T4 (sm\\_75), checked with the PyTorch profiler: requested "
          "backend, whether it runs, and the kernel that was actually dispatched. The default request dispatches the "
          "memory-efficient kernel. Source: \\texttt{results/task2a/backends.jsonl}.", "tab:a_t2aback", "llll",
          "dtype & requested & runs & dispatched kernel", rows)
    rows = []
    for r in bk:
        ops = r.get("ops") or []
        kern = next((o for o in ops if "Kernel" in o or "fmha" in o), ops[0] if ops else "")
        rows.append([r["dtype"].replace("float", "FP"), tex(r["requested"]), "yes" if r["supported"] else "no",
                     tex(r.get("dispatched", "--")), tex(kern, 70) if r["supported"] else tex(r.get("error", ""), 70)])
    table("t2a_backend", "Task~2A SDPA backend table on the T4 (sm\\_75), from the PyTorch profiler: requested backend, "
          "whether a kernel exists, and the kernel actually dispatched. Source: \\texttt{results/task2a/backends.jsonl}.",
          "tab:a_t2aback", "llllp{7.5cm}", "dtype & requested & supported & dispatched & kernel / error", rows)
    t = jl(R / "task2a/tile_sweep.jsonl")
    rows = []
    for r in t:
        e = r["err_vs_dense_fp32"]
        rows.append([r["dtype"].replace("float", "FP"), str(r["L"]), f"{r['block_q']}$\\times${r['block_k']}",
                     f"{e['out']['max_abs']:.1e}", f"{e['dq']['max_abs']:.1e}", f"{e['dk']['max_abs']:.1e}",
                     f"{e['dv']['max_abs']:.1e}", f(r["theoretical_workspace_MiB"], 3)])
    half = (len(rows) + 1) // 2
    rows2 = [a + b for a, b in zip(rows[:half], rows[half:] + [[""] * 8])]
    table("t2a_tile", "Task~2A tiled attention across tile sizes and dtypes: max-abs error against the FP32 dense "
          "reference and the theoretical per-tile workspace (score tile + running statistics). "
          "Source: \\texttt{results/task2a/tile\\_sweep.jsonl}.", "tab:a_t2atile", "lllrrrrr|lllrrrrr",
          "dtype & $L$ & tile & out & $dQ$ & $dK$ & $dV$ & MiB & dtype & $L$ & tile & out & $dQ$ & $dK$ & $dV$ & MiB", rows2,
          size="\\tiny")
    c = jl(R / "task2a/correctness.jsonl")
    rows = []
    for r in c:
        if "case" in r:
            rows.append([r["device"], r["dtype"].replace("float", "FP"), "dense", "all-masked row", "--",
                         "finite" if r["all_finite"] else "NaN/Inf", "--"])
        else:
            e, x = r["err_vs_fp32_reference"], r["extreme_scores"]
            rows.append([r["device"], r["dtype"].replace("float", "FP"), tex(r["method"]),
                         f"causality $\\Delta$={r['causality_max_abs_change_before_t']:.0e}",
                         f"{e['out']['max_abs']:.1e} / {e['dq']['max_abs']:.1e}",
                         f"{x['out']['max_abs']:.1e} / {x['dq']['max_abs']:.1e}", f"{x['input_scale']:.0f} ({x['max_abs_score']:.0f})"])
    table("t2a_correct", "Task~2A correctness checks at $L{=}512$ on CPU and GPU: change of earlier outputs after "
          "perturbing future keys/values (causality), output/$dQ$ error against FP32, the same under extreme scores "
          "(inputs scaled by 12 in FP32 or 6 in FP16; largest $|s_{ij}|$ in brackets), and a fully masked row. "
          "Source: \\texttt{results/task2a/correctness.jsonl}.", "tab:a_t2acorr", "lllllll",
          "device & dtype & method & check & err out/$dQ$ & extreme out/$dQ$ & scale (max score)", rows)


# ============================================================================== Task 2B
B_ORDER = ["dense_mixed_K4", "dense_mixed_K8", "dense_mixed_K16", "dense_near_K16", "window_near_K4", "window_near_K8",
           "window_near_K16", "window_mixed_K16", "linear_mixed_K4", "linear_mixed_K8", "linear_mixed_K16",
           "localdil_mixed_K4", "localdil_mixed_K16", "linear_curric_K16"]


def task2b():
    rows = []
    for run in B_ORDER:
        acc = defaultdict(list)
        for sd in sorted(glob.glob(str(R / "task2b" / run / "seed*"))):
            s = js(Path(sd) / "test_summary.json")
            for c in s["cells"]:
                acc[(c["K"], c["regime"])].append(c["acc"])
        cells = []
        for K in (4, 8, 16):
            for reg in ("near", "far", "mixed"):
                v = acc[(K, reg)]
                cells.append(f"{st.mean(v):.3f}" + (f"{{\\tiny$\\pm${st.stdev(v):.2f}}}" if st.stdev(v) >= 0.005 else ""))
        rows.append([tex(run.replace("_K", " K"))] + cells)
    acc = defaultdict(list)
    for run in ("dense_mixed_K4", "dense_mixed_K8", "dense_mixed_K16", "dense_near_K16"):
        for sd in sorted(glob.glob(str(R / "task2b" / run / "seed*"))):
            s = js(Path(sd) / "test_summary.json")
            wc = s["window_control"]
            for c in (wc if isinstance(wc, list) else wc.get("cells", [])):
                acc[(run, c["K"], c["regime"])].append(c["acc"])
        rows.append([tex(run.replace("_K", " K")) + " + test-time $W{=}64$ mask"] +
                    [f"{st.mean(acc[(run, K, reg)]):.3f}" for K in (4, 8, 16) for reg in ("near", "far", "mixed")])
    table("t2b_full", "Task~2B final-test accuracy for every trained model, evaluated at every load $K$ and regime "
          "(mean over seeds 6304--6306, $\\pm$ standard deviation when $\\ge0.005$; 1{,}024 sequences per cell). "
          "Label chance is $1/64$; picking a random value present in the example gives $1/K$. Bottom rows: trained dense "
          "models with the $W{=}64$ window mask imposed at test time only. Source: "
          "\\texttt{results/task2b/*/seed*/test\\_summary.json}.", "tab:a_t2bfull",
          "lccccccccc", "Model (training regime, $K$) & \\multicolumn{3}{c}{$K{=}4$: near / far / mixed} & "
          "\\multicolumn{3}{c}{$K{=}8$} & \\multicolumn{3}{c}{$K{=}16$}", rows, size="\\tiny")

    # cost table
    th = {r["attention"]: r for r in jl(R / "task2b/theory_T256.jsonl")}
    inf = jl(R / "task2b/infer_sweep.jsonl")
    rows = []
    for kind, run in (("dense", "dense_mixed_K16"), ("window", "window_near_K16"), ("localdil", "localdil_mixed_K16"),
                      ("linear", "linear_mixed_K16")):
        t = th[kind]
        ts = [js(Path(sd) / "test_summary.json") for sd in sorted(glob.glob(str(R / "task2b" / run / "seed*")))]
        mem = {r["T"]: r["peak_allocated_MiB"] for r in inf if r["attention"] == kind}
        impl = next(r["implementation"] for r in inf if r["attention"] == kind)
        rows.append([kind, f"{sum(t['pairs_per_head']) / len(t['pairs_per_head']):,.0f}", f"{t['mean_positions_per_query']:.1f}",
                     f"{t['state_bytes_per_layer_fp32_at_T'] / 1024:,.1f}", f"{t['state_bytes_per_layer_fp32_T8192'] / 1024:,.1f}",
                     f"{st.mean(x['train_seconds'] for x in ts):.0f}", f"{st.mean(x['peak_allocated_MiB'] for x in ts):.0f}",
                     " / ".join(f"{mem[T]:.0f}" for T in (256, 1024, 4096, 8192)), tex(impl)])
    dec = next(r for r in inf if r["attention"] == "linear_recurrent_decode_step")
    table("t2b_cost", "Task~2B theoretical versus measured cost. Pairs/head and positions/query at $T{=}256$ (causal); "
          "state is the per-layer FP32 KV cache (or linear state) per sequence at $T{=}256$ and $T{=}8192$. Training: "
          "mean wall time and peak memory over three seeds (4{,}500 updates, batch 32). Inference: peak allocated MiB "
          "of a forward-only pass with fixed random embeddings at $B{=}8$, $H{=}4$, $d{=}32$ for $T\\in\\{256,1024,4096,8192\\}$. "
          f"The recurrent linear decode step keeps {dec['state_bytes_per_layer'] / 1024:.0f}\\,KiB per layer for $B{{=}}8$ at every $T$. "
          "Source: \\texttt{theory\\_T256.jsonl}, \\texttt{infer\\_sweep.jsonl}, \\texttt{test\\_summary.json}.",
          "tab:a_t2bcost", "lrrrrrrll", "Attention & pairs/head & pos./query & KiB @256 & KiB @8192 & train s & train MiB & infer MiB (256/1k/4k/8k) & implementation", rows)


# ============================================================================== Task 2C
def task2c():
    s = js(R / "task2c/summary.json")
    names = {"fp16": "FP16", "evict_recent": "Sink+recent", "evict_qaware": "Question-aware", "int4_token": "INT4 token-wise",
             "int4_kchan": "INT4 channel-K", "hybrid": "Hybrid FP16+INT2"}
    keys = ["target_tokens=2048", "target_tokens=4096", "position=start", "position=middle", "position=end",
            "distractors=0", "distractors=2", "distractors=8"]
    rows = []
    for r in s["table"]:
        rows.append([names[r["method"]]] + [f"{100 * r['em_' + k]:.1f}" for k in keys] + [f"{100 * r['exact_match_given_ref_correct']:.1f}"])
    rows.append("\\midrule")
    for r in s["table"]:
        rows.append([names[r["method"]] + " NLL"] + [f"{r['nll_' + k]:.3f}" for k in keys] + [""])
    table("t2c_break", "Task~2C exact-match retrieval (\\%, top) and reference-answer NLL (bottom) broken down by "
          "context length, evidence position and distractor count (60 prompts per length, 60 per position, 60 per "
          "distractor level). The last column is accuracy conditional on the FP16 reference being correct (it is correct "
          "on all 180). Source: \\texttt{results/task2c/summary.json}.", "tab:a_t2cbreak", "lrrrrrrrrr",
          "Method & 2k & 4k & start & middle & end & 0 distr. & 2 & 8 & EM $|$ ref.\\ ok", rows)
    rows = []
    for p in s["paired_bootstrap_over_prompts"]:
        rows.append([f"{names[p['b']]} $-$ {names[p['a']]}", sg(p["exact_match"]["diff"], 1), ci(p["exact_match"]["ci95"], 1),
                     sg(p["answer_nll"]["diff"], 3), ci(p["answer_nll"]["ci95"], 3)])
    table("t2c_boot", "Task~2C paired bootstrap over the 180 prompts (10{,}000 resamples): exact match in points and "
          "reference-answer NLL. Source: \\texttt{results/task2c/summary.json}.", "tab:a_t2cboot", "lrlrl",
          "Comparison & $\\Delta$EM & 95\\% CI & $\\Delta$NLL & 95\\% CI", rows, resize=False)
    rows = []
    for r in s["table"]:
        rows.append([names[r["method"]], f"{r['fraction_of_fp16_bytes']:.3f}", f(r.get("scoring_ms"), 1), f(r["compress_ms"], 1),
                     f(r["suffix_prefill_ms"], 1), f(r["decode_ms_per_token"], 1), f(r["peak_allocated_MiB"], 0),
                     f"{r['kl_first_token']:.4f}", f"{r['kl_teacher_forced_mean']:.4f}"])
    cases = jl(R / "task2c/cases.jsonl")
    by = defaultdict(lambda: defaultdict(list))
    for c in cases:
        for k, v in (c["recon"] or {}).items():
            if isinstance(v, (int, float)):
                by[c["method"]][k].append(v)
        by[c["method"]]["fp16pos"].append(c["n_fp16_positions"] or 0)
        by[c["method"]]["low"].append(c["n_low_positions"] or 0)
    note = "; ".join(f"{names[m]}: " + ", ".join(f"{tex(k)} {st.mean(v):.2e}" for k, v in d.items() if k.startswith(("k_", "v_")))
                     for m, d in by.items() if any(k.startswith(("k_", "v_")) for k in d))
    note += ". Mean stored positions per layer/head: " + "; ".join(
        f"{names[m]} {st.mean(d['fp16pos']):.0f} FP16" + (f" + {st.mean(d['low']):.0f} INT2" if st.mean(d['low']) else "")
        for m, d in by.items() if m in ("evict_recent", "evict_qaware", "hybrid")) + "."
    table("t2c_sys", "Task~2C systems costs per prompt (means over 180 prompts). Shared costs: full-context prefill "
          f"{st.mean(c['time_ms']['context_prefill_shared'] for c in cases if c['method'] == 'fp16'):.0f}\\,ms; question "
          "scoring is shared by the question-aware eviction and the hybrid. Decode uses dequantized FP16 tensors in "
          "ordinary SDPA, so allocated memory is not reduced by quantization. KL: first generated token and mean "
          "teacher-forced over the answer. Source: \\texttt{results/task2c/summary.json}, \\texttt{cases.jsonl}.",
          "tab:a_t2csys", "lrrrrrrrr", "Method & bytes/FP16 & scoring ms & compress ms & suffix prefill ms & decode ms/tok & peak MiB & KL first & KL t.f.",
          rows, note="Reconstruction (relative squared error): " + note)
    rows = []
    for r in jl(R / "task2c/c5_pack_bench.jsonl"):
        rows.append([str(r["B"]), str(r["L"]), f"{r['fp16_bytes'] / 1e6:.1f}", f"{r['serialized_bytes'] / 1e6:.2f}",
                     "yes" if r["serialized_bytes"] == r["formula_bytes"] else "no", f(r["encode"]["median"], 1),
                     f(r["decode_unpack_dequant"]["median"], 1), f(r["decode_step_fp16_cache_build_plus_step"]["median"], 1),
                     f(r["decode_step_with_unpack"]["median"], 1), f(r["peak_allocated_MiB_unpack_step"], 0), str(r["reps"])])
    table("t2c_pack", "Task~2C stand-alone packed-cache benchmark (INT4 channel-K/token-V, all 28 layers; median ms of "
          "10 CUDA-synchronized repetitions after 3 warm-ups). Serialized bytes are measured from the packed buffers and "
          "equal $M_4(L)$. Source: \\texttt{results/task2c/c5\\_pack\\_bench.jsonl}.", "tab:a_t2cpack", "rrrrlrrrrrr",
          "$B$ & $L$ & FP16 MB & packed MB & $=M_4$ & encode & unpack & FP16 step & unpack+step & peak MiB & reps", rows)
    ex = jl(R / "task2c/c_examples.jsonl")
    rows = []
    for pid in sorted({e["id"] for e in ex}):
        es = {e["method"]: e for e in ex if e["id"] == pid}
        e0 = es["fp16"]
        cells = []
        for m in names:
            e = es[m]
            ev = e["evidence_retained"]
            evs = f" {{\\tiny ev {ev['mean_over_layer_heads']:.2f}}}" if isinstance(ev, dict) else ""
            cells.append(tex((e["pred"] if e["pred"] is not None else " ".join(e["generation"].split()[:2])).strip(), 18) + ("\\checkmark" if e["exact_match"] else "") + evs)
        span = e0["evidence_token_positions"]
        rows.append([tex(pid), f"{e0['L_context']}", f"{span[0]}--{span[-1]}", tex(e0["gold"])] + cells)
    table("t2c_examples", "Task~2C aligned generations on a fixed set of six prompts (one per length $\\times$ evidence "
          "position, first case with two distractors; chosen by ID before inspecting outputs). Evidence span: token "
          "positions of the gold record. Cells: extracted answer (\\checkmark = exact match) and, for policies that "
          "select FP16 positions, the fraction of evidence tokens kept, averaged over layers and KV heads. Per-head "
          "kept-position masks are stored in the source file. Source: \\texttt{results/task2c/c\\_examples.jsonl}.",
          "tab:a_t2cex", "llllllllll", "Prompt & $L$ & evidence & gold & FP16 & Sink+rec. & Q-aware & INT4 tok. & INT4 ch-K & Hybrid", rows)


# ============================================================================== Task 3
DRAFTS = ["original", "off_s6304", "off_s6305", "on_s6304", "on_s6305"]


def task3(cache):
    m = js(R / "task3/markov_chi2.json")
    rows = []
    for r in m["results"]:
        lab = {"correct": "correct sampler", "target": "negative control (resample from $p$)"}.get(r["residual"], r["residual"])
        rows.append([lab, str(r["gamma"]), f"{r['n']:,}", f"{r['chi2']:.1f}", str(r["df"]), f"{r['p_value']:.3g}", f"{r['min_expected']:.0f}"])
    table("t3_chi", "Task~3 Markov $\\chi^2$ goodness-of-fit tests on a three-symbol target/draft pair (plus a start state that is never emitted)"
          ", 100{,}000 fixed-seed length-3 sequences each. Source: \\texttt{results/task3/markov\\_chi2.json}.",
          "tab:a_t3chi", "lrrrrrr", "Sampler & $\\gamma$ & samples & $\\chi^2$ & df & $p$ & min.\\ expected", rows, resize=False)
    r0 = next(r for r in m["results"] if r["residual"] == "correct" and r["gamma"] == 2)
    rn = next(r for r in m["results"] if r["residual"] != "correct")
    tab = sorted(r0["table"], key=lambda x: -x["expected_prob"])[:12]
    neg = {tuple(x["seq"]): x["empirical_prob"] for x in rn["table"]}
    rows = [["".join(map(str, x["seq"])), f"{x['expected_prob']:.4f}", f"{x['empirical_prob']:.4f}",
             f"{neg.get(tuple(x['seq']), float('nan')):.4f}"] for x in tab]
    table("t3_joint", "Task~3 joint length-3 sequence probabilities (12 most probable of 27; $\\gamma{=}2$): exact target "
          "probability, empirical frequency from the correct speculative sampler, and from the negative control. "
          "Source: \\texttt{results/task3/markov\\_chi2.json}.", "tab:a_t3joint", "lrrr",
          "Sequence & target $p$ & correct sampler & neg.\\ control", rows, resize=False)

    # distillation runs
    rows = []
    for s in DRAFTS[1:]:
        sm = js(R / f"task3/distill/{s}/summary.json")
        u = jl(R / f"task3/distill/{s}/updates.jsonl")
        pres = jl(R / f"task3/distill/{s}/presentations.jsonl.gz")
        kl = [x["mean_kl"] for x in u]
        trunc = sum(1 for p in pres if str(p.get("truncated_by_quota")) == "True")
        t = sm["times_s"]
        rows.append([tex(s), str(sm["updates"]), str(sm["skipped_updates"]), str(sm["presentations"]), str(trunc),
                     f"{st.mean(kl[:20]):.3f}", f"{st.mean(kl[-20:]):.3f}", f(t["teacher_collection_s"], 0),
                     f(t["student_rollout_s"], 0), f(t["teacher_scoring_s"], 0), f(t["student_fwd_bwd_s"], 0),
                     f(t["optimizer_s"], 1), f(t["teacher_collection_s"] + t["train_total_s"], 0), f(sm["peak_allocated_MiB"], 0)])
    mc = {r["student"]: r for r in jl(R / "task3/merge_check.jsonl")}
    table("t3_distill", "Task~3 distillation runs (40{,}000 teacher-scored tokens each: 30k math + 10k short-form; one "
          "AdamW update per 256 tokens; LoRA $r{=}8$, 1{,}081{,}344 trainable parameters on a frozen 494{,}032{,}768-parameter "
          "backbone). KL: mean per-token forward KL over the first and last 20 updates (on-policy values are measured on "
          "the student's own prefixes). Times in seconds; total includes the offline teacher-response pool. Merge: "
          + "; ".join(f"{tex(k)} {v['merge_seconds']:.2f}\\,s, max $|\\Delta$logit$|$ merged vs unmerged {v['max_abs_logit_diff_merged_vs_unmerged']:.3f}" for k, v in mc.items())
          + ". Source: \\texttt{results/task3/distill/*}, \\texttt{merge\\_check.jsonl}.", "tab:a_t3dist",
          "lrrrrrrrrrrrrr", "Run & upd. & skip & pres. & quota-trunc. & KL first & KL last & teacher pool & rollouts & scoring & fwd/bwd & optim. & total & peak MiB", rows)

    # alignment full
    s = js(R / "task3/summary.json")
    banks = ["teacher", "exact_spec_original_gamma4", "original_draft", "student_off_s6304", "student_off_s6305",
             "student_on_s6304", "student_on_s6305"]
    A = {(r["bank"], r["draft"], r["slice"]): r for r in s["bank_alignment"]}
    rows = []
    for b in banks:
        for d in DRAFTS:
            r = A[(b, d, "all")]
            rows.append([tex(b) if d == "original" else "", tex(d), str(r["n_positions"]), f"{r['fkl']:.3f}", f"{r['rkl']:.3f}",
                         f"{r['tv']:.3f}", f"{100 * r['greedy_agree']:.1f}", f"{100 * r['exp_accept']:.1f}"])
        rows.append("\\addlinespace[1pt]")
    table("t3_align", "Task~3 common-prefix alignment of every draft on every prefix bank (temperature 1; positions "
          "1--192; the same saved prefix IDs for every draft). FKL $=D_{\\mathrm{KL}}(p\\|q)$, RKL $=D_{\\mathrm{KL}}(q\\|p)$, "
          "TV, greedy next-token agreement (\\%) and expected one-token acceptance $1-\\mathrm{TV}$ (\\%). "
          "Source: \\texttt{results/task3/bank\\_metrics.jsonl.gz}, \\texttt{summary.json}.", "tab:a_t3align",
          "llrrrrrr", "Bank & Draft & $n$ & FKL & RKL & TV & greedy & $1-$TV", rows, size="\\tiny", resize=False)
    sl = ["workload=math", "workload=short_familiar", "workload=short_shifted", "pos=1-16", "pos=17-32", "pos=33-64", "pos=65-192"]
    rows = []
    for b in ("teacher", "exact_spec_original_gamma4", "original_draft"):
        for d in DRAFTS:
            rows.append([tex(b) if d == "original" else "", tex(d)] +
                        [f"{100 * A[(b, d, x)]['exp_accept']:.1f}" + f"{{\\tiny/{A[(b, d, x)]['fkl']:.2f}}}" for x in sl])
        rows.append("\\addlinespace[1pt]")
    table("t3_slices", "Task~3 alignment by workload and response position on the three shared banks: expected acceptance "
          "$1-\\mathrm{TV}$ (\\%) / forward KL. Source: \\texttt{results/task3/summary.json}.", "tab:a_t3slices",
          "llrrrrrrr", "Bank & Draft & math & short familiar & short held-out & pos 1--16 & 17--32 & 33--64 & 65--192", rows, size="\\tiny")
    rows = []
    for r in s["seed_dispersion"]:
        rows.append([r["method"], tex(r["bank"])] + [f"{100 * x:.2f}" for x in r["exp_accept_by_seed"]] + [f"{100 * r['range']:.2f}"])
    pairs = s["alignment_pairs"]
    note = "Paired bootstrap over all prefixes ($n{=}24{,}632$), expected acceptance in points: " + "; ".join(
        f"{tex(p['b'])} $-$ {tex(p['a'])}: {sg(100 * p['diff'], 2)} {ci([100 * x for x in p['ci95']], 2)}" for p in pairs) + "."
    table("t3_seed", "Task~3 training-seed dispersion of expected acceptance (\\%) per bank and method. "
          "Source: \\texttt{results/task3/summary.json}.", "tab:a_t3seed", "llrrr",
          "Method & Bank & seed 6304 & seed 6305 & range", rows, resize=False, note=note)

    # speculative extended
    rows = []
    for r in s["speculative"]:
        td = r["time_decomposition_ms_mean"]
        rows.append([tex(r["draft"]), str(r["gamma"]), f"{r['draft_passes_per_token']:.3f}", f"{r['eos_rate']:.3f}",
                     f(td["prefill"], 1), f(td["draft"], 0), f(td["verify"], 0), f(td["accept"], 1), f(td["rollback"], 1),
                     f(r["host_overhead_ms_mean"], 2), f"{r['throughput_ratio_math']:.3f}", f"{r['throughput_ratio_short_familiar']:.3f}",
                     f"{r['throughput_ratio_short_shifted']:.3f}", f"{r['len1-16_throughput_ratio']:.3f}", f"{r['len33-64_throughput_ratio']:.3f}",
                     f(r["peak_allocated_MiB"], 0)])
    table("t3_specx", "Task~3 speculative decoding, further measurements (120 prompts $\\times$ 2 repetitions per row). Draft "
          "passes per output token; EOS rate; mean per-request time (ms) in prefill, draft proposal passes, target "
          "verification, acceptance/residual sampling and cache rollback, plus host overhead not covered by the four "
          "timed parts; per-prompt throughput ratio (speculative / adjacent target-only tokens per second) by workload "
          "and by output length (1--16 and 33--64 tokens); peak allocated GPU memory (the student session held all five "
          "drafts in memory; the original-draft session held one). Source: \\texttt{results/task3/summary.json}.",
          "tab:a_t3specx", "lrrrrrrrrrrrrrrr", "Draft & $\\gamma$ & draft/tok & EOS & prefill & draft & verify & accept & rollback & host & math & familiar & held-out & len 1--16 & len 33--64 & peak MiB",
          rows, size="\\tiny")
    rows = []
    for p in s["draft_pairs"]:
        rows.append([f"{tex(p['b'])} $-$ {tex(p['a'])}", str(p["gamma"]), sg(100 * p["acceptance"]["diff"], 2),
                     ci([100 * x for x in p["acceptance"]["ci95"]], 2), sg(p["throughput_ratio"]["diff"], 4), ci(p["throughput_ratio"]["ci95"], 4)])
    table("t3_pairs", "Task~3 paired bootstrap over the 120 prompts (10{,}000 resamples): change in accepted/examined "
          "proposals (points) and in per-prompt throughput ratio. Source: \\texttt{results/task3/summary.json}.",
          "tab:a_t3pairs", "lrrlrl", "Comparison & $\\gamma$ & $\\Delta$acceptance & 95\\% CI & $\\Delta$ratio & 95\\% CI", rows, resize=False)
    rows = []
    for r in jl(R / "task3/cost_profile.jsonl"):
        rows.append([tex(r["draft"]), str(r["context_tokens"]), f(r["target_step"]["median"] if isinstance(r["target_step"], dict) else r["target_step"], 2),
                     f(r["draft_step"]["median"] if isinstance(r["draft_step"], dict) else r["draft_step"], 2),
                     f(r["target_verify_3_tokens"]["median"] if isinstance(r["target_verify_3_tokens"], dict) else r["target_verify_3_tokens"], 2),
                     f(r["target_verify_5_tokens"]["median"] if isinstance(r["target_verify_5_tokens"], dict) else r["target_verify_5_tokens"], 2),
                     f"{r['c']:.3f}", f"{r['v_2']:.3f}", f"{r['v_4']:.3f}"])
    env = js(R / "task3/spec_main_env.json")
    table("t3_cost", "Task~3 isolated decode costs (ms, median of synchronized repetitions after warm-up, batch 1) at three "
          "prompt lengths: one target step, one draft step, and one target verification of $\\gamma{+}1$ tokens; "
          "$c$ = draft/target step and $v_\\gamma$ = verification/target step. The unmerged adapter row measures the "
          "PEFT-style wrapper overhead. Warm-up setup per draft: " + ", ".join(f"{tex(k)} {v:.1f}\\,s" for k, v in env["warm_setup_seconds"].items())
          + ". Source: \\texttt{results/task3/cost\\_profile.jsonl}.", "tab:a_t3cost", "lrrrrrrrr",
          "Draft & context & target step & draft step & verify 3 & verify 5 & $c$ & $v_2$ & $v_4$", rows, resize=False)

    rows = []
    for r in s["accuracy"]:
        rows.append([tex(r["model"]), tex(r["workload"]), f"{100 * r['correct']:.1f}", f"{100 * r['truncated']:.1f}",
                     f"{100 * r['unextractable']:.1f}", "--" if r["format_compliant"] is None else f"{100 * r['format_compliant']:.1f}"])
    table("t3_acc", "Task~3 standalone answer quality (temperature 1, top-$p$ 1; caps 512 tokens for mathematics and 32 for "
          "extraction; 60 GSM8K test, 30 familiar-template and 30 held-out-template short-form prompts). This measures each "
          "model on its own; speculative outputs follow the target distribution and are not used here. "
          "Source: \\texttt{results/task3/accuracy.jsonl.gz}.", "tab:a_t3acc", "llrrrr",
          "Model & Workload & correct \\% & truncated \\% & unextractable \\% & format ok \\%", rows, resize=False)

    rows = []
    for r in s["prefix_disagreements"][:6]:
        rows.append([tex(r["prompt_id"]), str(r["position"]), tex(r["draft"]), "``" + tex(repr(r["target_top"])[1:-1]) + "''",
                     f"{r['p_target_top']:.2f}", f"{r['q_of_target_top']:.3f}", "``" + tex(repr(r["draft_top"])[1:-1]) + "''",
                     f"{r['q_draft_top']:.2f}", f"{r['tv']:.2f}"])
    table("t3_disagree", "Task~3 aligned prefix-level disagreements on the teacher bank (largest TV per draft; the same prefix "
          "IDs are scored by every draft). Source: \\texttt{results/task3/summary.json}.", "tab:a_t3dis", "lrlrrrlrr",
          "Prompt & pos. & draft & target top & $p$ & $q$(target top) & draft top & $q$ & TV", rows, resize=False)

    acc = jl(R / "task3/accuracy.jsonl.gz")
    A2 = defaultdict(dict)
    for r in acc:
        A2[r["prompt_id"]][r["model"]] = r
    pid = next(p for p in sorted(A2) if p.startswith("GSM8K") and A2[p]["target"]["correct"] and not A2[p]["on_s6304"]["correct"]
               and A2[p]["off_s6304"]["correct"])
    def plain(t):
        """Model output LaTeX/markdown -> readable plain text (display only)."""
        t = re.sub(r"\\boxed\{([^{}]*)\}", r"[\1]", t)
        for _ in range(3):
            t = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", t)
            t = re.sub(r"\\(?:text|mathrm|textbf)\{([^{}]*)\}", r"\1", t)
            t = re.sub(r"\\left|\\right", "", t)
        t = t.replace("\\times", "x").replace("\\cdot", "x").replace("\\div", "/")
        t = re.sub(r"\\[\[\]()]", "", t).replace("**", "").replace("\\", "")
        return " ".join(t.split())

    rows = []
    for mdl in ("target", "original", "off_s6304", "on_s6304"):
        r = A2[pid][mdl]
        txt = plain(r["text"])
        tail = txt if len(txt) <= 330 else "..." + txt[-327:]
        rows.append([tex(mdl), tex(r["pred"]), "yes" if r["correct"] else "no", str(r["output_tokens"]),
                     "yes" if r["truncated"] else "no", tex(tail)])
    q = arrow_rows(cache, "openai___gsm8k/**/gsm8k-test.arrow")
    qtxt = ""
    if q is not None:
        man = jl(ROOT.parent / "atml-pa4-datasets/data/public_manifests/gsm8k_test_ids.jsonl")
        k = int(pid.split("-")[1])
        rec = man[k] if k < len(man) else None
        idx = rec.get("row_index") if isinstance(rec, dict) else None
        if idx is not None:
            qtxt = " Question: \\textit{" + tex(q[idx]["question"]) + "}"
    table("t3_example", f"Task~3 matched-prompt continuations ({tex(pid)}, the first GSM8K test prompt in ID order on which "
          "the target and the off-policy student are correct and the on-policy student is wrong; temperature 1, 512-token "
          "cap). The end of each response is shown, with math markup converted to plain text." + qtxt +
          " Source: \\texttt{results/task3/accuracy.jsonl.gz}.", "tab:a_t3ex",
          "llllrp{9.2cm}", "Model & answer & correct & tokens & truncated & end of the response", rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-cache", default="~/.cache/huggingface/datasets")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    task1(a.hf_cache)
    task2a()
    task2b()
    task2c()
    task3(a.hf_cache)


if __name__ == "__main__":
    main()
