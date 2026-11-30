"""Task 1 driver: pruning and quantization of Qwen2.5-1.5B (base, FP16).

Order of use (each command writes to results/task1/...):
    python scripts/task1.py baseline                         # Step 1
    python scripts/task1.py prune --method magnitude          # P1 at 0.25/0.50/0.75
    python scripts/task1.py prune --method wanda              # P2 at 0.25/0.50/0.75
    python scripts/task1.py prune --method wanda --nm24       # 2:4 structured diagnostic
    python scripts/task1.py probe-prune                       # P3 sensitivities (calibration only)
    python scripts/task1.py select-prune --target 0.5 0.75    # P3 rule/hyperparameter choice on C4 dev
    python scripts/task1.py p3 --target 0.5 0.75              # P3 final evaluation
    python scripts/task1.py quant --method rtn                # Q1 at 8/4/3 bits
    python scripts/task1.py quant --method awq                # Q2 at 8/4/3 bits
    python scripts/task1.py awq-check                         # AWQ rescaling preserves outputs?
    python scripts/task1.py probe-quant                       # Q3 sensitivities (calibration only)
    python scripts/task1.py select-quant --budget int4 int3   # Q3 allocation choice on C4 dev
    python scripts/task1.py q3 --budget int4 int3             # Q3 final evaluation
    python scripts/task1.py resources                         # latency / memory (dense FP16 execution)
    python scripts/task1.py compare                           # summary + paired bootstrap CIs

Selection never reads WikiText-2, C4 validation or HellaSwag results: select-* use only the 32
C4 development sequences; probes use only calibration sequences.
Add --smoke to any command to run on a tiny random Qwen2 model with synthetic data (CPU test).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pa4.common import env_info, read_jsonl, set_seed, write_json, write_jsonl  # noqa: E402
from pa4.compress import alloc, data, evaluate, model as M, probes, prune, quant, resources  # noqa: E402
from pa4.stats import paired_bootstrap_mean, paired_bootstrap_ppl  # noqa: E402

SPARSITIES = (0.25, 0.50, 0.75)
BITS = (8, 4, 3)
LAMBDAS = (0.04, 0.08, 0.12, 0.16, 0.20)


# ======================================================================== data / model access
class Ctx:
    def __init__(self, args):
        self.args = args
        self.device = args.device
        self._cache = {}

    def get(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    def load(self):
        set_seed(6304)
        if self.args.smoke:
            return smoke_model(self.device)
        m, tok = M.load_model(self.args.model, device=self.device)
        return m, tok

    def calib(self):
        if self.args.smoke:
            return self.get("calib", lambda: torch.randint(0, 120, (8, 64), generator=torch.Generator().manual_seed(1)))
        return self.get("calib", lambda: data.c4_sequences("calibration")[0])

    def probe_ids(self):
        return self.calib()[: self.args.probe_seqs]

    def windows(self, suite):
        if self.args.smoke:
            g = torch.Generator().manual_seed(2 if suite == "wikitext2" else 3)
            return self.get(suite, lambda: [{"token_ids": torch.randint(0, 120, (65,), generator=g).tolist(),
                                             "score_target_offsets": [1, 65], "scored_tokens": 64,
                                             "source_row": i} for i in range(6)])
        return self.get(suite, lambda: data.ppl_windows(suite) if suite != "dev" else data.dev_windows())

    def hs(self):
        if self.args.smoke:
            return self.get("hs", lambda: [{"order": i, "source_row_index": i, "query": f"q{i} abc",
                                            "choices": [" x", " yy", " zzz", " w"], "label": i % 4}
                                           for i in range(10)])
        return self.get("hs", lambda: data.hellaswag())


def smoke_model(device):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    cfg = Qwen2Config(vocab_size=128, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                      tie_word_embeddings=True)
    torch.manual_seed(0)
    m = Qwen2ForCausalLM(cfg).to(device).eval()
    m.config.use_cache = False
    m.pa4_revision = "smoke"
    return m, CharTok()


class CharTok:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) % 128 for c in text]}


# ======================================================================== evaluation helpers
def eval_condition(ctx, name, model, tok, hs_full: bool, extra: dict):
    a, out = ctx.args, ctx.args.out / name
    t0 = time.perf_counter()
    res = {"condition": name, "env": env_info(), "revision": getattr(model, "pa4_revision", None), **extra}
    bs = a.eval_batch
    for suite in ("wikitext2", "c4"):
        rows = evaluate.window_nll(model, ctx.windows(suite), bs, ctx.device)
        write_jsonl(out / f"{suite}_windows.jsonl.gz", rows)
        res[suite] = evaluate.pooled_ppl(rows)
    hs = ctx.hs() if hs_full else ctx.hs()[: (512 if not a.smoke else 5)]
    hrows = evaluate.hellaswag_scores(model, tok, hs, a.hs_batch, ctx.device)
    write_jsonl(out / "hellaswag.jsonl.gz", hrows)
    res["hellaswag"] = {**evaluate.hellaswag_summary(hrows), "subset": "full_2000" if hs_full else "diagnostic_first_512"}
    res["eval_seconds"] = time.perf_counter() - t0
    write_json(out / "eval.json", res)
    print(f"[{name}] wikitext2 ppl={res['wikitext2']['ppl']:.3f} c4 ppl={res['c4']['ppl']:.3f} "
          f"hellaswag acc={res['hellaswag']['acc']:.4f} acc_norm={res['hellaswag']['acc_norm']:.4f}", flush=True)
    return res


def dev_ppl(ctx, model):
    return evaluate.pooled_ppl(evaluate.window_nll(model, ctx.windows("dev"), ctx.args.eval_batch, ctx.device))


def free(model):
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ======================================================================== commands
def cmd_baseline(ctx):
    model, tok = ctx.load()
    out = ctx.args.out / "baseline"
    write_json(out / "enumeration.json", M.check_enumeration(model))
    write_json(out / "storage.json", {"dense_fp16_bytes": resources.fp16_dense_bytes(model),
                                      **M.param_accounting(model)})
    if not ctx.args.smoke:
        write_json(out / "dev.json", dev_ppl(ctx, model))
    eval_condition(ctx, "baseline", model, tok, hs_full=True, extra={"method": "fp16"})


def cmd_prune(ctx):
    a = ctx.args
    conds = [("nm24", 0.5)] if a.nm24 else [(f"{s:.2f}", s) for s in a.sparsity]
    for tag, s in conds:
        model, tok = ctx.load()
        name = f"{'P1_magnitude' if a.method == 'magnitude' else 'P2_wanda'}_{tag}"
        zeros = None if a.nm24 else prune.uniform_zero_counts(model, s)
        recs, secs = prune.prune_model(model, ctx.calib(), a.method, zeros, nm=a.nm24, mb=a.mb, device=ctx.device)
        write_jsonl(a.out / name / "projections.jsonl", recs)
        st = resources.sparse16_bytes(model)
        write_json(a.out / name / "storage.json", st)
        eval_condition(ctx, name, model, tok, hs_full=(s == 0.5 and not a.nm24),
                       extra={"method": a.method, "target_sparsity": s, "nm24": a.nm24, "calibration_seconds": secs,
                              "achieved_sparsity": st["achieved_sparsity"], "storage_bytes": st["total_bytes"]})
        free(model)


def cmd_probe_prune(ctx):
    model, _ = ctx.load()
    res = probes.prune_probes(model, ctx.calib(), ctx.probe_ids(), mb=ctx.args.mb, device=ctx.device)
    res["probe_ids"] = "first %d calibration sequences" % ctx.args.probe_seqs
    write_json(ctx.args.out / "sensitivity" / "prune_probes.json", res)


def block_plan(model, s_block_raw, target):
    n_block = [sum(M.proj(l, n).weight.numel() for n in M.ELIGIBLE) for l in M.layers(model)]
    z, s_final = alloc.exact_block_counts(s_block_raw, n_block, target)
    zeros = {}
    for i, l in enumerate(M.layers(model)):
        numels = {n: M.proj(l, n).weight.numel() for n in M.ELIGIBLE}
        zeros[i] = alloc.split_block_zeros(z[i], numels, {n: M.proj(l, n).weight.shape[0] for n in M.ELIGIBLE})
    return zeros, s_final, z


def p3_candidates(pr, target, lams):
    curves = [[tuple(p) for p in c] for c in pr["curves"]]
    loss_at = [alloc.interp(c, target) for c in curves]
    cands = [{"rule": "uniform", "sensitivity": None, "lambda": 0.0, "s_raw": [target] * len(curves)}]
    for lam in lams:
        cands.append({"rule": "linear", "sensitivity": "owl", "lambda": lam,
                      "s_raw": alloc.linear_rule(pr["owl_ratio"], target, lam)})
        cands.append({"rule": "linear", "sensitivity": "loss", "lambda": lam,
                      "s_raw": alloc.linear_rule(loss_at, target, lam)})
    cands.append({"rule": "knapsack", "sensitivity": "loss", "lambda": None,
                  "s_raw": alloc.knapsack_rule(curves, target)})
    return cands


def cmd_select_prune(ctx):
    a = ctx.args
    pr = json.loads((a.out / "sensitivity" / "prune_probes.json").read_text())
    for target in a.target:
        log = []
        for c in p3_candidates(pr, target, a.lams):
            model, _ = ctx.load()
            zeros, s_final, z = block_plan(model, c["s_raw"], target)
            prune.prune_model(model, ctx.calib(), "wanda", zeros, mb=a.mb, device=ctx.device, diagnostics=False)
            d = dev_ppl(ctx, model) if not a.smoke else evaluate.pooled_ppl(
                evaluate.window_nll(model, ctx.windows("wikitext2"), a.eval_batch, ctx.device))
            row = {**c, "s_block": s_final, "zeros_block": z, "dev": d}
            log.append(row)
            print(f"[select P3 {target}] {c['rule']}/{c['sensitivity']}/lam={c['lambda']}: dev ppl={d['ppl']:.4f}",
                  flush=True)
            free(model)
        write_jsonl(a.out / "sensitivity" / f"p3_selection_{target:.2f}.jsonl", log)
        best = min((r for r in log if r["rule"] != "uniform"), key=lambda r: r["dev"]["ppl"])
        write_json(a.out / "sensitivity" / f"p3_choice_{target:.2f}.json",
                   {"criterion": "lowest C4-development perplexity among nonuniform candidates",
                    "uniform_dev": next(r for r in log if r["rule"] == "uniform")["dev"], **best})


def cmd_p3(ctx):
    a = ctx.args
    for target in a.target:
        ch = json.loads((a.out / "sensitivity" / f"p3_choice_{target:.2f}.json").read_text())
        model, tok = ctx.load()
        zeros, s_final, z = block_plan(model, ch["s_raw"], target)
        recs, secs = prune.prune_model(model, ctx.calib(), "wanda", zeros, mb=a.mb, device=ctx.device)
        name = f"P3_nonuniform_{target:.2f}"
        write_jsonl(a.out / name / "projections.jsonl", recs)
        st = resources.sparse16_bytes(model)
        write_json(a.out / name / "storage.json", st)
        assert sum(r["zeroed"] for r in recs) == round(target * st["eligible_params"])
        # manual: full 2,000-example HellaSwag for the three 50%-sparsity pruning methods (P1, P2, P3)
        eval_condition(ctx, name, model, tok, hs_full=(target == 0.5),
                       extra={"method": "wanda_nonuniform", "target_sparsity": target, "choice": ch,
                              "block_sparsity": s_final, "calibration_seconds": secs,
                              "achieved_sparsity": st["achieved_sparsity"], "storage_bytes": st["total_bytes"]})
        free(model)


def cmd_quant(ctx):
    a = ctx.args
    for b in a.bits:
        model, tok = ctx.load()
        name = f"{'Q1_rtn' if a.method == 'rtn' else 'Q2_awq'}_int{b}"
        bm = quant.uniform_bits(model, b)
        recs, awq_recs, secs = quant.quantize_model(model, ctx.calib(), bm, awq=(a.method == "awq"),
                                                    mb=a.mb, device=ctx.device, n_grid=a.awq_grid)
        write_jsonl(a.out / name / "projections.jsonl", recs)
        if awq_recs:
            write_jsonl(a.out / name / "awq_scales.jsonl",
                        [{k: v for k, v in r.items() if k != "scale"} for r in awq_recs])
        st = resources.quant_bytes(model, bm)
        write_json(a.out / name / "storage.json", st)
        eval_condition(ctx, name, model, tok, hs_full=(b in (4, 3)),
                       extra={"method": a.method, "bits": b, "group_size": quant.GROUP_SIZE,
                              "calibration_seconds": secs, "storage_bytes": st["total_bytes"]})
        free(model)


def cmd_awq_check(ctx):
    """Full-precision AWQ rescaling must preserve outputs before rounding."""
    a = ctx.args
    model, _ = ctx.load()
    ids = ctx.calib()[:2].to(ctx.device)
    with torch.no_grad():
        ref = model(input_ids=ids).logits.float()
    recs, _ = quant.awq_scale_only(model, ctx.calib(), quant.uniform_bits(model, 4), mb=a.mb, device=ctx.device)
    with torch.no_grad():
        new = model(input_ids=ids).logits.float()
    d = (new - ref).abs()
    res = {"max_abs_logit_diff": d.max().item(), "mean_abs_logit_diff": d.mean().item(),
           "ref_logit_abs_mean": ref.abs().mean().item(),
           "argmax_agreement": (new.argmax(-1) == ref.argmax(-1)).float().mean().item(),
           "note": "differences come only from FP16 storage of rescaled weights/norms"}
    write_json(a.out / "Q2_awq_check.json", res)
    print(res)


def cmd_probe_quant(ctx):
    model, _ = ctx.load()
    for unit in ctx.args.units:
        res = probes.quant_probes(model, ctx.calib(), ctx.probe_ids(), unit=unit, mb=ctx.args.mb,
                                  device=ctx.device, n_grid=ctx.args.awq_grid)
        write_json(ctx.args.out / "sensitivity" / f"quant_probes_{unit}.json", res)


def q3_bits_map(model, choice_bits, unit):
    bm = {i: {} for i in range(model.config.num_hidden_layers)}
    for key, b in choice_bits.items():
        i, what = key.split(".")
        for n in (M.ELIGIBLE if what == "block" else [what]):
            bm[int(i)][n] = int(b)
    return bm


def cmd_select_quant(ctx):
    a = ctx.args
    for budget in a.budget:
        model, _ = ctx.load()
        B = resources.quant_bytes(model, quant.uniform_bits(model, int(budget[-1])))["total_bytes"]
        fixed = resources.other_fp16_bytes(model)
        free(model)
        ub = int(budget[-1])
        sel_path = a.out / "sensitivity" / f"q3_selection_{budget}.jsonl"
        # dev results of identical allocations from an earlier run are reused (same data, same code)
        prev = {(r["unit"], json.dumps(r["bits"], sort_keys=True)): r for r in read_jsonl(sel_path)} \
            if sel_path.exists() else {}

        def dev_of(bm):
            model, _ = ctx.load()
            quant.quantize_model(model, ctx.calib(), bm, awq=True, mb=a.mb, device=ctx.device, n_grid=a.awq_grid)
            d = dev_ppl(ctx, model) if not a.smoke else evaluate.pooled_ppl(
                evaluate.window_nll(model, ctx.windows("wikitext2"), a.eval_batch, ctx.device))
            st = resources.quant_bytes(model, bm)
            free(model)
            return d, st

        log = []
        for unit in a.units:
            pq = json.loads((a.out / "sensitivity" / f"quant_probes_{unit}.json").read_text())
            units = [{"key": u["key"], "cost": {int(k): v for k, v in u["cost"].items()},
                      "dnll": {int(k): v for k, v in u["dnll"].items()}} for u in pq["units"]]
            sol = alloc.bits_knapsack(units, B, fixed)
            uniform = set(sol["bits"].values()) == {ub}
            key = (unit, json.dumps(sol["bits"], sort_keys=True))
            if key in prev:
                d, st, reused = prev[key]["dev"], prev[key]["storage"], True
            else:
                model, _ = ctx.load()
                bm = q3_bits_map(model, sol["bits"], unit)
                free(model)
                d, st = dev_of(bm)
                reused = False
            assert st["total_bytes"] <= B
            log.append({"budget": budget, "unit": unit, **sol, "dev": d, "storage": st,
                        "equals_uniform": uniform, "dev_reused_from_earlier_run": reused})
            print(f"[select Q3 {budget}] unit={unit}: dev ppl={d['ppl']:.4f} bytes={st['total_bytes']}/{B}"
                  f"{' (identical to uniform)' if uniform else ''}", flush=True)
        # uniform Q2 reference on the same development data (not a selectable candidate)
        same = next((r for r in log if r["equals_uniform"]), None)
        if same is not None:
            uni_dev = same["dev"]
        else:
            model, _ = ctx.load()
            uni_dev, _ = dev_of(quant.uniform_bits(model, ub))
            free(model)
        print(f"[select Q3 {budget}] uniform Q2 reference: dev ppl={uni_dev['ppl']:.4f}", flush=True)
        write_jsonl(sel_path, log)
        mixed = [r for r in log if not r["equals_uniform"]]
        if not mixed:
            raise RuntimeError(f"every Q3 candidate at {budget} is the uniform allocation")
        best = min(mixed, key=lambda r: r["dev"]["ppl"])
        write_json(a.out / "sensitivity" / f"q3_choice_{budget}.json",
                   {"criterion": "lowest C4-development perplexity among non-uniform candidates "
                                 "(same rule as P3); the uniform Q2 allocation is a reference only",
                    "uniform_dev": uni_dev, "beats_uniform_on_dev": best["dev"]["ppl"] < uni_dev["ppl"], **best})


def cmd_q3(ctx):
    a = ctx.args
    for budget in a.budget:
        ch = json.loads((a.out / "sensitivity" / f"q3_choice_{budget}.json").read_text())
        model, tok = ctx.load()
        bm = q3_bits_map(model, ch["bits"], ch["unit"])
        recs, awq_recs, secs = quant.quantize_model(model, ctx.calib(), bm, awq=True, mb=a.mb, device=ctx.device,
                                                    n_grid=a.awq_grid)
        name = f"Q3_mixed_{budget}budget"
        write_jsonl(a.out / name / "projections.jsonl", recs)
        write_jsonl(a.out / name / "awq_scales.jsonl", [{k: v for k, v in r.items() if k != "scale"} for r in awq_recs])
        st = resources.quant_bytes(model, bm)
        write_json(a.out / name / "storage.json", {**st, "budget_bytes": ch["budget_bytes"],
                                                   "bits_map": {str(i): v for i, v in bm.items()}})
        assert st["total_bytes"] <= ch["budget_bytes"]
        eval_condition(ctx, name, model, tok, hs_full=True,
                       extra={"method": "awq_mixed", "budget": budget, "unit": ch["unit"], "calibration_seconds": secs,
                              "storage_bytes": st["total_bytes"], "budget_bytes": ch["budget_bytes"]})
        free(model)


def cmd_resources(ctx):
    a = ctx.args
    model, _ = ctx.load()
    res = {"dense_fp16": resources.latency_memory(model, reps=a.reps, device=ctx.device) if not a.smoke else
           resources.latency_memory(model, prefill_lengths=(32,), decode_tokens=4, decode_prompt=16, reps=2,
                                    warmup=1, device=ctx.device)}
    # show that a 50%-zero model run through the same dense kernels costs the same
    prune.prune_model(model, ctx.calib(), "magnitude", prune.uniform_zero_counts(model, 0.5), mb=a.mb,
                      device=ctx.device, diagnostics=False)
    res["magnitude_0.50_executed_dense"] = (
        resources.latency_memory(model, reps=a.reps, device=ctx.device) if not a.smoke else
        resources.latency_memory(model, prefill_lengths=(32,), decode_tokens=4, decode_prompt=16, reps=2,
                                 warmup=1, device=ctx.device))
    res["env"] = env_info()
    write_json(a.out / "resources.json", res)


def cmd_compare(ctx):
    a = ctx.args
    base_dir = a.out / "baseline"
    conds = sorted(p.parent.name for p in a.out.glob("*/eval.json"))

    def load(name):
        d = a.out / name
        return (json.loads((d / "eval.json").read_text()),
                {s: read_jsonl(d / f"{s}_windows.jsonl.gz") for s in ("wikitext2", "c4")},
                {r["order"]: r for r in read_jsonl(d / "hellaswag.jsonl.gz")})

    def paired(x, y):
        _, wx, hx = load(x)
        _, wy, hy = load(y)
        common = sorted(set(hx) & set(hy))
        return {"a": x, "b": y, "wikitext2": paired_bootstrap_ppl(wx["wikitext2"], wy["wikitext2"], a.n_boot),
                "c4": paired_bootstrap_ppl(wx["c4"], wy["c4"], a.n_boot),
                "hellaswag_acc": paired_bootstrap_mean([hx[o]["acc"] for o in common], [hy[o]["acc"] for o in common], a.n_boot),
                "hellaswag_acc_norm": paired_bootstrap_mean([hx[o]["acc_norm"] for o in common],
                                                            [hy[o]["acc_norm"] for o in common], a.n_boot)}

    table = []
    be, _, bh = load("baseline") if base_dir.exists() else (None, None, None)
    for c in conds:
        e, _, h = load(c)
        row = {"condition": c, "wikitext2_ppl": e["wikitext2"]["ppl"], "c4_ppl": e["c4"]["ppl"],
               "hellaswag_subset": e["hellaswag"]["subset"], "hellaswag_acc": e["hellaswag"]["acc"],
               "hellaswag_acc_norm": e["hellaswag"]["acc_norm"], "storage_bytes": e.get("storage_bytes"),
               "achieved_sparsity": e.get("achieved_sparsity")}
        if be is not None:
            common = sorted(set(h) & set(bh))
            row.update(d_wikitext2_ppl=e["wikitext2"]["ppl"] - be["wikitext2"]["ppl"],
                       d_c4_ppl=e["c4"]["ppl"] - be["c4"]["ppl"],
                       d_hellaswag_acc_pts_vs_base_same_items=100 * sum(h[o]["acc"] - bh[o]["acc"] for o in common) / len(common))
        table.append(row)
    pairs = []
    for t in ("0.50", "0.75"):
        if (a.out / f"P3_nonuniform_{t}").exists() and (a.out / f"P2_wanda_{t}").exists():
            pairs.append(paired(f"P2_wanda_{t}", f"P3_nonuniform_{t}"))
    for b in ("int4", "int3"):
        if (a.out / f"Q3_mixed_{b}budget").exists() and (a.out / f"Q2_awq_{b}").exists():
            pairs.append(paired(f"Q2_awq_{b}", f"Q3_mixed_{b}budget"))
    if (a.out / "P2_wanda_nm24").exists():
        pairs.append(paired("P2_wanda_0.50", "P2_wanda_nm24"))
    write_json(a.out / "summary.json", {"table": table, "paired_bootstrap": pairs})
    import csv
    with open(a.out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in table for k in r}))
        w.writeheader()
        w.writerows(table)
    for r in table:
        print(r["condition"], {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "condition"})
    for p in pairs:
        print(p["b"], "-", p["a"], "wikitext2 dPPL", round(p["wikitext2"]["ppl_diff"], 3), p["wikitext2"]["ppl_diff_ci95"],
              "hellaswag dacc", round(p["hellaswag_acc"]["diff"], 2), p["hellaswag_acc"]["ci95"])


COMMANDS = {"baseline": cmd_baseline, "prune": cmd_prune, "probe-prune": cmd_probe_prune,
            "select-prune": cmd_select_prune, "p3": cmd_p3, "quant": cmd_quant, "awq-check": cmd_awq_check,
            "probe-quant": cmd_probe_quant, "select-quant": cmd_select_quant, "q3": cmd_q3,
            "resources": cmd_resources, "compare": cmd_compare}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=list(COMMANDS))
    p.add_argument("--method", choices=["magnitude", "wanda", "rtn", "awq"])
    p.add_argument("--sparsity", type=float, nargs="+", default=list(SPARSITIES))
    p.add_argument("--nm24", action="store_true")
    p.add_argument("--bits", type=int, nargs="+", default=list(BITS))
    p.add_argument("--target", type=float, nargs="+", default=[0.5, 0.75])
    p.add_argument("--lams", type=float, nargs="+", default=list(LAMBDAS))
    p.add_argument("--budget", nargs="+", default=["int4", "int3"], choices=["int4", "int3"])
    p.add_argument("--units", nargs="+", default=["projection", "block"], choices=["projection", "block"])
    p.add_argument("--probe-seqs", type=int, default=16)
    p.add_argument("--awq-grid", type=int, default=20)
    p.add_argument("--mb", type=int, default=8, help="calibration micro-batch (sequences)")
    p.add_argument("--eval-batch", type=int, default=4)
    p.add_argument("--hs-batch", type=int, default=8)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--n-boot", type=int, default=10_000)
    p.add_argument("--model", default=M.BASE_MODEL)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=Path("results/task1"))
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.command in ("prune",) and args.method not in ("magnitude", "wanda"):
        p.error("prune needs --method magnitude|wanda")
    if args.command == "quant" and args.method not in ("rtn", "awq"):
        p.error("quant needs --method rtn|awq")
    if args.smoke:
        args.probe_seqs = min(args.probe_seqs, 2)
        args.n_boot = min(args.n_boot, 200)
    COMMANDS[args.command](Ctx(args))


if __name__ == "__main__":
    main()
