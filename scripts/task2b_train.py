"""Task 2B (B1/B2): train MQAR models with the fixed protocol and evaluate them.

Fixed protocol (manual): AdamW peak LR 8e-4, weight decay 0.01, batch 32, 4,500 updates,
200 warmup updates then linear decay to 15% of peak, global grad-norm clip 1.0, dev checkpoints
at 500/1000/1500/2000/3000/4500, seeds 6304/6305/6306.

Outputs per run in results/task2b/<run>/seed<seed>/:
    config.json, curve.jsonl (train), dev_curve.jsonl, test_queries.jsonl.gz (one row per query),
    test_summary.json, and for dense models test_queries_window_control.jsonl.gz (W=64 imposed at
    test time only). Checkpoints go to checkpoints/task2b/ (not committed).

Examples:
    python scripts/task2b_train.py --run dense_mixed_K16 --seed 6304
    python scripts/task2b_train.py --all                       # every B1/B2 run x 3 seeds
    python scripts/task2b_train.py --run dense_mixed_K4 --updates 20 --smoke   # CPU smoke test
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pa4.common import env_info, set_seed, write_json, write_jsonl  # noqa: E402
from pa4.mqar import (B3_PREDICTION, CURRICULA, DIST_BINS, RUNS, SEEDS, MQARModel, build_train_cache, load_frozen,  # noqa: E402
                      masked_loss_acc, n_params, window_mask)

CHECKPOINTS = (500, 1000, 1500, 2000, 3000, 4500)


def lr_at(step, peak, warmup, total, floor=0.15):
    if step < warmup:
        return peak * (step + 1) / warmup
    frac = (step - warmup) / max(total - warmup, 1)
    return peak * (1 - (1 - floor) * min(frac, 1.0))


def subset(batch, idx):
    return {k: (v[idx] if torch.is_tensor(v) else [v[i] for i in idx.tolist()]) for k, v in batch.items()
            if k != "stream"}


@torch.no_grad()
def evaluate(model, data, device, bs=256, mask_override=None, per_query=False):
    """Accuracy over supervised query positions; optionally one record per query."""
    model.eval()
    tot_loss, n_q, correct = 0.0, 0, 0
    rows = []
    for s in range(0, data["tokens"].shape[0], bs):
        tok = data["tokens"][s:s + bs].to(device).long()
        lab = data["labels"][s:s + bs].to(device).long()
        logits = model(tok, mask_override)
        sel = lab >= 0
        lg, lb = logits[sel].float(), lab[sel]
        tot_loss += torch.nn.functional.cross_entropy(lg, lb, reduction="sum").item()
        pred = lg.argmax(-1)
        correct += (pred == lb).sum().item()
        n_q += lb.numel()
        if per_query:
            b_idx, pos = sel.nonzero(as_tuple=True)
            dist = data["dist"][s:s + bs].to(device)[sel]
            for bi, p, y, yh, d in zip(b_idx.tolist(), pos.tolist(), lb.tolist(), pred.tolist(), dist.tolist()):
                rows.append({"id": data["ids"][s + bi], "K": int(data["K"][s + bi]),
                             "regime": data["regime"][s + bi], "query_pos": p, "distance": d,
                             "answer": y + 128, "pred": yh + 128, "correct": int(y == yh)})
    model.train()
    return {"loss": tot_loss / n_q, "acc": correct / n_q, "n_queries": n_q}, rows


def summarize(rows, trained_k):
    cells = defaultdict(lambda: [0, 0])
    bins = defaultdict(lambda: [0, 0])
    for r in rows:
        c = cells[(r["K"], r["regime"])]
        c[0] += r["correct"]; c[1] += 1
        for lo, hi in DIST_BINS:
            if lo <= r["distance"] < hi:
                b = bins[(r["K"], r["regime"], f"[{lo},{hi})")]
                b[0] += r["correct"]; b[1] += 1
    return {"trained_K": trained_k,
            "label_chance": 1 / 64,
            "cells": [{"K": k, "regime": g, "acc": c / n, "n_queries": n, "random_choice_1_over_K": 1 / k}
                      for (k, g), (c, n) in sorted(cells.items())],
            "distance_bins": [{"K": k, "regime": g, "bin": b, "acc": c / n, "n_queries": n}
                              for (k, g, b), (c, n) in sorted(bins.items())]}


def train_one(run, seed, args, device, test, dev):
    kind, K, regime = RUNS[run]
    out = args.out / run / f"seed{seed}"
    if (out / "test_summary.json").exists() and not args.force:
        print(f"skip {run} seed{seed} (done)")
        return
    n_train = args.updates * args.batch
    # [(first update, K)]; boundaries are defined for 4,500 updates and scale only in --smoke runs
    phases = [(round(st * args.updates / 4500), k) for st, k in CURRICULA.get(run, [(0, K)])]
    data, streams = {}, []
    for _, k_ph in phases:
        if k_ph not in data:
            cache = build_train_cache(k_ph, regime, seed, n_train, args.cache, workers=args.workers, stream=args.stream)
            train = torch.load(cache)
            data[k_ph] = (train["tokens"].to(device).long(), train["labels"].to(device).long())
            streams.append(train["stream"])

    def phase_k(step):
        return [k for start, k in phases if start <= step][-1]

    set_seed(seed)
    model = MQARModel(kind).to(device)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
    dev_k = subset(dev, (dev["K"] == K).nonzero().squeeze(1))
    cfg = {"run": run, "attention": kind, "train_K": K, "train_regime": regime, "seed": seed,
           "params": n_params(model), "updates": args.updates, "batch": args.batch, "peak_lr": args.lr,
           "warmup": 200, "final_lr_frac": 0.15, "weight_decay": "0.01 on matrices/embeddings; 0 on LN/bias",
           "grad_clip": 1.0, "train_stream": streams[0] if len(streams) == 1 else streams,
           "curriculum": phases if run in CURRICULA else None,
           "prediction": B3_PREDICTION if run in CURRICULA else None, "env": env_info()}
    write_json(out / "config.json", cfg)

    curve, dev_curve = [], []
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    checkpoints = set(c for c in CHECKPOINTS if c <= args.updates) | {args.updates}
    for step in range(args.updates):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args.lr, 200, args.updates)
        sl = slice(step * args.batch, (step + 1) * args.batch)
        tokens, labels = data[phase_k(step)]
        logits = model(tokens[sl])
        loss, acc = masked_loss_acc(logits, labels[sl])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % args.log_every == 0 or step + 1 == args.updates:
            curve.append({"update": step + 1, "train_K": phase_k(step), "loss": loss.item(), "acc": acc.item(),
                          "lr": opt.param_groups[0]["lr"], "grad_norm": gn.item(),
                          "elapsed_s": time.perf_counter() - t0})
        if step + 1 in checkpoints:
            ev, _ = evaluate(model, dev_k, device)
            dev_curve.append({"update": step + 1, **ev})
            print(f"{run} seed{seed} update {step + 1}: train_loss={loss.item():.3f} dev_acc={ev['acc']:.3f}",
                  flush=True)
    train_s = time.perf_counter() - t0
    write_jsonl(out / "curve.jsonl", curve)
    write_jsonl(out / "dev_curve.jsonl", dev_curve)
    ck = args.ckpt / run / f"seed{seed}.pt"
    ck.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": cfg}, ck)

    ev, rows = evaluate(model, test, device, per_query=True)
    write_jsonl(out / "test_queries.jsonl.gz", rows)
    summary = {**summarize(rows, K), "overall": ev, "train_seconds": train_s,
               "peak_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None,
               "checkpoint": str(ck)}
    if kind == "dense":  # isolation control: impose W=64 at test time only
        ev_w, rows_w = evaluate(model, test, device, mask_override=window_mask(256, device=device),
                                per_query=True)
        write_jsonl(out / "test_queries_window_control.jsonl.gz", rows_w)
        summary["window_control"] = {**summarize(rows_w, K), "overall": ev_w}
    write_json(out / "test_summary.json", summary)
    print(f"done {run} seed{seed}: test acc={ev['acc']:.3f} ({train_s:.0f}s)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", nargs="+", choices=list(RUNS))
    p.add_argument("--all", action="store_true", help="every B1/B2 run")
    p.add_argument("--seed", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--updates", type=int, default=4500)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    p.add_argument("--stream", choices=["shared", "per-seed"], default="shared",
                   help="training-data stream across seeds (shared: seeds vary initialization only)")
    p.add_argument("--prepare-only", action="store_true", help="only build the training-data caches")
    p.add_argument("--smoke", action="store_true", help="evaluate on a small test subset only")
    p.add_argument("--force", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=Path("results/task2b"))
    p.add_argument("--cache", type=Path, default=Path("cache/mqar"))
    p.add_argument("--ckpt", type=Path, default=Path("checkpoints/task2b"))
    args = p.parse_args()
    runs = list(RUNS) if args.all else (args.run or p.error("give --run or --all"))
    if args.updates != 4500 and not args.smoke:
        p.error("the manual fixes 4,500 updates; use --smoke for shorter test runs")

    if args.prepare_only:
        done = set()
        for run in runs:
            _, K0, regime = RUNS[run]
            for K in sorted({k for _, k in CURRICULA.get(run, [(0, K0)])}):
                for seed in args.seed:
                    key = (K, regime, seed if args.stream == "per-seed" else None)
                    if key not in done:
                        done.add(key)
                        t0 = time.perf_counter()
                        path = build_train_cache(K, regime, seed, args.updates * args.batch, args.cache,
                                                 workers=args.workers, stream=args.stream)
                        print(f"cache {path} ({time.perf_counter() - t0:.0f}s)", flush=True)
        return

    test, dev = load_frozen("test"), load_frozen("development")
    if args.smoke:
        test = subset(test, torch.arange(0, test["tokens"].shape[0], 64))
    for run in runs:
        for seed in args.seed:
            train_one(run, seed, args, args.device, test, dev)


if __name__ == "__main__":
    main()
