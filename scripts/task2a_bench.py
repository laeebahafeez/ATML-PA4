"""Task 2A (A1-A3): accuracy, latency and memory of dense, tiled and SDPA causal attention.

Writes one JSON row per (method, dtype, L) to results/task2a/bench.jsonl plus a tile-size sweep
and an SDPA backend table. Every row records status = ok | oom | unsupported | skipped.

Example (Colab T4):
    python scripts/task2a_bench.py
    python scripts/task2a_bench.py --lengths 256 512 --reps 3 --device cpu --dtypes float32  # smoke
"""
from __future__ import annotations

import argparse
import gc
import sys
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pa4.attention import (SDPA_BACKENDS, dense_attention, dense_score_bytes, detect_sdpa_backend,  # noqa: E402
                           max_err, sdpa_attention, tiled_attention, tiled_workspace_bytes)
from pa4.common import SEED, env_info, is_oom, summarize_times, time_fn, write_json, write_jsonl  # noqa: E402

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def make_inputs(B, H, L, d, dtype, device, seed=SEED):
    g = torch.Generator(device="cpu").manual_seed(seed + L)
    q, k, v, do = (torch.randn(B, H, L, d, generator=g) for _ in range(4))
    return [t.to(device, dtype) for t in (q, k, v)], do.to(device, dtype)


def methods(block):
    m = {"dense": lambda q, k, v: dense_attention(q, k, v),
         f"tiled_b{block}": lambda q, k, v: tiled_attention(q, k, v, block_q=block, block_k=block),
         "sdpa_default": lambda q, k, v: sdpa_attention(q, k, v)}
    for b in SDPA_BACKENDS:
        m[f"sdpa_{b}"] = (lambda bb: lambda q, k, v: sdpa_attention(q, k, v, backend=bb))(b)
    return m


def reset_mem(device):
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def peak(device):
    if device != "cuda":
        return {}
    return {"peak_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_MiB": torch.cuda.max_memory_reserved() / 2**20}


def reference(inputs, do, ref_max_len):
    """Dense FP32 output and gradients, or None when L exceeds the feasible reference length."""
    L = inputs[0].shape[-2]
    if L > ref_max_len:
        return None
    q, k, v = (t.detach().float().requires_grad_(True) for t in inputs)
    out = dense_attention(q, k, v)
    grads = torch.autograd.grad(out, (q, k, v), do.float())
    return [out.detach(), *grads]


def run_condition(name, fn, inputs, do, ref, args, device):
    B, H, L, d = inputs[0].shape
    row = {"method": name, "L": L, "B": B, "H": H, "d": d, "dtype": str(inputs[0].dtype).split(".")[-1],
           "reps": args.reps, "warmup": args.warmup, "status": "ok"}
    q, k, v = (t.detach().requires_grad_(True) for t in inputs)
    try:
        # forward-only (no autograd graph)
        reset_mem(device)
        with torch.no_grad():
            row["fwd"] = summarize_times(time_fn(lambda: fn(q, k, v), args.reps, args.warmup, device))
        row["fwd_mem"] = peak(device)

        # forward + backward
        def fb():
            out = fn(q, k, v)
            torch.autograd.grad(out, (q, k, v), do)
        reset_mem(device)
        row["fwd_bwd"] = summarize_times(time_fn(fb, args.reps, args.warmup, device))
        row["fwd_bwd_mem"] = peak(device)

        out = fn(q, k, v)
        grads = torch.autograd.grad(out, (q, k, v), do)
        if ref is not None:
            row["err_vs_dense_fp32"] = {n: max_err(a, b) for n, a, b in
                                        zip(("out", "dq", "dk", "dv"), (out, *grads), ref)}
        else:
            row["err_vs_dense_fp32"] = None
            row["finite"] = all(bool(torch.isfinite(t).all()) for t in (out, *grads))
    except Exception as e:  # noqa: BLE001 - record every failure mode
        row["status"] = "oom" if is_oom(e) else "unsupported"
        row["error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:300]}"
        if row["status"] == "unsupported" and args.verbose:
            traceback.print_exc()
    finally:
        reset_mem(device)
    if name.startswith("dense"):
        row["theoretical_score_matrix_MiB"] = dense_score_bytes(B, H, L, L) / 2**20
    if name.startswith("tiled"):
        row["theoretical_workspace_MiB"] = tiled_workspace_bytes(B, H, L, d, args.block, args.block) / 2**20
        row["note"] = "Python reference; tiled backward recomputes P per tile (no stored L x L)"
    return row


def tile_sweep(args, device):
    """Verify tiled outputs/grads across tile sizes and dtypes at a moderate length."""
    rows = []
    for dname in args.dtypes:
        inputs, do = make_inputs(args.B, args.H, args.sweep_len, args.d, DTYPES[dname], device)
        ref = reference(inputs, do, 10**9)
        for bq in args.tiles:
            for bk in args.tiles:
                q, k, v = (t.detach().requires_grad_(True) for t in inputs)
                out = tiled_attention(q, k, v, block_q=bq, block_k=bk)
                g = torch.autograd.grad(out, (q, k, v), do)
                rows.append({"dtype": dname, "L": args.sweep_len, "block_q": bq, "block_k": bk,
                             "err_vs_dense_fp32": {n: max_err(a, b) for n, a, b in
                                                   zip(("out", "dq", "dk", "dv"), (out, *g), ref)},
                             "theoretical_workspace_MiB": tiled_workspace_bytes(
                                 args.B, args.H, args.sweep_len, args.d, bq, bk) / 2**20})
    return rows


def backend_table(args, device):
    rows = []
    for dname in args.dtypes:
        inputs, _ = make_inputs(args.B, args.H, 1024, args.d, DTYPES[dname], device)
        for b in [None, *SDPA_BACKENDS]:
            r = {"dtype": dname, "requested": b or "default"}
            try:
                r.update(detect_sdpa_backend(*inputs, backend=b))
                r["supported"] = True
            except Exception as e:  # noqa: BLE001
                r.update(supported=False, error=f"{type(e).__name__}: {str(e).splitlines()[0][:200]}")
            rows.append(r)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lengths", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096, 8192])
    p.add_argument("--dtypes", nargs="+", default=["float32", "float16"], choices=list(DTYPES))
    p.add_argument("--B", type=int, default=2)
    p.add_argument("--H", type=int, default=4)
    p.add_argument("--d", type=int, default=64)
    p.add_argument("--block", type=int, default=128, help="tile size for the main tiled benchmark")
    p.add_argument("--tiles", type=int, nargs="+", default=[32, 64, 128, 256])
    p.add_argument("--sweep-len", type=int, default=1024)
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--ref-max-len", type=int, default=4096,
                   help="largest L for which the dense FP32 reference (with grads) is computed")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=Path("results/task2a"))
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    device = args.device
    if device == "cpu":
        args.dtypes = [d for d in args.dtypes if d != "float16"] or ["float32"]

    write_json(args.out / "env.json", {**env_info(), "args": vars(args)})
    write_jsonl(args.out / "backends.jsonl", backend_table(args, device))
    write_jsonl(args.out / "tile_sweep.jsonl", tile_sweep(args, device))

    rows = []
    for L in args.lengths:
        for dname in args.dtypes:
            inputs, do = make_inputs(args.B, args.H, L, args.d, DTYPES[dname], device)
            try:
                ref = reference(inputs, do, args.ref_max_len)
            except Exception as e:  # noqa: BLE001
                if not is_oom(e):
                    raise
                ref = None
            reset_mem(device)
            for name, fn in methods(args.block).items():
                row = run_condition(name, fn, inputs, do, ref, args, device)
                rows.append(row)
                t = row.get("fwd_bwd", {}).get("median")
                print(f"L={L:5d} {dname:8s} {name:16s} {row['status']:11s} "
                      f"fwd+bwd={t if t is None else round(t, 2)} ms", flush=True)
                write_jsonl(args.out / "bench.jsonl", rows)  # rewrite as we go
            del inputs, do, ref
            reset_mem(device)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
