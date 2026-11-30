"""Task 2B Part B resources: theoretical pair counts / state bytes at T=256 and a forward-only
inference sweep over T in {256, 1024, 4096, 8192} with fixed random q/k/v (no learned weights),
isolating kernel cost from learnability.

Implementation notes recorded in the output (the manual asks for these to be explicit):
  * window and local/dilated attention run through SDPA with a *dense boolean [H,T,T] mask*:
    a correctness implementation whose cost is that of dense attention, not a sparse kernel;
  * linear attention uses a parallel prefix-sum that materializes a [B,H,T,d,d] tensor; the
    recurrent decode step (state d x d per head) is timed separately per token.

    python scripts/task2b_infer.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pa4.common import SEED, env_info, is_oom, summarize_times, time_fn, write_json, write_jsonl  # noqa: E402
from pa4.mqar import (accessible_positions, causal_linear_attention, elu1, head_masks,  # noqa: E402
                      state_bytes_per_layer)

KINDS = ["dense", "window", "localdil", "linear"]


def op(kind, q, k, v, mask):
    if kind == "linear":
        return causal_linear_attention(q, k, v)
    if kind == "dense":
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def linear_decode_step(S, z, q, k, v, eps=1e-6):
    fk, fq = elu1(k), elu1(q)
    S = S + fk.unsqueeze(-1) * v.unsqueeze(-2)
    z = z + fk
    return torch.einsum("bhd,bhde->bhe", fq, S) / (torch.einsum("bhd,bhd->bh", fq, z)[..., None] + eps), S, z


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lengths", type=int, nargs="+", default=[256, 1024, 4096, 8192])
    p.add_argument("--B", type=int, default=8)
    p.add_argument("--H", type=int, default=4)
    p.add_argument("--d", type=int, default=32)
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--dtype", default="float32", choices=["float32", "float16"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=Path("results/task2b"))
    args = p.parse_args()
    dev, dt = args.device, getattr(torch, args.dtype)

    theory = []
    for kind in KINDS:
        ap = accessible_positions(kind, 256)
        theory.append({"attention": kind, "T": 256, **ap,
                       "state_bytes_per_layer_fp32_at_T": state_bytes_per_layer(kind, 256),
                       "state_bytes_per_layer_fp32_T8192": state_bytes_per_layer(kind, 8192)})
    write_jsonl(args.out / "theory_T256.jsonl", theory)

    rows = []
    g = torch.Generator(device="cpu").manual_seed(SEED)
    for T in args.lengths:
        q, k, v = (torch.randn(args.B, args.H, T, args.d, generator=g).to(dev, dt) for _ in range(3))
        for kind in KINDS:
            r = {"attention": kind, "T": T, "B": args.B, "H": args.H, "d": args.d, "dtype": args.dtype,
                 "implementation": {"dense": "SDPA is_causal", "window": "SDPA + dense bool mask",
                                    "localdil": "SDPA + dense per-head bool mask",
                                    "linear": "parallel prefix-sum (materializes B*H*T*d*d)"}[kind],
                 "status": "ok"}
            try:
                mask = head_masks(kind, T, args.H, dev) if kind in ("window", "localdil") else None
                if mask is not None:
                    r["mask_MiB"] = mask.numel() / 2**20  # bool = 1 byte
                if dev == "cuda":
                    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                with torch.no_grad():
                    r["fwd"] = summarize_times(time_fn(lambda: op(kind, q, k, v, mask), args.reps, args.warmup, dev))
                if dev == "cuda":
                    r["peak_allocated_MiB"] = torch.cuda.max_memory_allocated() / 2**20
                del mask
            except Exception as e:  # noqa: BLE001
                r["status"] = "oom" if is_oom(e) else "error"
                r["error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"
            rows.append(r)
            print(T, kind, r["status"], r.get("fwd", {}).get("median"), flush=True)
        # one recurrent linear-attention decode step at this context length (state is length-free)
        S = torch.zeros(args.B, args.H, args.d, args.d, device=dev, dtype=dt)
        z = torch.zeros(args.B, args.H, args.d, device=dev, dtype=dt)
        qt, kt, vt = q[:, :, -1], k[:, :, -1], v[:, :, -1]
        with torch.no_grad():
            ts = time_fn(lambda: linear_decode_step(S, z, qt, kt, vt), args.reps, args.warmup, dev)
        rows.append({"attention": "linear_recurrent_decode_step", "T": T, "B": args.B, "status": "ok",
                     "fwd": summarize_times(ts),
                     "state_bytes_per_layer": state_bytes_per_layer("linear", T) * args.B})
        write_jsonl(args.out / "infer_sweep.jsonl", rows)
    write_json(args.out / "infer_env.json", {**env_info(), "args": vars(args)})


if __name__ == "__main__":
    main()
