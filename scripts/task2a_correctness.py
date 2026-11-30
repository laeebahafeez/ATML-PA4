"""Task 2A (A1/A2) saved correctness evidence: causality by perturbing future K/V, output and
gradient errors vs an FP32 reference, an all-masked row, and extreme scores, for dense, tiled and
SDPA attention on every available device and dtype.

    python scripts/task2a_correctness.py            # -> results/task2a/correctness.jsonl
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pa4.attention import dense_attention, max_err, sdpa_attention, tiled_attention  # noqa: E402
from pa4.common import SEED, env_info, write_json, write_jsonl  # noqa: E402

FNS = {"dense": dense_attention, "tiled_b64": lambda q, k, v: tiled_attention(q, k, v, block_q=64, block_k=64),
       "sdpa": sdpa_attention}


def inputs(L, dtype, device, scale=1.0, B=2, H=4, d=64, seed=SEED):
    g = torch.Generator().manual_seed(seed)
    q, k, v, do = (torch.randn(B, H, L, d, generator=g) for _ in range(4))
    q, k = q * scale, k * scale
    return [t.to(device, dtype) for t in (q, k, v)], do.to(device, dtype)


def run(fn, q, k, v, do, mask=None):
    q, k, v = (t.detach().clone().requires_grad_(True) for t in (q, k, v))
    out = fn(q, k, v) if mask is None else dense_attention(q, k, v, mask=mask)
    g = torch.autograd.grad(out, (q, k, v), do)
    return [out.detach(), *g]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--L", type=int, default=512)
    p.add_argument("--out", type=Path, default=Path("results/task2a"))
    a = p.parse_args()
    devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    rows = []
    for dev in devs:
        for dt in ([torch.float32] + ([torch.float16] if dev == "cuda" else [])):
            dname = str(dt).split(".")[-1]
            (q, k, v), do = inputs(a.L, dt, dev)
            ref = run(dense_attention, *(t.float() for t in (q, k, v)), do.float())
            for name, fn in FNS.items():
                got = run(fn, q, k, v, do)
                errs = {n: max_err(x, r) for n, x, r in zip(("out", "dq", "dk", "dv"), got, ref)}
                # causality: perturb keys/values after position t, outputs <= t must not change
                leak = 0.0
                with torch.no_grad():
                    base = fn(q, k, v).float()
                    for t in (0, a.L // 3, a.L - 2):
                        k2, v2 = k.clone(), v.clone()
                        k2[:, :, t + 1:] += 3 * torch.randn_like(k2[:, :, t + 1:])
                        v2[:, :, t + 1:] += 3 * torch.randn_like(v2[:, :, t + 1:])
                        leak = max(leak, (fn(q, k2, v2).float()[:, :, :t + 1] - base[:, :, :t + 1]).abs().max().item())
                # extreme scores (|s| ~ 1e3 in fp32, ~3e2 in fp16 where 65504 bounds the logits)
                sc = 12.0 if dt == torch.float32 else 6.0
                (qe, ke, ve), doe = inputs(128, dt, dev, scale=sc)
                eref = run(dense_attention, *(t.double() for t in (qe, ke, ve)), doe.double())
                egot = run(fn, qe, ke, ve, doe)
                rows.append({"device": dev, "dtype": dname, "method": name, "L": a.L,
                             "err_vs_fp32_reference": errs, "causality_max_abs_change_before_t": leak,
                             "extreme_scores": {"input_scale": sc, "max_abs_score": float((qe.float() @ ke.float().transpose(-1, -2)).abs().max() / 8),
                                                **{n: max_err(x, r) for n, x, r in zip(("out", "dq", "dk", "dv"), egot, eref)}}})
                print(dev, dname, name, "out_err=%.2e dq_err=%.2e causal_leak=%.1e" % (errs["out"]["max_abs"], errs["dq"]["max_abs"], leak), flush=True)
            # all-masked query row (dense reference implementation; SDPA/tiled are causal-only here)
            mask = torch.ones(a.L, a.L, dtype=torch.bool, device=dev).tril()
            mask[5] = False
            out, dq, dk, dv = run(None, q, k, v, do, mask=mask)
            rows.append({"device": dev, "dtype": dname, "method": "dense", "case": "all_masked_row",
                         "row_output_abs_max": out[:, :, 5].abs().max().item(),
                         "all_finite": bool(all(torch.isfinite(x).all() for x in (out, dq, dk, dv)))})
    write_jsonl(a.out / "correctness.jsonl", rows)
    write_json(a.out / "correctness_env.json", env_info())
    print("wrote", a.out / "correctness.jsonl")


if __name__ == "__main__":
    main()
