"""Paired bootstrap confidence intervals (shared by all tasks)."""
from __future__ import annotations

import math

import torch


def _idx(n, n_boot, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, n, (n_boot, n), generator=g)


def paired_bootstrap_ppl(a: list[dict], b: list[dict], n_boot: int = 10_000, seed: int = 6304) -> dict:
    """a, b: per-window {'nll_sum','n'} on identical windows. Resample whole windows, recompute pooled
    token NLL before exponentiating; returns PPL(b) - PPL(a) and NLL(b) - NLL(a)."""
    assert len(a) == len(b) and all(x["n"] == y["n"] for x, y in zip(a, b))
    na = torch.tensor([x["nll_sum"] for x in a], dtype=torch.float64)
    nb = torch.tensor([x["nll_sum"] for x in b], dtype=torch.float64)
    cnt = torch.tensor([x["n"] for x in a], dtype=torch.float64)
    idx = _idx(len(a), n_boot, seed)
    c = cnt[idx].sum(1)
    pa, pb = torch.exp(na[idx].sum(1) / c), torch.exp(nb[idx].sum(1) / c)
    d = pb - pa
    point = math.exp(nb.sum() / cnt.sum()) - math.exp(na.sum() / cnt.sum())
    dn = (nb[idx].sum(1) - na[idx].sum(1)) / c
    return {"ppl_diff": point, "ppl_diff_ci95": [d.quantile(0.025).item(), d.quantile(0.975).item()],
            "nll_diff": ((nb.sum() - na.sum()) / cnt.sum()).item(),
            "nll_diff_ci95": [dn.quantile(0.025).item(), dn.quantile(0.975).item()],
            "n_windows": len(a), "n_boot": n_boot}


def paired_bootstrap_mean(a: list[float], b: list[float], n_boot: int = 10_000, seed: int = 6304,
                          scale: float = 100.0) -> dict:
    """Mean(b) - mean(a) over paired items (e.g. HellaSwag correctness), in percentage points."""
    assert len(a) == len(b)
    ta, tb = torch.tensor(a, dtype=torch.float64), torch.tensor(b, dtype=torch.float64)
    idx = _idx(len(a), n_boot, seed)
    d = (tb[idx] - ta[idx]).mean(1) * scale
    return {"diff": (tb - ta).mean().item() * scale,
            "ci95": [d.quantile(0.025).item(), d.quantile(0.975).item()],
            "n": len(a), "n_boot": n_boot, "unit": "percentage points" if scale == 100 else "raw"}
