"""Sensitivity probes and allocation rules for P3 (nonuniform sparsity) and Q3 (mixed precision).

P3 allocation unit = one full Transformer block (all 7 eligible projections share s_l).
Sensitivity measures:
  * 'owl'  : layerwise outlier ratio of Wanda scores |W_ij| ||X_j|| (fraction > M x layer mean),
             computed on dense-model calibration statistics (Yin et al., OWL).
  * 'loss' : increase of calibration NLL when *only* block l is Wanda-pruned at sparsity s,
             for s on a grid (isolated-removal probe; ignores interactions between blocks).
Allocation rules:
  * 'linear'   : s_l = s_bar - lambda * (r_l - mean r) / (max r - min r)   (higher r = more sensitive)
  * 'knapsack' : minimize sum_l dNLL_l(s_l) s.t. sum_l s_l N_l = Z via a Lagrange multiplier on the
                 piecewise-linear probe curves (requires 'loss').
Both are followed by `exact_block_counts`: clip to [0.10, 0.85], shift to meet the budget exactly,
then integer rounding by largest remainder so the total number of zeroed eligible weights equals
round(s_bar * N_eligible) exactly.

Q3 allocation unit = one projection (or one block); bits in {2, 3, 4, 8}; sensitivity = increase of
calibration NLL when only that unit is AWQ-quantized at b bits; rule = Lagrangian knapsack on packed
bytes followed by greedy upgrades with any remaining budget.
"""
from __future__ import annotations

import math

import torch

S_MIN, S_MAX = 0.10, 0.85


# ------------------------------------------------------------------------------- exact budgets
def exact_block_counts(s_raw: list[float], n_per_block: list[int], s_target: float,
                       lo: float = S_MIN, hi: float = S_MAX) -> tuple[list[int], list[float]]:
    """Integer zero counts per block with sum == round(s_target * sum N) and lo <= z/N <= hi."""
    N = sum(n_per_block)
    Z = round(s_target * N)

    def total(c):
        return sum(min(max(s + c, lo), hi) * n for s, n in zip(s_raw, n_per_block))
    a, b = -2.0, 2.0
    for _ in range(200):  # bisection on a common shift c
        mid = (a + b) / 2
        (a, b) = (mid, b) if total(mid) < Z else (a, mid)
    s = [min(max(x + b, lo), hi) for x in s_raw]
    z = [min(math.floor(si * n), math.floor(hi * n)) for si, n in zip(s, n_per_block)]
    z = [max(zi, math.ceil(lo * n)) for zi, n in zip(z, n_per_block)]
    rem = Z - sum(z)
    frac = sorted(range(len(z)), key=lambda i: -(s[i] * n_per_block[i] - math.floor(s[i] * n_per_block[i])))
    k = 0
    while rem != 0:
        i = frac[k % len(z)]
        step = 1 if rem > 0 else -1
        new = z[i] + step
        if math.ceil(lo * n_per_block[i]) <= new <= math.floor(hi * n_per_block[i]):
            z[i] = new
            rem -= step
        k += 1
        if k > 10 * len(z) * (abs(rem) + 1):
            raise RuntimeError("cannot meet budget within bounds")
    assert sum(z) == Z
    return z, [zi / n for zi, n in zip(z, n_per_block)]


def split_block_zeros(z_block: int, numels: dict[str, int], rows: dict[str, int]) -> dict[str, int]:
    """Spread a block's zero count over its matrices proportionally (largest remainder)."""
    tot = sum(numels.values())
    raw = {k: z_block * v / tot for k, v in numels.items()}
    out = {k: math.floor(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: -(raw[k] - out[k]))[: z_block - sum(out.values())]:
        out[k] += 1
    assert sum(out.values()) == z_block
    return out


# ------------------------------------------------------------------------------- P3 rules
def linear_rule(r: list[float], s_target: float, lam: float) -> list[float]:
    m, span = sum(r) / len(r), (max(r) - min(r)) or 1.0
    return [s_target - lam * (x - m) / span for x in r]


def interp(curve: list[tuple[float, float]], s: float) -> float:
    pts = sorted(curve)
    if s <= pts[0][0]:
        return pts[0][1] * s / pts[0][0] if pts[0][0] > 0 else pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if s <= x1:
            return y0 + (y1 - y0) * (s - x0) / (x1 - x0)
    return pts[-1][1]


def monotone_curve(curve: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Running max over increasing sparsity: probe noise may not make more pruning look better."""
    out, m = [], float("-inf")
    for x, y in sorted(curve):
        m = max(m, y)
        out.append((x, m))
    return out


def monotone_bits(dnll: dict[int, float]) -> dict[int, float]:
    """Running max over decreasing bit width: fewer bits never scored as less harmful."""
    out, m = {}, float("-inf")
    for b in sorted(dnll, reverse=True):
        m = max(m, dnll[b])
        out[b] = m
    return out


def knapsack_rule(curves: list[list[tuple[float, float]]], s_target: float, step: float = 0.01,
                  lo=S_MIN, hi=S_MAX) -> list[float]:
    """Lagrangian: each block picks argmin_s dNLL_l(s) - mu * s; bisect mu to hit the mean target.
    Curves are made monotone (running max) before interpolation."""
    curves = [monotone_curve(c) for c in curves]
    grid = [round(lo + i * step, 6) for i in range(int(round((hi - lo) / step)) + 1)]
    tab = [[interp(c, s) for s in grid] for c in curves]

    def pick(mu):
        return [grid[min(range(len(grid)), key=lambda j: t[j] - mu * grid[j])] for t in tab]
    a, b = 0.0, 1e3
    for _ in range(100):
        mid = (a + b) / 2
        (a, b) = (mid, b) if sum(pick(mid)) / len(curves) < s_target else (a, mid)
    return pick(b)


# ------------------------------------------------------------------------------- Q3 rule
def bits_knapsack(units: list[dict], budget_bytes: int, fixed_bytes: int) -> dict:
    """units: [{key, cost: {b: bytes}, dnll: {b: value}}]. Minimize sum dnll subject to
    fixed_bytes + sum cost <= budget. Probe values are made monotone in bit width first.
    Lagrangian bisection, then greedy upgrades by gain/byte that also spend budget on zero-gain
    upgrades (largest remaining sensitivity first) so that unused bytes are not left on the table."""
    units = [{**u, "dnll_raw": u["dnll"], "dnll": monotone_bits(u["dnll"])} for u in units]
    avail = budget_bytes - fixed_bytes

    def pick(mu):
        return {u["key"]: min(u["cost"], key=lambda b: u["dnll"][b] + mu * u["cost"][b]) for u in units}

    def cost(ch):
        return sum(u["cost"][ch[u["key"]]] for u in units)
    lo_mu, hi_mu = 0.0, 1.0
    while cost(pick(hi_mu)) > avail and hi_mu < 1e12:
        hi_mu *= 2
    if cost(pick(hi_mu)) > avail:
        raise RuntimeError("budget infeasible even at the lowest precision")
    for _ in range(200):
        mid = (lo_mu + hi_mu) / 2
        (lo_mu, hi_mu) = (lo_mu, mid) if cost(pick(mid)) <= avail else (mid, hi_mu)
    ch = pick(hi_mu)
    by_key = {u["key"]: u for u in units}
    while True:  # greedy upgrades with leftover budget
        left = avail - cost(ch)
        best = None
        for k, b in ch.items():
            u = by_key[k]
            for b2 in u["cost"]:
                dc = u["cost"][b2] - u["cost"][b]
                gain = u["dnll"][b] - u["dnll"][b2]
                if dc > 0 and dc <= left and b2 > b and gain >= 0:
                    cand = (gain / dc, u["dnll"][b], -dc, k, b2)
                    if best is None or cand > best:
                        best = cand
        if best is None:
            break
        ch[best[3]] = best[4]
    total = fixed_bytes + cost(ch)
    assert total <= budget_bytes
    return {"bits": ch, "total_bytes": total, "budget_bytes": budget_bytes,
            "predicted_sum_dnll": sum(by_key[k]["dnll"][b] for k, b in ch.items())}


def owl_ratios(wanda_scores_per_layer: list[list[torch.Tensor]], m: float = 5.0) -> list[float]:
    out = []
    for mats in wanda_scores_per_layer:
        mean = sum(s.sum().item() for s in mats) / sum(s.numel() for s in mats)
        out.append(sum((s > m * mean).sum().item() for s in mats) / sum(s.numel() for s in mats))
    return out
