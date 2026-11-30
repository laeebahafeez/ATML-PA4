"""Unstructured per-output-row pruning (magnitude / Wanda), 2:4 masks and diagnostics (P1-P3)."""
from __future__ import annotations

import torch

from .calib import GROUP_OF, Stats, output_error, sequential
from .model import ELIGIBLE, proj


def row_counts(n_rows: int, n_zero: int, device=None) -> torch.Tensor:
    """Distribute an exact number of zeros over rows (first `rem` rows get one extra)."""
    base, rem = divmod(n_zero, n_rows)
    c = torch.full((n_rows,), base, dtype=torch.long, device=device)
    c[:rem] += 1
    return c


def score(method: str, w: torch.Tensor, stats: Stats | None) -> torch.Tensor:
    if method == "magnitude":
        return w.abs().float()
    if method == "wanda":
        return w.abs().float() * stats.col_norm[None, :]
    raise ValueError(method)


def row_mask(s: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Boolean mask of weights to ZERO: the counts[r] lowest-scoring weights of each row r."""
    order = torch.argsort(s, dim=1, stable=True)
    take = torch.arange(s.shape[1], device=s.device)[None, :] < counts[:, None]
    return torch.zeros_like(s, dtype=torch.bool).scatter_(1, order, take)


def nm_mask(s: torch.Tensor, n: int = 2, m: int = 4) -> torch.Tensor:
    """N:M mask to ZERO: within every m contiguous input channels of a row keep the n best."""
    out, d = s.shape
    g = s.view(out, d // m, m)
    keep = torch.zeros_like(g, dtype=torch.bool).scatter_(2, g.topk(n, dim=2).indices, True)
    return ~keep.view(out, d)


def score_summary(s: torch.Tensor, outlier_m: float = 5.0, sample: int = 1_000_000) -> dict:
    flat = s.flatten()
    if flat.numel() > sample:
        g = torch.Generator(device="cpu").manual_seed(6304)
        flat = flat[torch.randint(flat.numel(), (sample,), generator=g).to(flat.device)]
    qs = torch.quantile(flat.float(), torch.tensor([0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99], device=flat.device))
    mean = s.mean().item()
    return {"mean": mean, "std": s.std().item(), "quantiles_1_10_25_50_75_90_99": qs.tolist(),
            "outlier_ratio": (s > outlier_m * mean).float().mean().item(), "max": s.max().item()}


@torch.no_grad()
def prune_layer(layer_idx, layer, stats: dict, method: str, zeros_per_matrix: dict | None = None,
                nm: bool = False, diagnostics: bool = True, compare_sparsity: float | None = None) -> list[dict]:
    """Prune the 7 eligible projections of one block in place.

    zeros_per_matrix: {proj_name: exact number of weights to zero} (ignored when nm=True).
    """
    recs = []
    for name in ELIGIBLE:
        m = proj(layer, name)
        st = stats[GROUP_OF[name]]
        w = m.weight.data
        sc = score(method, w, st)
        if nm:
            zmask = nm_mask(sc)
        else:
            zmask = row_mask(sc, row_counts(w.shape[0], zeros_per_matrix[name], w.device))
        w_new = w.masked_fill(zmask, 0)
        rec = {"layer": layer_idx, "proj": name, "numel": w.numel(), "zeroed": int(zmask.sum()),
               "nonzero": int((w_new != 0).sum())}
        rec["sparsity"] = rec["zeroed"] / rec["numel"]
        if diagnostics:
            rec["calib_output_error"] = output_error(w, w_new, st.gram)
            if method == "wanda":
                rec["wanda_score"] = score_summary(sc)
            if compare_sparsity is not None and not nm:
                # overlap of magnitude vs Wanda pruned sets at this matrix's count (RQ1)
                other = row_mask(score("magnitude" if method == "wanda" else "wanda", w, st),
                                 row_counts(w.shape[0], zeros_per_matrix[name], w.device))
                inter = (zmask & other).sum().item()
                rec["jaccard_magnitude_vs_wanda"] = inter / max((zmask | other).sum().item(), 1)
        m.weight.data.copy_(w_new)
        recs.append(rec)
    return recs


def uniform_zero_counts(model, sparsity: float) -> dict[int, dict[str, int]]:
    """Same per-row sparsity everywhere: round(s * d_in) zeros in every row."""
    from .model import eligible_linears
    out = {}
    for e in eligible_linears(model):
        r, c = e.module.weight.shape
        out.setdefault(e.layer, {})[e.name] = r * round(sparsity * c)
    return out


def prune_model(model, calib_ids, method: str, zeros: dict[int, dict[str, int]] | None, nm: bool = False,
                mb: int = 8, device="cuda", diagnostics=True):
    """Sequential calibration pruning: block i is pruned using inputs from pruned blocks < i."""
    def cb(i, layer, stats):
        return prune_layer(i, layer, stats, method, None if zeros is None else zeros[i], nm=nm,
                           diagnostics=diagnostics, compare_sparsity=0 if diagnostics else None)
    recs, secs = sequential(model, calib_ids, cb, mb=mb, device=device)
    return [r for block in recs for r in block], secs
