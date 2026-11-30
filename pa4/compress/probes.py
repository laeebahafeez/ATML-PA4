"""Calibration-only sensitivity probes for P3 and Q3 (never touch evaluation splits)."""
from __future__ import annotations

import time
from types import SimpleNamespace

import torch

from .alloc import owl_ratios
from .calib import GROUPS, mean_nll, sequential
from .model import ELIGIBLE, layers, proj
from .prune import prune_layer, score
from .quant import apply_scale, awq_layer, fake_quant, packed_matrix_bytes


def _layer_copy(layer):
    return {k: v.detach().clone() for k, v in layer.state_dict().items()}


@torch.no_grad()
def prune_probes(model, calib_ids, probe_ids, grid=(0.10, 0.25, 0.50, 0.75, 0.85), mb=8, device="cuda",
                 owl_m=5.0, log=print) -> dict:
    """Dense-model statistics -> OWL outlier ratios; then isolated per-block Wanda probes."""
    t0 = time.perf_counter()
    norms = {}

    def cb(i, layer, st):
        norms[i] = {g: st[g].col_norm.clone() for g in GROUPS}
        mats = [score("wanda", proj(layer, n).weight, SimpleNamespace(col_norm=norms[i][g]))
                for g, ns in GROUPS.items() for n in ns]
        return owl_ratios([mats], owl_m)[0]
    owl, _ = sequential(model, calib_ids, cb, mb=mb, device=device)
    stats_t = time.perf_counter() - t0
    base = mean_nll(model, probe_ids, device=device)
    curves = []
    for i, layer in enumerate(layers(model)):
        keep = _layer_copy(layer)
        st = {g: SimpleNamespace(col_norm=norms[i][g], gram=None) for g in GROUPS}
        cur = []
        for s in grid:
            zeros = {n: proj(layer, n).weight.shape[0] * round(s * proj(layer, n).weight.shape[1]) for n in ELIGIBLE}
            prune_layer(i, layer, st, "wanda", zeros, diagnostics=False)
            cur.append((s, mean_nll(model, probe_ids, device=device) - base))
            layer.load_state_dict(keep)
        curves.append(cur)
        log(f"prune probe block {i}: " + " ".join(f"{s:.2f}:{d:+.4f}" for s, d in cur))
    return {"owl_ratio": owl, "owl_m": owl_m, "base_nll": base, "grid": list(grid), "curves": curves,
            "n_probe_seqs": len(probe_ids), "stats_seconds": stats_t,
            "total_seconds": time.perf_counter() - t0}


@torch.no_grad()
def quant_probes(model, calib_ids, probe_ids, bits=(2, 3, 4, 8), unit="projection", mb=8, device="cuda",
                 n_grid=20, log=print) -> dict:
    """AWQ scales searched per uniform bit width on dense statistics (not applied), then per unit:
    fold that bit width's scales into the block (function-preserving), round only the unit, measure
    calibration NLL increase, restore."""
    t0 = time.perf_counter()
    cfg = model.config
    scales = {b: {} for b in bits}

    def cb(i, layer, st):
        for b in bits:
            for r in awq_layer(i, layer, st, {n: b for n in ELIGIBLE}, cfg, n_grid, apply=False):
                scales[b].setdefault(i, {})[r["group"]] = r["scale"]
    sequential(model, calib_ids, cb, mb=mb, device=device)
    base = mean_nll(model, probe_ids, device=device)
    units = []
    for i, layer in enumerate(layers(model)):
        keep = _layer_copy(layer)
        members = [[n] for n in ELIGIBLE] if unit == "projection" else [list(ELIGIBLE)]
        for mem in members:
            u = {"key": f"{i}." + ("block" if unit == "block" else mem[0]), "layer": i, "projs": mem,
                 "cost": {}, "dnll": {}}
            for b in bits:
                for g in GROUPS:
                    apply_scale(layer, g, scales[b][i][g], cfg)
                for n in mem:
                    w = proj(layer, n).weight
                    w.data.copy_(fake_quant(w.data, b))
                u["dnll"][b] = mean_nll(model, probe_ids, device=device) - base
                u["cost"][b] = sum(packed_matrix_bytes(*proj(layer, n).weight.shape, b) for n in mem)
                layer.load_state_dict(keep)
            units.append(u)
            log(f"quant probe {u['key']}: " + " ".join(f"{b}b:{u['dnll'][b]:+.4f}" for b in bits))
    return {"unit": unit, "bits": list(bits), "base_nll": base, "units": units, "n_probe_seqs": len(probe_ids),
            "seconds": time.perf_counter() - t0}
