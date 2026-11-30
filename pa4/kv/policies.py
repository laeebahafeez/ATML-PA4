"""Compressed-cache policies at one case-specific matched INT4 budget (Task 2C, C2-C4).

All policies act on the FP16 cache of the pre-question context (L tokens) right after its prefill.
Budget B(L) = actual packed bytes of the uniform INT4 channel-wise-K / token-wise-V reference
(= manual M_4(L), verified by real packing).

  fp16          unchanged reference
  evict_recent  FP16: 8 sinks + the most recent positions                  (C2 i)
  evict_qaware  FP16: 8 sinks + 64 recent + highest question-attention     (C2 ii)
  int4_token    INT4, token-wise K and token-wise V                         (C3 i)
  int4_kchan    INT4, channel-wise K / token-wise V (the budget reference)  (C3 ii)
  hybrid        FP16: 8 sinks + 64 recent + top question-attention (+ residual);
                rest INT2 channel-wise K / token-wise V in complete 64-token groups   (C4)

Retention granularity (eviction and hybrid): selected independently per (layer, KV head); all
query heads of a GQA group share their KV head's selection. Question-aware selections store int16
position indices per (layer, KV head); the sink+recent rule needs only two range boundaries per
cache (8 bytes, counted). Eviction keeps the largest number N of FP16 positions with total bytes <= B.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .quant import GROUP, fake_quant_tokens, manual_bytes, pack_tokens

METHODS = ("fp16", "evict_recent", "evict_qaware", "int4_token", "int4_kchan", "hybrid")
SINKS, RECENT = 8, 64
IDX_BYTES = 2      # int16 position index
RANGE_BYTES = 8    # two int32 boundaries for sink+recent


def cache_kv(cache, i):
    layer = cache.layers[i]
    return layer.keys, layer.values


def set_cache_kv(cache, i, k, v):
    layer = cache.layers[i]
    layer.keys, layer.values = k.contiguous(), v.contiguous()


def shape_info(cache):
    k, _ = cache_kv(cache, 0)
    return {"n_layers": len(cache.layers), "n_kv": k.shape[1], "d": k.shape[-1]}


@dataclass
class Compressed:
    method: str
    L: int
    budget_bytes: int
    bytes: dict = field(default_factory=dict)          # realized byte breakdown of the context cache
    kept: list | None = None                           # per layer [H_kv, n] original positions kept FP16
    recon: dict = field(default_factory=dict)
    quant_layouts: tuple | None = None                 # (K layout, V layout, bits) for tail handling
    n_fp16_positions: int | None = None
    n_low_positions: int | None = None


# ------------------------------------------------------------------------------------ budgets
def eviction_capacity(L, n_layers, n_kv, d, budget, per_pos_index: bool) -> int:
    per_pos = n_layers * n_kv * (4 * d + (IDX_BYTES if per_pos_index else 0))
    fixed = 0 if per_pos_index else RANGE_BYTES
    return max(0, min(L, (budget - fixed) // per_pos))


def hybrid_split(L, n_layers, n_kv, d, budget, low_bits=2, forced=SINKS + RECENT):
    """Largest number of selected FP16 positions such that FP16 (+indices) + INT2 groups <= budget.
    Returns (n_selected, n_fp16_total, n_low) with n_low a multiple of 64."""
    grp = GROUP * low_bits // 8 + 4
    for n_sel in range(L - forced, -1, -1):
        rest = L - forced - n_sel
        n_low = (rest // GROUP) * GROUP
        n_fp = L - n_low
        per_head = n_fp * (4 * d + IDX_BYTES) + 2 * d * (n_low // GROUP) * grp
        if n_layers * n_kv * per_head <= budget:
            return n_sel, n_fp, n_low
    raise RuntimeError("hybrid cannot meet budget")


# ------------------------------------------------------------------------------------ selection
def forced_positions(L, sinks=SINKS, recent=RECENT, device=None):
    f = torch.zeros(L, dtype=torch.bool, device=device)
    f[: min(sinks, L)] = True
    f[max(0, L - recent):] = True
    return f


def select(scores_h: torch.Tensor | None, L: int, n: int, rule: str, device=None) -> torch.Tensor:
    """Return sorted original positions (length n) for one KV head."""
    forced = forced_positions(L, device=device)
    if rule == "recent":
        keep = torch.zeros(L, dtype=torch.bool, device=device)
        keep[: min(SINKS, L)] = True
        need = n - int(keep.sum())
        if need > 0:
            keep[L - need:] = True
        return keep.nonzero().squeeze(1)
    s = scores_h.clone().float()
    s[forced] = float("inf")
    return torch.topk(s, n).indices.sort().values


# ------------------------------------------------------------------------------------ compress
@torch.no_grad()
def compress(cache, method: str, L: int, scores: list[torch.Tensor] | None = None) -> Compressed:
    si = shape_info(cache)
    nl, nkv, d = si["n_layers"], si["n_kv"], si["d"]
    budget = manual_bytes(L, nl, nkv, d, 4)
    out = Compressed(method, L, budget)
    fp16_ctx = manual_bytes(L, nl, nkv, d, 16)
    if method == "fp16":
        out.bytes = {"total": fp16_ctx, "fp16_payload": fp16_ctx}
        return out

    if method in ("evict_recent", "evict_qaware"):
        qa = method == "evict_qaware"
        n = eviction_capacity(L, nl, nkv, d, budget, per_pos_index=qa)
        if n < SINKS + RECENT:
            raise RuntimeError(f"budget keeps only {n} positions (< sinks + recent)")
        kept = []
        for i in range(nl):
            k, v = cache_kv(cache, i)
            idx = torch.stack([select(scores[i][h] if qa else None, L, n, "qaware" if qa else "recent", k.device)
                               for h in range(nkv)])                       # [H_kv, n]
            g = idx[None, :, :, None].expand(k.shape[0], nkv, n, d)
            set_cache_kv(cache, i, k.gather(2, g), v.gather(2, g))
            kept.append(idx.cpu())
        payload = nl * nkv * 4 * d * n
        idx_b = nl * nkv * n * IDX_BYTES if qa else RANGE_BYTES
        out.bytes = {"fp16_payload": payload, "indices": idx_b, "total": payload + idx_b}
        out.kept, out.n_fp16_positions = kept, n
        return out

    if method in ("int4_token", "int4_kchan"):
        klay = "token" if method == "int4_token" else "channel"
        Lq = (L // GROUP) * GROUP
        tot = {"k_packed": 0, "v_packed": 0}
        num = {"k": 0.0, "v": 0.0}
        den = {"k": 0.0, "v": 0.0}
        for i in range(nl):
            k, v = cache_kv(cache, i)
            if Lq:
                pk = pack_tokens(k[:, :, :Lq], 4, klay)
                pv = pack_tokens(v[:, :, :Lq], 4, "token")
                tot["k_packed"] += pk["bytes"]
                tot["v_packed"] += pv["bytes"]
                kh, vh = k.clone(), v.clone()
                kh[:, :, :Lq] = fake_quant_tokens(k[:, :, :Lq], 4, klay)
                vh[:, :, :Lq] = fake_quant_tokens(v[:, :, :Lq], 4, "token")
                num["k"] += (kh - k).float().pow(2).sum().item(); den["k"] += k.float().pow(2).sum().item()
                num["v"] += (vh - v).float().pow(2).sum().item(); den["v"] += v.float().pow(2).sum().item()
                set_cache_kv(cache, i, kh, vh)
        tail = nl * nkv * 4 * d * (L - Lq)
        out.bytes = {**tot, "fp16_tail": tail, "total": tot["k_packed"] + tot["v_packed"] + tail}
        out.recon = {f"{x}_rel_sq_err": num[x] / max(den[x], 1e-30) for x in "kv"}
        out.quant_layouts = (klay, "token", 4)
        if method == "int4_kchan":
            assert out.bytes["total"] == budget, (out.bytes, budget)
        return out

    if method == "hybrid":
        n_sel, n_fp, n_low = hybrid_split(L, nl, nkv, d, budget)
        kept, num, den = [], {"k": 0.0, "v": 0.0}, {"k": 0.0, "v": 0.0}
        lowb = 0
        for i in range(nl):
            k, v = cache_kv(cache, i)
            ks, vs, keep_l = [], [], []
            for h in range(nkv):
                s = scores[i][h].clone().float()
                s[forced_positions(L, device=s.device)] = float("inf")
                order = torch.argsort(s, descending=True)
                fp_idx = order[:n_fp].sort().values           # forced + selected + residual (FP16)
                low_idx = order[n_fp:].sort().values          # lowest-scored, multiple of 64 (INT2)
                kl, vl = k[:, h:h + 1, low_idx], v[:, h:h + 1, low_idx]
                if n_low:
                    kq = fake_quant_tokens(kl, 2, "channel")
                    vq = fake_quant_tokens(vl, 2, "token")
                    lowb += pack_tokens(kl, 2, "channel")["bytes"] + pack_tokens(vl, 2, "token")["bytes"]
                    num["k"] += (kq - kl).float().pow(2).sum().item(); den["k"] += kl.float().pow(2).sum().item()
                    num["v"] += (vq - vl).float().pow(2).sum().item(); den["v"] += vl.float().pow(2).sum().item()
                else:
                    kq, vq = kl, vl
                ks.append(torch.cat([kq, k[:, h:h + 1, fp_idx]], dim=2))   # storage: [INT2 ..., FP16 ...]
                vs.append(torch.cat([vq, v[:, h:h + 1, fp_idx]], dim=2))
                keep_l.append(fp_idx)
            set_cache_kv(cache, i, torch.cat(ks, 1), torch.cat(vs, 1))
            kept.append(torch.stack(keep_l).cpu())
        payload = nl * nkv * 4 * d * n_fp
        idx_b = nl * nkv * n_fp * IDX_BYTES
        out.bytes = {"fp16_payload": payload, "indices": idx_b, "int2_packed": lowb, "total": payload + idx_b + lowb}
        assert out.bytes["total"] <= budget
        out.recon = {f"{x}_rel_sq_err_low_positions": num[x] / max(den[x], 1e-30) for x in "kv"}
        out.kept, out.n_fp16_positions, out.n_low_positions = kept, n_fp, n_low
        out.bytes["n_selected_beyond_safeguards"] = n_sel
        return out
    raise ValueError(method)


class TailQuantizer:
    """Keeps 'complete 64-token groups are quantized' true as tokens are appended (INT4 methods)."""

    def __init__(self, comp: Compressed, start: int):
        self.lay = comp.quant_layouts
        self.q_end = (start // GROUP) * GROUP if self.lay else None

    @torch.no_grad()
    def __call__(self, cache):
        if not self.lay:
            return
        S = cache.get_seq_length()
        while S - self.q_end >= GROUP:
            a, b = self.q_end, self.q_end + GROUP
            for i in range(len(cache.layers)):
                k, v = cache_kv(cache, i)
                k[:, :, a:b] = fake_quant_tokens(k[:, :, a:b], self.lay[2], self.lay[0])
                v[:, :, a:b] = fake_quant_tokens(v[:, :, a:b], self.lay[2], self.lay[1])
            self.q_end = b


def evidence_retention(kept: list | None, ev_tokens: list[int]) -> dict | None:
    """Fraction of gold-evidence token positions kept in FP16, averaged over (layer, KV head)."""
    if kept is None or not ev_tokens:
        return None
    ev = torch.tensor(ev_tokens)
    fr = [torch.isin(ev, k_h).float().mean().item() for k in kept for k_h in k]
    return {"mean_over_layer_heads": sum(fr) / len(fr), "min": min(fr), "all_heads_full": float(min(fr) == 1.0)}
