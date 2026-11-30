"""Group-wise asymmetric weight-only PTQ (Q1), AWQ-style scaling (Q2) and packing (Q1-Q3).

Fixed conventions (identical for Q1/Q2/Q3):
  * groups of G=128 consecutive input columns within each output row; inputs padded with zeros to
    a multiple of G if needed (no padding is needed for Qwen2.5-1.5B: 1536 and 8960 are multiples);
  * per group: scale = (w_max - w_min) / (2^b - 1) stored as FP16, zero-point
    z = clamp(round(-w_min / scale), 0, 2^b - 1) stored as uint8;
  * q = clamp(round(w / scale) + z, 0, 2^b - 1) (round-half-to-even), w_hat = (q - z) * scale;
  * payload packed densely: b bits per weight, little-endian within each 8-value chunk
    (8 values -> b bytes), so one group of 128 weights takes 16*b bytes;
  * serialized bytes per group = 16*b + 2 (scale) + 1 (zero) = 16b + 3.
"""
from __future__ import annotations

import math

import torch

from .calib import GROUPS, Stats, output_error, sequential
from .model import ELIGIBLE, proj

GROUP_SIZE = 128
META_BYTES_PER_GROUP = 3  # FP16 scale + uint8 zero-point


def _grouped(w: torch.Tensor, g: int):
    out, d = w.shape
    pad = (-d) % g
    if pad:
        w = torch.nn.functional.pad(w, (0, pad))
    return w.reshape(out, -1, g), pad


def quantize(w: torch.Tensor, bits: int, g: int = GROUP_SIZE):
    """Return (q uint8 [out, ngroups, g], scale fp16 [out, ngroups], zero uint8, w_hat like w)."""
    qmax = 2 ** bits - 1
    wg, pad = _grouped(w.float(), g)
    wmin, wmax = wg.amin(-1), wg.amax(-1)
    scale = ((wmax - wmin) / qmax).clamp_min(1e-8).half().float()  # what is stored
    zero = torch.round(-wmin / scale).clamp(0, qmax)
    q = (torch.round(wg / scale[..., None]) + zero[..., None]).clamp(0, qmax)
    w_hat = ((q - zero[..., None]) * scale[..., None]).reshape(w.shape[0], -1)
    if pad:
        w_hat = w_hat[:, :-pad]
    return q.to(torch.uint8), scale.half(), zero.to(torch.uint8), w_hat.to(w.dtype)


def fake_quant(w: torch.Tensor, bits: int, g: int = GROUP_SIZE) -> torch.Tensor:
    return quantize(w, bits, g)[3]


def pack_bits(q: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack uint8 values (< 2^bits) into a dense uint8 bitstream: 8 values -> `bits` bytes."""
    flat = q.flatten().to(torch.int64)
    pad = (-flat.numel()) % 8
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    chunks = flat.view(-1, 8)
    word = (chunks << (bits * torch.arange(8, device=q.device))).sum(1)  # <= 64 bits
    out = torch.stack([(word >> (8 * j)) & 0xFF for j in range(bits)], dim=1)
    return out.to(torch.uint8).flatten()


def unpack_bits(buf: torch.Tensor, bits: int, n: int) -> torch.Tensor:
    b = buf.to(torch.int64).view(-1, bits)
    word = (b << (8 * torch.arange(bits, device=buf.device))).sum(1)
    vals = (word[:, None] >> (bits * torch.arange(8, device=buf.device))) & (2 ** bits - 1)
    return vals.flatten()[:n].to(torch.uint8)


def serialized_bytes(q, scale, zero, bits) -> int:
    """Bytes of an actually packed matrix: payload + FP16 scales + uint8 zero-points."""
    return pack_bits(q, bits).numel() + scale.numel() * 2 + zero.numel()


def packed_matrix_bytes(out: int, d_in: int, bits: int, g: int = GROUP_SIZE) -> int:
    ng = math.ceil(d_in / g)
    return out * ng * (math.ceil(g * bits / 8) + META_BYTES_PER_GROUP)


# ------------------------------------------------------------------------------------------ AWQ
def _o_scale_from_v(t: torch.Tensor, n_heads: int, n_kv: int, hd: int) -> torch.Tensor:
    """Expand a per-v-channel scale [n_kv*hd] to o_proj input channels [n_heads*hd] (GQA)."""
    rep = n_heads // n_kv
    return t.view(n_kv, 1, hd).expand(n_kv, rep, hd).reshape(n_heads * hd)


def _v_stat_from_o(x: torch.Tensor, n_heads: int, n_kv: int, hd: int) -> torch.Tensor:
    rep = n_heads // n_kv
    return x.view(n_kv, rep, hd).mean(1).reshape(n_kv * hd)


def awq_group_search(ws: list[torch.Tensor], bits: list[int], st: Stats, n_grid: int = 20,
                     expand=None, reduce=None) -> dict:
    """AWQ scale search for weights sharing one input: s = mean|x|^alpha, normalized by
    sqrt(max*min), alpha in {0, 1/n_grid, ..., (n_grid-1)/n_grid}; objective = summed exact output
    error tr(dW G dW^T) of the members over calibration tokens. alpha = 0 is plain RTN.
    `expand`/`reduce` map between a constrained scale vector and input channels (GQA o_proj)."""
    xm = st.mean_abs if reduce is None else reduce(st.mean_abs)
    G = st.gram
    fast = G.is_cuda  # FP16 tensor-core error on a normalized Gram (search only; reported errors are FP32)
    if fast:
        g_scale = G.abs().max().clamp_min(1e-30)
        G16 = (G / g_scale).half()

    def sq_err(wf, w_hat):
        if not fast:
            return output_error(wf, w_hat, G)["sq_err"]
        d = (w_hat - wf)
        d_scale = d.abs().max().clamp_min(1e-30)
        d16 = (d / d_scale).half()
        return ((d16 @ G16).float() * d16.float()).sum().item() * (g_scale * d_scale ** 2).item()
    best, curve = None, []
    for i in range(n_grid):
        a = i / n_grid
        t = xm.pow(a).clamp_min(1e-4)
        t = t / (t.max() * t.min()).sqrt()
        s = t if expand is None else expand(t)
        err = 0.0
        for w, b in zip(ws, bits):
            wf = w.float()
            w_hat = fake_quant(wf * s[None], b).float() / s[None]
            err += sq_err(wf, w_hat)
        curve.append({"alpha": a, "sq_err": err})
        if best is None or err < best[1]:
            best = (a, err, t)
    return {"alpha": best[0], "sq_err": best[1], "rtn_sq_err": curve[0]["sq_err"], "curve": curve, "t": best[2]}


@torch.no_grad()
def apply_scale(layer, group: str, t: torch.Tensor, cfg) -> None:
    """Fold s into the producer of the group's input (function-preserving before rounding)."""
    t = t.to(layer.input_layernorm.weight.device)
    if group == "attn_in":
        layer.input_layernorm.weight.div_(t.to(layer.input_layernorm.weight.dtype))
        for n in GROUPS[group]:
            proj(layer, n).weight.mul_(t[None].to(proj(layer, n).weight.dtype))
    elif group == "mlp_in":
        layer.post_attention_layernorm.weight.div_(t.to(layer.post_attention_layernorm.weight.dtype))
        for n in GROUPS[group]:
            proj(layer, n).weight.mul_(t[None].to(proj(layer, n).weight.dtype))
    elif group == "down_in":
        up, down = layer.mlp.up_proj, layer.mlp.down_proj
        up.weight.div_(t[:, None].to(up.weight.dtype))      # act(gate) * (up x / s) = (.)/s
        down.weight.mul_(t[None].to(down.weight.dtype))
    elif group == "o_in":  # t is per v-channel; o input = repeated v channels (GQA)
        v, o = layer.self_attn.v_proj, layer.self_attn.o_proj
        v.weight.div_(t[:, None].to(v.weight.dtype))
        if v.bias is not None:
            v.bias.div_(t.to(v.bias.dtype))
        s = _o_scale_from_v(t, cfg.num_attention_heads, cfg.num_key_value_heads,
                            cfg.hidden_size // cfg.num_attention_heads)
        o.weight.mul_(s[None].to(o.weight.dtype))
    else:
        raise ValueError(group)


def awq_layer(i, layer, stats, bits_of: dict[str, int], cfg, n_grid=20, apply=True) -> list[dict]:
    """Search and fold AWQ scales for the 4 input groups of block i (no rounding yet)."""
    hd = cfg.hidden_size // cfg.num_attention_heads
    nh, nkv = cfg.num_attention_heads, cfg.num_key_value_heads
    recs = []
    for g, members in GROUPS.items():
        ws = [proj(layer, n).weight for n in members]
        bits = [bits_of[n] for n in members]
        kw = {}
        if g == "o_in":
            kw = {"expand": lambda t: _o_scale_from_v(t, nh, nkv, hd),
                  "reduce": lambda x: _v_stat_from_o(x, nh, nkv, hd)}
        res = awq_group_search(ws, bits, stats[g], n_grid, **kw)
        t = res.pop("t")
        if apply:
            apply_scale(layer, g, t, cfg)
        recs.append({"layer": i, "group": g, "bits": bits, **res, "scale": t.cpu()})
    return recs


@torch.no_grad()
def quantize_layer(i, layer, bits_of: dict[str, int], stats=None, ref_weights=None) -> list[dict]:
    """Round the 7 eligible projections of block i in place; return bytes and (optionally) errors."""
    recs = []
    for n in ELIGIBLE:
        m = proj(layer, n)
        b = bits_of[n]
        q, sc, z, w_hat = quantize(m.weight.data, b)
        rec = {"layer": i, "proj": n, "bits": b, "numel": m.weight.numel(),
               "packed_bytes": serialized_bytes(q, sc, z, b),
               "formula_bytes": packed_matrix_bytes(*m.weight.shape, b)}
        assert rec["packed_bytes"] == rec["formula_bytes"], rec
        if stats is not None:
            from .calib import GROUP_OF
            ref = m.weight.data if ref_weights is None else ref_weights[n]
            rec["calib_output_error"] = output_error(ref, w_hat, stats[GROUP_OF[n]].gram)
        m.weight.data.copy_(w_hat)
        recs.append(rec)
    return recs


def projection_scales(scales: dict[str, torch.Tensor], cfg, device) -> dict[str, tuple]:
    """(row, col) factors with W' = diag(row) W diag(col) after folding all four group scales."""
    hd = cfg.hidden_size // cfg.num_attention_heads
    one = lambda n: torch.ones(n, device=device)  # noqa: E731
    H, I = cfg.hidden_size, cfg.intermediate_size
    kvd = cfg.num_key_value_heads * hd
    t = {g: scales[g].to(device).float() if g in scales else None for g in GROUPS}
    col = {"q_proj": t["attn_in"], "k_proj": t["attn_in"], "v_proj": t["attn_in"],
           "o_proj": None if t["o_in"] is None else _o_scale_from_v(t["o_in"], cfg.num_attention_heads,
                                                                   cfg.num_key_value_heads, hd),
           "gate_proj": t["mlp_in"], "up_proj": t["mlp_in"], "down_proj": t["down_in"]}
    row = {"v_proj": None if t["o_in"] is None else 1 / t["o_in"],
           "up_proj": None if t["down_in"] is None else 1 / t["down_in"]}
    rows_n = {"q_proj": H, "k_proj": kvd, "v_proj": kvd, "o_proj": H, "gate_proj": I, "up_proj": I, "down_proj": H}
    cols_n = {"q_proj": H, "k_proj": H, "v_proj": H, "o_proj": H, "gate_proj": H, "up_proj": H, "down_proj": I}
    return {n: (row.get(n) if row.get(n) is not None else one(rows_n[n]),
                col[n] if col[n] is not None else one(cols_n[n])) for n in ELIGIBLE}


def quantize_model(model, calib_ids, bits_map: dict[int, dict[str, int]], awq: bool, mb=8, device="cuda",
                   n_grid=20):
    """Q1 (awq=False) or Q2/Q3 (awq=True).

    Statistics and AWQ searches use FP16 (unrounded) block inputs, as in the AWQ reference code:
    block i is scaled (function-preserving), its rounded weights are computed and stored, but the
    outputs passed to block i+1 are computed with unrounded weights. Rounding is committed after
    the pass. Calibration output errors are reported in the original weight/input basis:
    W_hat_eq = diag(1/row) W_hat' diag(1/col), error = tr((W_hat_eq - W) G (W_hat_eq - W)^T).
    """
    cfg = model.config
    awq_recs, rounded = [], {}

    def cb(i, layer, stats):
        orig = {n: proj(layer, n).weight.data.clone() for n in ELIGIBLE}
        scales = {}
        if awq:
            for r in awq_layer(i, layer, stats, bits_map[i], cfg, n_grid):
                scales[r["group"]] = r["scale"]
                awq_recs.append(r)
        fac = projection_scales(scales, cfg, layer.input_layernorm.weight.device)
        stash = {n: proj(layer, n).weight.data.clone() for n in ELIGIBLE}
        recs = quantize_layer(i, layer, bits_map[i])
        rounded[i] = {n: proj(layer, n).weight.data.clone() for n in ELIGIBLE}
        from .calib import GROUP_OF
        for r in recs:
            n = r["proj"]
            row, col = fac[n]
            w_eq = rounded[i][n].float() / row[:, None] / col[None, :]
            r["calib_output_error"] = output_error(orig[n], w_eq, stats[GROUP_OF[n]].gram)
            proj(layer, n).weight.data.copy_(stash[n])  # keep FP16 for downstream statistics
        return recs

    recs, secs = sequential(model, calib_ids, cb, mb=mb, device=device)
    from .model import layers
    with torch.no_grad():
        for i, layer in enumerate(layers(model)):
            for n in ELIGIBLE:
                proj(layer, n).weight.data.copy_(rounded[i][n])
    return [r for b in recs for r in b], awq_recs, secs


def awq_scale_only(model, calib_ids, bits_map, mb=8, device="cuda", n_grid=20):
    """Apply AWQ scales without rounding (for the function-preservation check)."""
    cfg = model.config
    recs, secs = sequential(model, calib_ids, lambda i, layer, st: awq_layer(i, layer, st, bits_map[i], cfg, n_grid),
                            mb=mb, device=device)
    return [r for b in recs for r in b], secs


def uniform_bits(model, bits: int) -> dict[int, dict[str, int]]:
    return {i: {n: bits for n in ELIGIBLE} for i in range(model.config.num_hidden_layers)}
