"""KV-cache quantization layouts, real bit packing and byte accounting (Task 2C).

Fixed conventions (manual C, identical for every quantized method):
  * group = 64 elements; per group an FP16 scale and an FP16 offset (= group minimum), 4 bytes;
    x_hat = q * scale + offset, q = clamp(round_half_even((x - offset) / scale), 0, 2^b - 1);
  * 'token'   layout: groups run along the feature axis of one token (d_h = 128 -> 2 groups/token);
  * 'channel' layout: groups run along the token axis of one channel (64 consecutive cached tokens);
  * only complete 64-token blocks are quantized in BOTH layouts; the trailing r = L mod 64 tokens
    stay FP16 for K and V (the channel layout needs this; the token layout follows the same rule
    so that byte counts and the FP16 tail are matched);
  * payload is bit-packed (8 values -> b bytes) with pa4.compress.quant.pack_bits.
Bytes for one (layer, kv-head, K-or-V) stream of L tokens:  d_h * [ floor(L/64) * (8b + 4) + 2 (L mod 64) ]
which, summed over 2 * n_layers * H_kv streams, is the manual's M_b(L).
"""
from __future__ import annotations

import torch

from ..compress.quant import pack_bits, unpack_bits

GROUP = 64


def manual_bytes(L: int, n_layers: int, n_kv: int, d: int, bits: int) -> int:
    """M_b(L) = 2 n_l H_kv d_h [ floor(L/64) (64b/8 + 4) + 2 (L mod 64) ];  M_16(L) = 4 n_l H_kv d_h L."""
    if bits == 16:
        return 4 * n_layers * n_kv * d * L
    return 2 * n_layers * n_kv * d * ((L // GROUP) * (GROUP * bits // 8 + 4) + 2 * (L % GROUP))


def _quant_groups(x: torch.Tensor, bits: int, dim: int):
    """Quantize along `dim` (length 64). Returns q (uint8), scale, offset (fp16) and x_hat."""
    qmax = 2 ** bits - 1
    xf = x.float()
    lo, hi = xf.amin(dim, keepdim=True), xf.amax(dim, keepdim=True)
    scale = ((hi - lo) / qmax).clamp_min(1e-8).half().float()
    off = lo.half().float()
    q = torch.round((xf - off) / scale).clamp(0, qmax)
    return q.to(torch.uint8), scale.half(), off.half(), (q * scale + off).to(x.dtype)


def fake_quant_tokens(x: torch.Tensor, bits: int, layout: str) -> torch.Tensor:
    """x: [..., T, d] with T a multiple of 64 (complete blocks). Returns dequantized x."""
    T, d = x.shape[-2:]
    assert T % GROUP == 0
    if layout == "token":
        g = x.reshape(*x.shape[:-1], d // GROUP, GROUP)
        return _quant_groups(g, bits, -1)[3].reshape(x.shape)
    if layout == "channel":
        g = x.reshape(*x.shape[:-2], T // GROUP, GROUP, d)
        return _quant_groups(g, bits, -2)[3].reshape(x.shape)
    raise ValueError(layout)


def pack_tokens(x: torch.Tensor, bits: int, layout: str) -> dict:
    """Actually pack complete 64-token blocks of x [..., T, d]; returns buffers and byte count."""
    T, d = x.shape[-2:]
    if layout == "token":
        q, s, o, _ = _quant_groups(x.reshape(*x.shape[:-1], d // GROUP, GROUP), bits, -1)
    else:
        q, s, o, _ = _quant_groups(x.reshape(*x.shape[:-2], T // GROUP, GROUP, d), bits, -2)
    payload = pack_bits(q, bits)
    return {"payload": payload, "scale": s, "offset": o, "shape": tuple(q.shape), "layout": layout, "bits": bits,
            "bytes": payload.numel() + 2 * s.numel() + 2 * o.numel(), "orig_shape": tuple(x.shape)}


def unpack_tokens(p: dict, dtype=torch.float16) -> torch.Tensor:
    q = unpack_bits(p["payload"], p["bits"], int(torch.tensor(p["shape"]).prod())).view(p["shape"]).float()
    x = q * p["scale"].float() + p["offset"].float()
    return x.reshape(p["orig_shape"]).to(dtype)


def stream_bytes(T: int, d: int, bits: int) -> int:
    """One K or V stream of T tokens: complete blocks quantized, trailing T mod 64 tokens FP16."""
    return d * ((T // GROUP) * (GROUP * bits // 8 + 4) + 2 * (T % GROUP))
