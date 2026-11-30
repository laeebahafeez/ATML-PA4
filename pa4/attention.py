"""Task 2A attention operators.

All functions take q, k, v of shape [B, H, L, d] and return [B, H, L, d].

* dense_attention       -- explicit QK^T, mask, numerically stable softmax, P @ V (A1).
* tiled_attention       -- exact blockwise online-softmax forward and a tiled recomputation
                           backward (A2). It never materializes the L x L score matrix; it keeps
                           only O, the per-row log-sum-exp and one block_q x block_k tile.
                           It is a *Python reference*, not a fused kernel: every tile launches
                           several separate CUDA kernels, so it is expected to be slow.
* sdpa_attention        -- torch.nn.functional.scaled_dot_product_attention, optionally with a
                           forced backend (A3).
"""
from __future__ import annotations

import contextlib

import torch
import torch.nn.functional as F

_TINY = 1e-30


def _causal_allowed(lq: int, lk: int, device, q_start: int = 0, k_start: int = 0, nq=None, nk=None):
    """Boolean [nq, nk] matrix: True where key column may be attended by query row.

    Queries are right-aligned with keys (offset = lk - lq), which is the usual convention when a
    query block is the suffix of a longer key sequence (e.g. decoding). For lq == lk it is tril.
    """
    nq = lq if nq is None else nq
    nk = lk if nk is None else nk
    rows = torch.arange(q_start, q_start + nq, device=device)[:, None] + (lk - lq)
    cols = torch.arange(k_start, k_start + nk, device=device)[None, :]
    return cols <= rows


# --------------------------------------------------------------------------------------------- A1
def dense_attention(q, k, v, causal: bool = True, mask=None, scale=None, softmax_fp32: bool = True):
    """Reference attention that materializes the full score matrix.

    mask: optional bool tensor broadcastable to [B, H, Lq, Lk]; True = may attend.
    Rows with no allowed key produce an all-zero output (and zero gradients) instead of NaN.
    Scores are formed in the input dtype (so fp16 overflow is visible), then the softmax is
    evaluated in fp32 when softmax_fp32 is set, as in most production kernels.
    """
    lq, lk = q.shape[-2], k.shape[-2]
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    s = torch.matmul(q, k.transpose(-2, -1)) * scale
    if softmax_fp32:
        s = s.to(torch.promote_types(s.dtype, torch.float32))
    allowed = _causal_allowed(lq, lk, q.device) if causal else None
    if mask is not None:
        allowed = mask if allowed is None else (allowed & mask)
    if allowed is not None:
        s = s.masked_fill(~allowed, float("-inf"))
    m = s.amax(dim=-1, keepdim=True)
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m)).detach()
    p = torch.exp(s - m)
    p = p / p.sum(dim=-1, keepdim=True).clamp_min(_TINY)
    return torch.matmul(p.to(v.dtype), v)


def dense_score_bytes(b, h, lq, lk, dtype=torch.float32) -> int:
    """Theoretical size of one materialized score (or probability) matrix."""
    return b * h * lq * lk * torch.empty((), dtype=dtype).element_size()


# --------------------------------------------------------------------------------------------- A2
class _TiledAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, causal, block_q, block_k, scale):
        B, H, Lq, d = q.shape
        Lk = k.shape[-2]
        dv_ = v.shape[-1]
        off = Lk - Lq
        acc_t = torch.promote_types(q.dtype, torch.float32)
        o = torch.empty(B, H, Lq, dv_, device=q.device, dtype=q.dtype)
        lse = torch.empty(B, H, Lq, device=q.device, dtype=acc_t)
        for qs in range(0, Lq, block_q):
            qe = min(qs + block_q, Lq)
            qi = q[:, :, qs:qe].to(acc_t)
            m = torch.full((B, H, qe - qs), float("-inf"), device=q.device, dtype=acc_t)
            l = torch.zeros(B, H, qe - qs, device=q.device, dtype=acc_t)
            acc = torch.zeros(B, H, qe - qs, dv_, device=q.device, dtype=acc_t)
            k_end = min(Lk, qe + off) if causal else Lk
            for ks in range(0, k_end, block_k):
                ke = min(ks + block_k, k_end)
                s = torch.matmul(qi, k[:, :, ks:ke].to(acc_t).transpose(-2, -1)) * scale
                if causal and ke - 1 > qs + off:  # tile crosses the diagonal
                    allowed = _causal_allowed(Lq, Lk, q.device, qs, ks, qe - qs, ke - ks)
                    s = s.masked_fill(~allowed, float("-inf"))
                m_new = torch.maximum(m, s.amax(dim=-1))
                m_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
                alpha = torch.exp(m - m_safe)  # exp(-inf) = 0 on the first tile
                p = torch.exp(s - m_safe[..., None])
                l = alpha * l + p.sum(dim=-1)
                acc = alpha[..., None] * acc + torch.matmul(p, v[:, :, ks:ke].to(acc_t))
                m = m_new
            o[:, :, qs:qe] = (acc / l.clamp_min(_TINY)[..., None]).to(q.dtype)
            m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
            lse[:, :, qs:qe] = torch.where(l > 0, m_safe + torch.log(l.clamp_min(_TINY)),
                                           torch.full_like(l, float("inf")))
        ctx.save_for_backward(q, k, v, o, lse)
        ctx.cfg = (causal, block_q, block_k, scale)
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse = ctx.saved_tensors
        causal, block_q, block_k, scale = ctx.cfg
        Lq, Lk = q.shape[-2], k.shape[-2]
        off = Lk - Lq
        acc_t = lse.dtype
        do = do.to(acc_t)
        D = (do * o.to(acc_t)).sum(dim=-1)  # rowsum(dO * O) = rowsum(P * dP)
        dq = torch.zeros(q.shape, device=q.device, dtype=acc_t)
        dk = torch.zeros(k.shape, device=q.device, dtype=acc_t)
        dv = torch.zeros(v.shape, device=q.device, dtype=acc_t)
        for ks in range(0, Lk, block_k):
            ke = min(ks + block_k, Lk)
            kj, vj = k[:, :, ks:ke].to(acc_t), v[:, :, ks:ke].to(acc_t)
            dkj = torch.zeros_like(kj)
            dvj = torch.zeros_like(vj)
            q_first = max(0, ks - off) if causal else 0
            for qs in range((q_first // block_q) * block_q, Lq, block_q):
                qe = min(qs + block_q, Lq)
                qi, doi = q[:, :, qs:qe].to(acc_t), do[:, :, qs:qe]
                s = torch.matmul(qi, kj.transpose(-2, -1)) * scale
                if causal and ke - 1 > qs + off:
                    allowed = _causal_allowed(Lq, Lk, q.device, qs, ks, qe - qs, ke - ks)
                    s = s.masked_fill(~allowed, float("-inf"))
                p = torch.exp(s - lse[:, :, qs:qe, None])
                dvj += torch.matmul(p.transpose(-2, -1), doi)
                dp = torch.matmul(doi, vj.transpose(-2, -1))
                ds = p * (dp - D[:, :, qs:qe, None])
                dq[:, :, qs:qe] += torch.matmul(ds, kj) * scale
                dkj += torch.matmul(ds.transpose(-2, -1), qi) * scale
            dk[:, :, ks:ke] = dkj
            dv[:, :, ks:ke] = dvj
        return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), None, None, None, None


def tiled_attention(q, k, v, causal: bool = True, block_q: int = 128, block_k: int = 128, scale=None):
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    return _TiledAttention.apply(q, k, v, causal, block_q, block_k, scale)


def tiled_workspace_bytes(b, h, lq, d, block_q, block_k) -> int:
    """Theoretical fp32 working set beyond inputs/outputs: one score tile, one P tile, the
    running (m, l, acc) for one query block, and the saved per-row log-sum-exp."""
    tile = b * h * block_q * block_k * 4 * 2
    running = b * h * block_q * (2 + d) * 4
    return tile + running + b * h * lq * 4


# --------------------------------------------------------------------------------------------- A3
def _backend_enum():
    from torch.nn.attention import SDPBackend
    names = {"math": "MATH", "flash": "FLASH_ATTENTION", "efficient": "EFFICIENT_ATTENTION",
             "cudnn": "CUDNN_ATTENTION"}
    return {k: getattr(SDPBackend, v) for k, v in names.items() if hasattr(SDPBackend, v)}


SDPA_BACKENDS = tuple(_backend_enum())


def sdpa_context(backend: str | None):
    if backend is None:
        return contextlib.nullcontext()
    from torch.nn.attention import sdpa_kernel
    return sdpa_kernel([_backend_enum()[backend]])


def sdpa_attention(q, k, v, causal: bool = True, backend: str | None = None, mask=None):
    with sdpa_context(backend):
        if mask is not None:
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal)


_OP_TO_BACKEND = [
    ("_flash_attention", "flash"),
    ("_efficient_attention", "efficient"),
    ("_cudnn_attention", "cudnn"),
    ("attention_math", "math"),
]


def detect_sdpa_backend(q, k, v, causal: bool = True, backend: str | None = None) -> dict:
    """Run one SDPA call under the profiler and report which aten kernel was dispatched."""
    from torch.profiler import ProfilerActivity, profile
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if q.is_cuda else [])
    with torch.no_grad(), profile(activities=acts) as prof:
        sdpa_attention(q, k, v, causal=causal, backend=backend)
        if q.is_cuda:
            torch.cuda.synchronize()
    ops = sorted({e.key for e in prof.key_averages() if "attention" in e.key.lower()
                  or "fmha" in e.key.lower() or "flash" in e.key.lower()})
    found = [name for frag, name in _OP_TO_BACKEND if any(frag in o for o in ops)]
    return {"dispatched": found[0] if found else "unknown", "ops": ops}


def max_err(x, ref) -> dict:
    """Absolute and reference-scaled max error, computed in fp64."""
    x, ref = x.double(), ref.double()
    diff = (x - ref).abs()
    denom = ref.abs().max().clamp_min(1e-12)
    return {"max_abs": diff.max().item(), "max_rel_to_refmax": (diff.max() / denom).item(),
            "finite": bool(torch.isfinite(x).all())}


def attention_pairs(L: int, causal: bool = True) -> int:
    return L * (L + 1) // 2 if causal else L * L
