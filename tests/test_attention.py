"""Correctness tests for Task 2A operators (run: python -m pytest tests -q)."""
import itertools
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pa4.attention import dense_attention, sdpa_attention, tiled_attention  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def qkv(B=2, H=3, L=67, d=16, dtype=torch.float64, device="cpu", seed=0, scale=1.0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    t = [(torch.randn(B, H, L, d, generator=g, dtype=torch.float64) * scale).to(device, dtype)
         .requires_grad_(True) for _ in range(3)]
    return t


def grads(fn, q, k, v, seed=1):
    out = fn(q, k, v)
    g = torch.Generator(device="cpu").manual_seed(seed)
    dout = torch.randn(out.shape, generator=g, dtype=torch.float64).to(out.device, out.dtype)
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), dout)
    return out, dq, dk, dv


def naive(q, k, v):
    """Independent textbook reference in fp64 using torch.softmax."""
    L = q.shape[-2]
    s = (q.double() @ k.double().transpose(-2, -1)) / q.shape[-1] ** 0.5
    s = s.masked_fill(~torch.ones(L, L, dtype=torch.bool, device=q.device).tril(), float("-inf"))
    return (torch.softmax(s, -1) @ v.double()).to(q.dtype)


@pytest.mark.parametrize("device", DEVICES)
def test_dense_matches_naive_and_sdpa(device):
    q, k, v = qkv(device=device)
    ref = grads(naive, q, k, v)
    for fn in (dense_attention, sdpa_attention):
        got = grads(fn, q, k, v)
        for a, b in zip(got, ref):
            torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("device,L,bq,bk", [(d, L, bq, bk) for d in DEVICES
                                            for L, bq, bk in [(67, 16, 16), (67, 32, 8), (64, 64, 64),
                                                              (100, 128, 32), (37, 7, 13)]])
def test_tiled_matches_dense_fp64(device, L, bq, bk):
    q, k, v = qkv(L=L, device=device)
    ref = grads(dense_attention, q, k, v)
    got = grads(lambda a, b, c: tiled_attention(a, b, c, block_q=bq, block_k=bk), q, k, v)
    for name, a, b in zip(("out", "dq", "dk", "dv"), got, ref):
        torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-10, msg=name)


def test_tiled_gradcheck():
    q, k, v = qkv(B=1, H=1, L=9, d=4)
    assert torch.autograd.gradcheck(lambda a, b, c: tiled_attention(a, b, c, block_q=4, block_k=3),
                                    (q, k, v))


@pytest.mark.parametrize("fn", [dense_attention, tiled_attention, sdpa_attention])
def test_causality_by_perturbing_future(fn):
    """Changing keys/values after position t must not change outputs at positions <= t."""
    q, k, v = qkv(L=50, dtype=torch.float32)
    base = fn(q, k, v).detach()
    for t in (0, 17, 48):
        k2, v2 = k.detach().clone(), v.detach().clone()
        k2[:, :, t + 1:] += 5 * torch.randn_like(k2[:, :, t + 1:])
        v2[:, :, t + 1:] += 5 * torch.randn_like(v2[:, :, t + 1:])
        out = fn(q.detach(), k2, v2)
        assert torch.equal(out[:, :, : t + 1], base[:, :, : t + 1]), f"leak at t={t}"
        assert not torch.allclose(out[:, :, t + 1:], base[:, :, t + 1:])


def test_all_masked_rows_are_zero_with_finite_grads():
    q, k, v = qkv(L=8, dtype=torch.float32)
    mask = torch.ones(8, 8, dtype=torch.bool)
    mask[3] = False  # query 3 may attend to nothing
    out, dq, dk, dv = grads(lambda a, b, c: dense_attention(a, b, c, mask=mask), q, k, v)
    assert torch.all(out[:, :, 3] == 0)
    for g in (out, dq, dk, dv):
        assert torch.isfinite(g).all()


@pytest.mark.parametrize("fn", [dense_attention, tiled_attention])
def test_extreme_scores_stay_finite(fn):
    """Scores of order 1e4 overflow a naive exp; stable softmax must stay exact."""
    q, k, v = qkv(L=40, d=16, dtype=torch.float32, scale=30.0)
    ref = grads(naive, *(t.detach().double().requires_grad_(True) for t in (q, k, v)))
    got = grads(fn, q, k, v)
    for a, b in zip(got, ref):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a.double(), b, rtol=1e-3, atol=5e-3)  # fp32 rounding of ~1e4 scores


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fp16 attention checked on CUDA")
@pytest.mark.parametrize("bq,bk", list(itertools.product([32, 128], [64, 128])))
def test_tiled_fp16_close_to_fp32_reference(bq, bk):
    q, k, v = qkv(L=300, d=64, dtype=torch.float16, device="cuda")
    ref = grads(dense_attention, *(t.detach().float().requires_grad_(True) for t in (q, k, v)))
    got = grads(lambda a, b, c: tiled_attention(a, b, c, block_q=bq, block_k=bk), q, k, v)
    for a, b in zip(got, ref):
        torch.testing.assert_close(a.float(), b, rtol=2e-2, atol=2e-2)
