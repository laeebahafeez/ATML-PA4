"""Speculative-decoding measurements, isolated step costs and the analytical cost model (Task 3)."""
from __future__ import annotations

import time

import torch

from ..common import summarize_times
from .sampler import HFAdapter, speculative_generate, target_generate


def _sync(dev):
    if torch.device(dev).type == "cuda":
        torch.cuda.synchronize()


def run_once(target, draft, prompt_ids, gamma, cap, eos, seed, device) -> dict:
    """One generation (speculative if draft is given, else target-only) with synchronized timers."""
    g = torch.Generator(device=device).manual_seed(seed)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    _sync(device)
    t0 = time.perf_counter()
    if draft is None:
        out, st = target_generate(HFAdapter(target), prompt_ids, cap, eos, g, timed=True)
    else:
        out, st = speculative_generate(HFAdapter(target), HFAdapter(draft), prompt_ids, gamma, cap, eos, g, timed=True)
    _sync(device)
    total = (time.perf_counter() - t0) * 1e3
    n = len(out)
    rec = {"output_tokens": n, "termination": st.termination, "eos": st.termination == "eos",
           "truncated": st.termination != "eos", "total_ms": total, "prefill_ms": st.times_ms["prefill"],
           "decode_ms": total - st.times_ms["prefill"], "tokens_per_s": n / (total / 1e3) if total else None,
           "target_passes": st.target_passes, "target_passes_per_token": st.target_passes / max(n, 1),
           "draft_passes": st.draft_passes, "times_ms": st.times_ms, "output_ids": out,
           "peak_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None}
    if draft is not None:
        rec.update(proposed=st.proposed, examined=st.examined, accepted=st.accepted, rounds=st.rounds,
                   bonus=st.bonus, accepted_over_examined=st.accepted / max(st.examined, 1),
                   accepted_over_proposed=st.accepted / max(st.proposed, 1),
                   mean_accepted_per_verification=st.accepted / max(st.rounds, 1),
                   accepted_per_round=st.accepted_per_round)
    return rec


@torch.no_grad()
def step_costs(target, draft, prompt_ids: list[int], gammas=(2, 4), reps=10, warmup=3, device="cuda") -> dict:
    """Isolated decode costs at one context length: target 1-token step, draft 1-token step and
    target (gamma+1)-token verification, each on a warm cache that is cropped back after every rep."""
    res = {"context_tokens": len(prompt_ids)}

    def measure(model, k):
        a = HFAdapter(model)
        a.feed(prompt_ids)
        n0 = a.n
        toks = prompt_ids[-k:] if k <= len(prompt_ids) else (prompt_ids * k)[:k]
        ts = []
        for i in range(warmup + reps):
            _sync(device)
            t0 = time.perf_counter()
            a.feed(toks)
            _sync(device)
            if i >= warmup:
                ts.append((time.perf_counter() - t0) * 1e3)
            a.crop(n0)
        return summarize_times(ts)

    res["target_step"] = measure(target, 1)
    res["draft_step"] = measure(draft, 1)
    for g in gammas:
        res[f"target_verify_{g + 1}_tokens"] = measure(target, g + 1)
    t1 = res["target_step"]["median"]
    res["c"] = res["draft_step"]["median"] / t1
    for g in gammas:
        res[f"v_{g}"] = res[f"target_verify_{g + 1}_tokens"]["median"] / t1
    return res


def predicted_speedup(alpha: float, gamma: int, c: float, v: float) -> float:
    return (1 + sum(alpha ** j for j in range(1, gamma + 1))) / (gamma * c + v)


def break_even_alpha(gamma: int, c: float, v: float) -> float | None:
    """Smallest alpha in [0, 1] with 1 + sum_j alpha^j > gamma c + v, or None if none exists."""
    need = gamma * c + v
    f = lambda a: 1 + sum(a ** j for j in range(1, gamma + 1)) - need  # noqa: E731
    if f(1.0) <= 0:
        return None
    if f(0.0) > 0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) <= 0 else (lo, mid)
    return hi
