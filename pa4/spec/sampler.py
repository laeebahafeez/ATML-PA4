"""Exact speculative sampling (Leviathan et al., 2023) and plain target sampling.

The same `speculative_generate` drives real Hugging Face models (HFAdapter, KV caches with crop
rollback) and the toy Markov chains used for the chi-square test (MarkovAdapter), so the tested
code path is the benchmarked one.

Cache invariant: each adapter's cache holds seq[:n] with n <= len(seq) - 1; the remaining tokens
seq[n:] are 'pending' and are fed at the start of the next call. Sampling: temperature 1, top-p 1
(plain softmax), no top-k / repetition penalty.

One round with proposal length g = min(gamma, remaining):
  draft:   y_j ~ q(. | seq, y_<j), j = 1..g (stops early after proposing EOS)          [g draft passes]
  target:  one pass over pending + y_1..y_g -> p_1..p_{g+1}                              [1 target pass]
  accept:  for j = 1..g: accept y_j w.p. min(1, p_j(y_j)/q_j(y_j)); on the first rejection
           sample z ~ norm(max(p_j - q_j, 0)) and stop; if all g accepted, sample bonus z ~ p_{g+1}
  emit:    y_1..y_k (+ z), cut after the first EOS and at the token cap
  rollback: crop target/draft caches to the longest prefix of the new sequence they hold correctly
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch


def _sync(dev):
    if torch.device(dev).type == "cuda":
        torch.cuda.synchronize()


class HFAdapter:
    """Wraps a causal LM with a DynamicCache; feed() returns next-token probabilities (fp32)."""

    def __init__(self, model, temperature: float = 1.0):
        self.model, self.T = model, temperature
        self.device = next(model.parameters()).device
        self.reset()

    def reset(self):
        from transformers import DynamicCache
        self.cache = DynamicCache()
        self.n = 0

    @torch.no_grad()
    def feed(self, toks: list[int]) -> torch.Tensor:
        ids = torch.tensor([toks], device=self.device)
        out = self.model(input_ids=ids, past_key_values=self.cache, use_cache=True)
        self.n += len(toks)
        return torch.softmax(out.logits[0].float() / self.T, dim=-1)

    def crop(self, n: int):
        if n < self.n:
            self.cache.crop(n)
            self.n = n


class MarkovAdapter:
    """Order-1 Markov chain: next-token distribution depends only on the last token."""

    def __init__(self, trans: torch.Tensor):
        self.M = trans.double()
        self.device = trans.device
        self.n = 0

    def reset(self):
        self.n = 0

    def feed(self, toks):
        self.n += len(toks)
        return self.M[torch.tensor(toks)]

    def crop(self, n):
        self.n = min(self.n, n)


@dataclass
class GenStats:
    proposed: int = 0
    examined: int = 0
    accepted: int = 0
    rounds: int = 0
    draft_passes: int = 0
    target_passes: int = 0
    bonus: int = 0
    accepted_per_round: list = field(default_factory=list)
    times_ms: dict = field(default_factory=lambda: {"prefill": 0.0, "draft": 0.0, "verify": 0.0,
                                                     "accept": 0.0, "rollback": 0.0})
    termination: str = "length"


def _sample(p: torch.Tensor, gen: torch.Generator) -> int:
    return int(torch.multinomial(p, 1, generator=gen))


def _prefill(adapters, prompt, st, timed, dev):
    t0 = time.perf_counter()
    for a in adapters:
        a.reset()
        if len(prompt) > 1:
            a.feed(prompt[:-1])
    if timed:
        _sync(dev)
    st.times_ms["prefill"] += (time.perf_counter() - t0) * 1e3


def speculative_generate(target, draft, prompt: list[int], gamma: int, max_new: int, eos: set,
                         gen: torch.Generator, residual: str = "correct", timed: bool = False):
    """Returns (new_tokens, GenStats). residual='target' is the deliberately wrong negative
    control that resamples from p (instead of the positive residual) after a rejection."""
    dev = target.device
    st = GenStats()
    _prefill([target, draft], prompt, st, timed, dev)   # prefill passes are not counted below
    seq = list(prompt)
    out: list[int] = []
    clock = time.perf_counter

    def tick(name, t0):
        if timed:
            _sync(dev)
        st.times_ms[name] += (clock() - t0) * 1e3

    while len(out) < max_new:
        g = min(gamma, max_new - len(out))
        n_old = len(seq)
        # ---- draft proposals
        t0 = clock()
        ys, qs = [], []
        feed = seq[draft.n:]
        for _ in range(g):
            q = draft.feed(feed)[-1]
            st.draft_passes += 1
            y = _sample(q, gen)
            ys.append(y)
            qs.append(q)
            feed = [y]
            if y in eos:
                break
        tick("draft", t0)
        # ---- target verification (one pass)
        t0 = clock()
        pend = seq[target.n:]
        P = target.feed(pend + ys)[len(pend) - 1:]            # P[j] predicts ys[j]; P[len(ys)] = bonus
        st.target_passes += 1
        tick("verify", t0)
        # ---- accept / residual / bonus
        t0 = clock()
        k, z = 0, None
        stop_eos = False
        for j, y in enumerate(ys):
            st.examined += 1
            ratio = (P[j][y] / qs[j][y]).item()
            u = torch.rand((), generator=gen, dtype=torch.float64, device=gen.device).item()
            if u < min(1.0, ratio):
                k += 1
                if y in eos:
                    stop_eos = True
                    break
            else:
                r = P[j] if residual == "target" else (P[j] - qs[j]).clamp_min(0)
                s = r.sum()
                z = _sample(r / s if s > 0 else P[j], gen)
                break
        if z is None and not stop_eos and k == len(ys):
            z = _sample(P[len(ys)], gen)
            st.bonus += 1
        new = ys[:k] + ([z] if z is not None else [])
        for i, t in enumerate(new):
            if t in eos:
                new = new[: i + 1]
                break
        new = new[: max_new - len(out)]
        tick("accept", t0)
        st.proposed += len(ys)
        st.accepted += k
        st.rounds += 1
        st.accepted_per_round.append(k)
        out += new
        seq += new
        # ---- rollback to the longest correct prefix (never past len(seq) - 1)
        t0 = clock()
        target.crop(min(n_old + k, len(seq) - 1))
        draft.crop(min(n_old + min(k, len(ys) - 1), len(seq) - 1))
        tick("rollback", t0)
        if new and new[-1] in eos:
            st.termination = "eos"
            break
    return out, st


def target_generate(target, prompt: list[int], max_new: int, eos: set, gen: torch.Generator, timed=False):
    """Ancestral temperature-1 sampling with the target alone (one target pass per token)."""
    dev = target.device
    st = GenStats()
    _prefill([target], prompt, st, timed, dev)
    seq, out = list(prompt), []
    t0 = time.perf_counter()
    while len(out) < max_new:
        p = target.feed(seq[target.n:])[-1]
        st.target_passes += 1
        z = _sample(p, gen)
        out.append(z)
        seq.append(z)
        if z in eos:
            st.termination = "eos"
            break
    if timed:
        _sync(dev)
    st.times_ms["verify"] = (time.perf_counter() - t0) * 1e3
    return out, st


def chi2_sf(stat: float, df: int) -> float:
    """Upper tail of the chi-square distribution (regularized upper incomplete gamma)."""
    return torch.special.gammaincc(torch.tensor(df / 2, dtype=torch.float64),
                                   torch.tensor(stat / 2, dtype=torch.float64)).item()


def markov_joint(target_M: torch.Tensor, start: int, length: int) -> dict[tuple, float]:
    """Exact joint distribution of `length` tokens after `start` under an order-1 chain."""
    V = target_M.shape[0]
    probs = {(): 1.0}
    for _ in range(length):
        nxt = {}
        for s, pr in probs.items():
            last = s[-1] if s else start
            for v in range(V):
                if target_M[last, v] > 0:
                    nxt[s + (v,)] = pr * target_M[last, v].item()
        probs = nxt
    return probs


def markov_chi2(target_M, draft_M, gamma, n=100_000, length=3, start=None, seed=6304, residual="correct"):
    """Empirical joint frequencies of length-3 sequences from the speculative sampler vs the exact
    target joint; Pearson chi-square goodness of fit."""
    start = target_M.shape[0] - 1 if start is None else start
    joint = markov_joint(target_M, start, length)
    gen = torch.Generator().manual_seed(seed)
    t, d = MarkovAdapter(target_M), MarkovAdapter(draft_M)
    counts = {k: 0 for k in joint}
    for _ in range(n):
        out, _ = speculative_generate(t, d, [start], gamma, length, set(), gen, residual=residual)
        counts[tuple(out)] += 1
    exp = {k: n * v for k, v in joint.items()}
    stat = sum((counts[k] - exp[k]) ** 2 / exp[k] for k in joint)
    df = len(joint) - 1
    return {"gamma": gamma, "n": n, "residual": residual, "chi2": stat, "df": df, "p_value": chi2_sf(stat, df),
            "min_expected": min(exp.values()),
            "table": [{"seq": list(k), "expected_prob": joint[k], "empirical_prob": counts[k] / n} for k in sorted(joint)]}
