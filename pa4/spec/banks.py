"""Common-prefix distribution comparison and extra prefix banks (Task 3, steps 5 and the bank (iii)).

For a bank row with response position t, the prefix is seq[:t-1] and the compared distributions are
the target's p(. | prompt, prefix) and a draft's q(. | prompt, prefix), both at temperature 1:
  forward KL(p||q), reverse KL(q||p), TV = 0.5 |p - q|_1, greedy agreement argmax p == argmax q,
  expected one-token acceptance 1 - TV.
All rows of one (bank, prompt) share a source sequence, so one forward over the longest prefix
yields every position.
"""
from __future__ import annotations

from collections import defaultdict

import torch

from .data import bank_rows, bank_seed, chat_ids
from .sampler import HFAdapter, speculative_generate, target_generate


@torch.no_grad()
def _logits_at(model, ids: list[int], idx: list[int], device) -> torch.Tensor:
    out = model(input_ids=torch.tensor([ids], device=device)).logits[0]
    return out[torch.tensor(idx, device=device)].float()


@torch.no_grad()
def bank_metrics(target, drafts: dict, tok, rows: list[dict], meta: dict, device) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[(r["bank"], r["prompt_id"])].append(r)
    out = []
    for (bank, pid), rs in groups.items():
        longest = max(rs, key=lambda r: len(r["response_prefix_token_ids"]))["response_prefix_token_ids"]
        prompt = chat_ids(tok, rs[0]["prompt"])
        for r in rs:
            assert longest[: len(r["response_prefix_token_ids"])] == r["response_prefix_token_ids"]
        ids = prompt + longest
        idx = [len(prompt) + len(r["response_prefix_token_ids"]) - 1 for r in rs]
        lp = torch.log_softmax(_logits_at(target, ids, idx, device), -1)
        p = lp.exp()
        for name, dm in drafts.items():
            lq = torch.log_softmax(_logits_at(dm, ids, idx, device), -1)
            q = lq.exp()
            fkl = (p * (lp - lq)).sum(-1)
            rkl = (q * (lq - lp)).sum(-1)
            tv = 0.5 * (p - q).abs().sum(-1)
            pt, qt = p.argmax(-1), q.argmax(-1)
            agree = (pt == qt).float()
            for j, r in enumerate(rs):
                m = meta.get(pid, {})
                out.append({"bank": bank, "prompt_id": pid, "draft": name, "position": r["position"],
                            "domain": r.get("domain", m.get("domain")), "workload": m.get("workload"),
                            "position_bin": "1-16" if r["position"] <= 16 else "17-32" if r["position"] <= 32
                            else "33-64" if r["position"] <= 64 else "65-192",
                            "fkl": fkl[j].item(), "rkl": rkl[j].item(), "tv": tv[j].item(),
                            "greedy_agree": agree[j].item(), "exp_accept": 1 - tv[j].item(),
                            "target_top": int(pt[j]), "draft_top": int(qt[j]),
                            "p_target_top": p[j, pt[j]].item(), "q_of_target_top": q[j, pt[j]].item(),
                            "q_draft_top": q[j, qt[j]].item(), "p_of_draft_top": p[j, qt[j]].item(),
                            "producer": r.get("producer")})
    return out


def generate_bank(prompts: list[dict], tok, which: str, gen_fn, device, cap=192, log=print) -> list[dict]:
    """gen_fn(prompt_ids, torch.Generator) -> response token list. Positions follow the course rule."""
    rows = []
    for j, p in enumerate(prompts):
        seed = bank_seed(j, which)
        g = torch.Generator(device=device).manual_seed(seed)
        seq = gen_fn(chat_ids(tok, p["text"]), g)
        rows += bank_rows(p["id"], p["domain"], p["text"], seq, which, seed)
        if (j + 1) % 20 == 0:
            log(f"bank {which}: {j + 1}/{len(prompts)}")
    return rows


def spec_bank_fn(target, draft, eos, gamma=4, cap=192):
    ta, da = HFAdapter(target), HFAdapter(draft)
    return lambda ids, g: speculative_generate(ta, da, ids, gamma, cap, eos, g)[0]


def policy_bank_fn(model, eos, cap=192):
    a = HFAdapter(model)
    return lambda ids, g: target_generate(a, ids, cap, eos, g)[0]


@torch.no_grad()
def target_logprob_profile(target, tok, rows: list[dict], device) -> dict[str, dict]:
    """Per prompt: mean target log-prob of the tokens in the longest banked prefix, and source length.
    Used to check that the exact-speculative bank matches the teacher bank's prefix law."""
    longest = {}
    for r in rows:
        if r["prompt_id"] not in longest or len(r["response_prefix_token_ids"]) > len(longest[r["prompt_id"]]["response_prefix_token_ids"]):
            longest[r["prompt_id"]] = r
    out = {}
    for pid, r in longest.items():
        prompt = chat_ids(tok, r["prompt"])
        resp = r["response_prefix_token_ids"]
        if not resp:
            continue
        ids = torch.tensor([prompt + resp], device=device)
        lp = torch.log_softmax(target(input_ids=ids).logits[0, len(prompt) - 1:-1].float(), -1)
        tok_lp = lp.gather(1, torch.tensor(resp, device=device)[:, None]).squeeze(1)
        out[pid] = {"mean_target_logprob": tok_lp.mean().item(), "n_tokens": len(resp),
                    "source_length": r["source_length"]}
    return out
