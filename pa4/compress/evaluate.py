"""Perplexity over fixed scored windows and zero-shot HellaSwag scoring (Task 1)."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


@torch.no_grad()
def window_nll(model, windows: list[dict], batch_size: int = 4, device="cuda") -> list[dict]:
    """Per-window summed NLL (nats) and number of scored targets. Each window is evaluated
    independently from a fresh context; target t is scored given tokens < t of the same window."""
    out = []
    for s in range(0, len(windows), batch_size):
        chunk = windows[s:s + batch_size]
        L = max(len(w["token_ids"]) for w in chunk)
        ids = torch.zeros(len(chunk), L, dtype=torch.long)
        att = torch.zeros(len(chunk), L, dtype=torch.long)
        for i, w in enumerate(chunk):
            ids[i, :len(w["token_ids"])] = torch.tensor(w["token_ids"])
            att[i, :len(w["token_ids"])] = 1
        logits = model(input_ids=ids.to(device), attention_mask=att.to(device)).logits
        for i, w in enumerate(chunk):
            a, b = w["score_target_offsets"]
            lg = logits[i, a - 1:b - 1].float()
            tgt = ids[i, a:b].to(device)
            nll = F.cross_entropy(lg, tgt, reduction="sum").item()
            assert b - a == w["scored_tokens"]
            out.append({"nll_sum": nll, "n": b - a, "source_row": w.get("source_row"),
                        "token_offset": w.get("token_offset", 0)})
        del logits
    return out


def pooled_ppl(rows: list[dict]) -> dict:
    n = sum(r["n"] for r in rows)
    nll = sum(r["nll_sum"] for r in rows) / n
    return {"N_scored": n, "mean_nll": nll, "ppl": math.exp(nll)}


@torch.no_grad()
def hellaswag_scores(model, tok, examples: list[dict], batch_size: int = 16, device="cuda") -> list[dict]:
    """Conditional log-likelihood of each ending (lm-eval _encode_pair convention).

    acc      = argmax of summed log-prob
    acc_norm = argmax of summed log-prob / len(ending in characters)   (lm-eval acc_norm)
    """
    reqs = []
    for ei, ex in enumerate(examples):
        ctx_ids = tok(ex["query"], add_special_tokens=False)["input_ids"]
        for ci, ch in enumerate(ex["choices"]):
            whole = tok(ex["query"] + ch, add_special_tokens=False)["input_ids"]
            # lm-eval moves trailing context whitespace into the continuation; queries are stripped
            cont = whole[len(ctx_ids):]
            assert whole[:len(ctx_ids)] == ctx_ids and len(cont) > 0
            reqs.append((ei, ci, whole, len(ctx_ids)))
    order = sorted(range(len(reqs)), key=lambda r: -len(reqs[r][2]))  # length-sorted batching
    lp = [0.0] * len(reqs)
    for s in range(0, len(order), batch_size * 4):
        idx = order[s:s + batch_size * 4]
        L = max(len(reqs[r][2]) for r in idx)
        ids = torch.zeros(len(idx), L, dtype=torch.long)
        att = torch.zeros(len(idx), L, dtype=torch.long)
        for i, r in enumerate(idx):
            w = reqs[r][2]
            ids[i, :len(w)] = torch.tensor(w)
            att[i, :len(w)] = 1
        logits = model(input_ids=ids.to(device), attention_mask=att.to(device)).logits
        for i, r in enumerate(idx):
            _, _, w, nctx = reqs[r]
            lg = torch.log_softmax(logits[i, nctx - 1:len(w) - 1].float(), -1)
            tgt = torch.tensor(w[nctx:], device=lg.device)
            lp[r] = lg.gather(1, tgt[:, None]).sum().item()
        del logits
    out = []
    for ex in examples:
        out.append({"order": ex["order"], "label": ex["label"], "loglik": [0.0] * len(ex["choices"]),
                    "char_len": [len(c) for c in ex["choices"]]})
    for j, (ei, ci, _, _) in enumerate(reqs):
        out[ei]["loglik"][ci] = lp[j]
    for r in out:
        r["pred"] = max(range(len(r["loglik"])), key=lambda c: r["loglik"][c])
        r["pred_norm"] = max(range(len(r["loglik"])), key=lambda c: r["loglik"][c] / r["char_len"][c])
        r["acc"] = int(r["pred"] == r["label"])
        r["acc_norm"] = int(r["pred_norm"] == r["label"])
    return out


def hellaswag_summary(rows: list[dict]) -> dict:
    n = len(rows)
    return {"n": n, "acc": sum(r["acc"] for r in rows) / n, "acc_norm": sum(r["acc_norm"] for r in rows) / n}
