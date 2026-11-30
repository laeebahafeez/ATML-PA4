"""Off-policy and on-policy forward-KL distillation of the 0.5B draft toward the 1.5B target.

Shared settings (manual table): seeds 6304/6305; 40,000 teacher-scored response tokens per run
(30,000 math + 10,000 short form); response caps 192 (math) / 32 (short); temperature 1, top-p 1;
microbatch 1; one optimizer update per 256 teacher-scored tokens (a presentation may be split across
two updates; the final update may be short); AdamW lr 3e-4 (constant), weight decay 0.01; FP16
frozen backbones, FP32 LoRA (r=8, alpha=16, q/k/v/o) and optimizer states; FP16 autocast with dynamic
loss scaling, unscale before global-norm clipping at 1.0; loss = sum over supervised positions of
KL(p_T || q_phi) over the full vocabulary, divided by the number of supervised tokens in the update.

Prompt schedule (identical for both methods at a given seed): a seeded permutation per category,
cycled when exhausted; the next presentation comes from the category with the smaller fraction of
its quota used. A presentation that reaches its category quota mid-response is truncated to the
permitted prefix (recorded).

off-policy: a frozen teacher-response collection is prepared first (one temperature-1 response per
            prompt, generated in schedule order); training cycles through it deterministically.
on-policy : a fresh response from the *current* student for every presentation.
"""
from __future__ import annotations

import random
import time

import torch

from .data import CAPS_TRAIN, chat_ids
from .lora import add_lora, count_params, lora_state
from .sampler import HFAdapter, target_generate

QUOTA = {"math": 30_000, "short": 10_000}
UPDATE_TOKENS = 256


class Schedule:
    def __init__(self, prompts: dict[str, list[dict]], seed: int, quota=QUOTA):
        self.prompts, self.quota = prompts, quota
        self.perm = {c: random.Random(f"PA4-distill-schedule:{seed}:{c}").sample(range(len(v)), len(v))
                     for c, v in prompts.items()}
        self.ptr = {c: 0 for c in prompts}
        self.used = {c: 0 for c in prompts}

    def done(self):
        return all(self.used[c] >= self.quota[c] for c in self.quota)

    def next(self):
        open_c = [c for c in self.quota if self.used[c] < self.quota[c]]
        c = min(open_c, key=lambda c: (self.used[c] / self.quota[c], c))
        n = len(self.prompts[c])
        p = self.prompts[c][self.perm[c][self.ptr[c] % n]]
        cycle = self.ptr[c] // n
        self.ptr[c] += 1
        return c, p, cycle

    def take(self, c, n_tokens):
        allowed = min(n_tokens, self.quota[c] - self.used[c])
        self.used[c] += allowed
        return allowed


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def rollout(model, tok, prompt_ids, cap, eos, seed, device):
    gen = torch.Generator(device=device).manual_seed(seed)
    out, st = target_generate(HFAdapter(model), prompt_ids, cap, eos, gen)
    return out, ("eos" if st.termination == "eos" else "cap")


def teacher_collection(teacher, tok, prompts, seed, eos, device, quota=QUOTA, log=print):
    """Simulate the schedule, generating one teacher response per newly reached prompt."""
    sch = Schedule(prompts, seed, quota)
    coll, t0 = {}, time.perf_counter()
    while not sch.done():
        c, p, _ = sch.next()
        if p["id"] not in coll:
            rs = (seed * 1_000_003 + len(coll)) % 2**31
            ids = chat_ids(tok, p["text"])
            resp, term = rollout(teacher, tok, ids, CAPS_TRAIN[c], eos, rs, device)
            coll[p["id"]] = {"source_id": p["id"], "category": c, "rollout_seed": rs, "response_ids": resp,
                             "termination": term}
            if len(coll) % 50 == 0:
                log(f"teacher collection: {len(coll)} responses, used={sch.used}")
        sch.take(c, len(coll[p["id"]]["response_ids"]))
    _sync()
    return coll, time.perf_counter() - t0


def per_token_kl(student, teacher, prompt_ids, resp, device, amp: bool):
    ids = torch.tensor([prompt_ids + resp], device=device)
    P, n = len(prompt_ids), len(resp)
    _sync(); t0 = time.perf_counter()
    with torch.no_grad():
        lt = teacher(input_ids=ids).logits[0, P - 1:P - 1 + n].float()
    _sync(); t_teacher = time.perf_counter() - t0
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
        ls = student(input_ids=ids).logits[0, P - 1:P - 1 + n]
    logp = torch.log_softmax(lt, -1)
    logq = torch.log_softmax(ls.float(), -1)
    return (logp.exp() * (logp - logq)).sum(-1), t_teacher


def train(student, teacher, tok, prompts, method: str, seed: int, eos, device, collection=None,
          quota=QUOTA, lr=3e-4, log=print):
    amp = torch.device(device).type == "cuda"
    params = add_lora(student, seed=seed)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    scale = {"S": 2.0 ** 16 if amp else 1.0, "good": 0}     # dynamic loss scaling (GradScaler rules)
    acc = [torch.zeros_like(q) for q in params]             # unscaled FP32 gradient accumulators
    sch = Schedule(prompts, seed, quota)
    pres_log, upd_log = [], []
    times = {"student_rollout_s": 0.0, "teacher_scoring_s": 0.0, "student_fwd_bwd_s": 0.0, "optimizer_s": 0.0}
    in_update, loss_acc, upd = 0, 0.0, 0
    if amp:
        torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()

    def step(tokens):
        """Gradients in `acc` are sum_t grad KL_t / 256 (already unscaled); renormalize a short final
        update to 1/tokens, skip on inf/NaN (halving the scale), else clip and step."""
        nonlocal upd
        t0 = time.perf_counter()
        finite = all(bool(torch.isfinite(g).all()) for g in acc)
        used_scale = scale["S"]
        gn = float("nan")
        if finite:
            for q, g in zip(params, acc):
                q.grad = g * (UPDATE_TOKENS / tokens)
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            opt.step()
            scale["good"] += 1
            if amp and scale["good"] % 2000 == 0:
                scale["S"] *= 2
        else:
            scale["S"] *= 0.5
            scale["good"] = 0
        opt.zero_grad(set_to_none=True)
        for g in acc:
            g.zero_()
        upd += 1
        _sync()
        times["optimizer_s"] += time.perf_counter() - t0
        upd_log.append({"update": upd, "tokens": tokens, "mean_kl": loss_acc / tokens, "lr": lr,
                        "grad_norm_preclip": gn, "loss_scale": used_scale, "skipped_overflow": not finite,
                        "teacher_scored_tokens_cum": sum(sch.used.values()),
                        "elapsed_s": time.perf_counter() - t_start})

    k = 0
    while not sch.done():
        c, p, cycle = sch.next()
        ids = chat_ids(tok, p["text"])
        if method == "off":
            rec = collection[p["id"]]
            resp, term, rs = rec["response_ids"], rec["termination"], rec["rollout_seed"]
        else:
            rs = (seed * 1_000_003 + 500_000 + k) % 2**31
            t0 = time.perf_counter()
            student.eval()
            resp, term = rollout(student, tok, ids, CAPS_TRAIN[c], eos, rs, device)
            _sync()
            times["student_rollout_s"] += time.perf_counter() - t0
        n = sch.take(c, len(resp))
        scored = resp[:n]
        pres_log.append({"presentation": k, "source_id": p["id"], "category": c, "cycle": cycle, "rollout_seed": rs,
                         "response_ids": resp, "termination": term, "teacher_scored_tokens": n,
                         "truncated_by_quota": n < len(resp), "student_update_at_start": upd})
        k += 1
        if n == 0:
            continue
        student.train()
        t0 = time.perf_counter()
        kl, t_teacher = per_token_kl(student, teacher, ids, scored, device, amp)
        times["teacher_scoring_s"] += t_teacher
        # split this presentation at update boundaries; all part-gradients are computed with the
        # parameters that produced the forward pass, before any optimizer step
        parts, i, fill = [], 0, in_update
        while i < n:
            m = min(UPDATE_TOKENS - fill, n - i)
            parts.append((i, m))
            fill = (fill + m) % UPDATE_TOKENS
            i += m
        grads = []
        for j, (i, m) in enumerate(parts):
            part = kl[i:i + m].sum()
            gs = torch.autograd.grad(part * (scale["S"] / UPDATE_TOKENS), params, retain_graph=j < len(parts) - 1)
            grads.append(([g.float() / scale["S"] for g in gs], part.item(), m))
        del kl
        times["student_fwd_bwd_s"] += time.perf_counter() - t0 - t_teacher
        for gs, lval, m in grads:
            for a_, g in zip(acc, gs):
                a_.add_(g)
            loss_acc += lval
            in_update += m
            if in_update == UPDATE_TOKENS:
                step(in_update)
                in_update, loss_acc = 0, 0.0
        if upd and upd % 10 == 0 and in_update == 0:
            log(f"[{method} s{seed}] update {upd}: mean KL {upd_log[-1]['mean_kl']:.4f}, used {sch.used}")
    if in_update:
        step(in_update)
    total = time.perf_counter() - t_start
    summary = {"method": method, "seed": seed, "updates": upd, "teacher_scored_tokens": dict(sch.used),
               "presentations": k, "skipped_updates": sum(u["skipped_overflow"] for u in upd_log),
               "times_s": {**times, "train_total_s": total},
               "peak_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20 if amp else None,
               **count_params(student)}
    return lora_state(student), summary, pres_log, upd_log
