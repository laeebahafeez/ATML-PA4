"""Task 3 driver: exact speculative sampling and draft distillation (Qwen2.5 1.5B target, 0.5B draft).

    python scripts/task3.py check                      # tokenizer/template agreement + real-model sampler checks
    python scripts/task3.py markov                     # 100k-sequence chi-square + negative control
    python scripts/task3.py cost-profile --drafts original
    python scripts/task3.py spec-bench --drafts original          # step 2 baseline
    python scripts/task3.py make-course-banks          # teacher/original-draft banks (course script cannot run)
    python scripts/task3.py make-spec-bank             # bank (iii) + consistency check vs teacher bank
    python scripts/task3.py distill --method off --seed 6304      # (x2 seeds) step 3
    python scripts/task3.py distill --method on  --seed 6304      # (x2 seeds) step 4
    python scripts/task3.py merge                      # merge + merged/unmerged check, save merged checkpoints
    python scripts/task3.py student-banks              # each trained student's own-policy bank
    python scripts/task3.py bank-metrics               # step 5 on all banks x all drafts
    python scripts/task3.py spec-bench                 # step 6: all drafts, gamma 2/4, 2 reps, adjacent target-only
    python scripts/task3.py spec-bench --ignore-eos-diag          # 24 math prompts, fixed 64 tokens
    python scripts/task3.py spec-bench --unmerged on_s6304 --limit 24 --gammas 4   # wrapper overhead
    python scripts/task3.py cost-profile               # all drafts, several context lengths
    python scripts/task3.py accuracy                   # step 7 standalone answer quality
    python scripts/task3.py compare                    # summaries, bootstrap CIs, cost model, break-even

Add --smoke to run on tiny random models with synthetic prompts (CPU).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pa4.common import default_data_root, env_info, read_jsonl, write_json, write_jsonl  # noqa: E402
from pa4.spec import banks as B, bench, data as D, distill as DS, lora  # noqa: E402
from pa4.spec.sampler import HFAdapter, markov_chi2, speculative_generate  # noqa: E402
from pa4.stats import paired_bootstrap_mean  # noqa: E402

SEEDS = (6304, 6305)
STUDENTS = [f"{m}_s{s}" for m in ("off", "on") for s in SEEDS]


# ==================================================================================== loading
class Ctx:
    def __init__(self, a):
        self.a = a
        self.dev = a.device
        self.out = a.out
        self.ck = a.ckpt
        self.rev = {}
        lock = default_data_root() / "data" / "local_source_revisions.json"
        if lock.exists() and not a.smoke:
            self.rev = json.loads(lock.read_text())["revisions"]
        self._tok = None

    # --- models
    def _load(self, name, key):
        from transformers import AutoModelForCausalLM
        return AutoModelForCausalLM.from_pretrained(name, revision=self.rev.get(key), torch_dtype=torch.float16,
                                                    attn_implementation="sdpa").to(self.dev).eval()

    def target(self):
        return smoke_models(self.dev)[0] if self.a.smoke else self._load(D.TARGET, "model_target")

    def fresh_draft(self):
        return smoke_models(self.dev)[1] if self.a.smoke else self._load(D.DRAFT, "model_draft")

    def adapter_state(self, name):
        return torch.load(self.ck / f"{name}.pt")

    def draft(self, name):
        """'original', '<method>_s<seed>' (merged into a fresh FP16 backbone) or 'unmerged:<...>'."""
        m = self.fresh_draft()
        if name == "original":
            return m
        if name.startswith("unmerged:"):
            lora.attach_unmerged(m, self.adapter_state(name.split(":", 1)[1]))
        else:
            lora.merge_into(m, self.adapter_state(name))
        return m.eval()

    def tok(self):
        if self._tok is None:
            if self.a.smoke:
                self._tok = SmokeTok()
            else:
                from transformers import AutoTokenizer
                self._tok = AutoTokenizer.from_pretrained(D.TARGET, revision=self.rev.get("model_target"))
        return self._tok

    def draft_tok(self):
        if self.a.smoke:
            return SmokeTok()
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(D.DRAFT, revision=self.rev.get("model_draft"))

    # --- data
    def test_prompts(self):
        ps = smoke_prompts("test") if self.a.smoke else D.test_prompts()
        return ps[: self.a.limit] if self.a.limit else ps

    def train_prompts(self):
        return smoke_train() if self.a.smoke else D.train_prompts()

    def course_banks(self):
        if self.a.smoke:
            p = self.out / "banks" / "smoke_course.jsonl.gz"
            if not p.exists():
                t, tok = self.target(), self.tok()
                rows = B.generate_bank(self.test_prompts(), tok, "teacher", B.policy_bank_fn(t, D.eos_ids(tok), 24), self.dev)
                write_jsonl(p, rows)
            return read_jsonl(p)
        official = default_data_root() / "data" / "prefix_banks" / "prefix_banks_locked.jsonl.gz"
        if official.exists():
            return read_jsonl(official)
        local = self.out / "course_banks" / "prefix_banks_local.jsonl.gz"
        if not local.exists():
            raise FileNotFoundError("course prefix banks missing: run `python scripts/task3.py make-course-banks`")
        return read_jsonl(local)

    def quota(self):
        return {"math": 300, "short": 100} if self.a.smoke else DS.QUOTA


def smoke_models(dev):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    out = []
    for seed, (h, L) in [(0, (128, 2)), (1, (64, 1))]:
        cfg = Qwen2Config(vocab_size=96, hidden_size=h, intermediate_size=2 * h, num_hidden_layers=L,
                          num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True)
        torch.manual_seed(seed)
        out.append(Qwen2ForCausalLM(cfg).to(dev).eval())
    return out


class SmokeTok:
    eos_token_id = 1

    def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=True):
        return [2] + [3 + ord(c) % 90 for c in msgs[0]["content"]] + [2]

    def convert_tokens_to_ids(self, t):
        return 1

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(48 + i % 10) if i % 3 else " " for i in ids)


def smoke_prompts(split):
    out = []
    for i in range(4):
        out.append({"id": f"GSM8K-{i:04d}", "domain": "math", "text": f"what is {i} plus {i}?", "answer": str(2 * i),
                    "workload": "math"})
        out.append({"id": f"SHORT-{split}-{i}", "domain": "short", "text": f"code AB{i}. output code", "answer": f"AB{i}",
                    "family": i % 3, "workload": "short_familiar" if i % 2 else "short_shifted"})
    return out


def smoke_train():
    ps = smoke_prompts("train")
    return {"math": [p for p in ps if p["domain"] == "math"], "short": [p for p in ps if p["domain"] == "short"]}


def free(*ms):
    for m in ms:
        del m
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def meta_of(prompts):
    return {p["id"]: p for p in prompts}


# ==================================================================================== commands
@torch.no_grad()
def cmd_check(c: Ctx):
    tok, dtok = c.tok(), c.draft_tok()
    prompts = c.test_prompts()
    tr = c.train_prompts()
    mismatch = [p["id"] for p in prompts + tr["math"][:50] + tr["short"][:50]
                if D.chat_ids(tok, p["text"]) != D.chat_ids(dtok, p["text"])]
    res = {"tokenizer_template_mismatches": mismatch, "eos_ids": sorted(D.eos_ids(tok)),
           "draft_eos_ids": sorted(D.eos_ids(dtok))}
    t, d = c.target(), c.fresh_draft()
    ids = D.chat_ids(tok, prompts[0]["text"])
    ext = ids + [ids[-1]] * 5
    full = torch.softmax(t(input_ids=torch.tensor([ext], device=c.dev)).logits[0].float(), -1)
    a = HFAdapter(t)
    split = torch.cat([a.feed(ext[:len(ids) - 1]), a.feed(ext[len(ids) - 1:len(ids) + 2]), a.feed(ext[len(ids) + 2:])])
    res["split_prefill_max_abs_prob_diff"] = (full - split).abs().max().item()
    # crop/rollback consistency: feed A, crop, feed B == fresh forward over prompt + B
    a.reset(); a.feed(ids); n0 = a.n
    a.feed([5, 6, 7]); a.crop(n0)
    pb = a.feed([8, 9])
    fresh = torch.softmax(t(input_ids=torch.tensor([ids + [8, 9]], device=c.dev)).logits[0, -2:].float(), -1)
    res["crop_refeed_max_abs_prob_diff"] = (pb - fresh).abs().max().item()
    # draft == target: every proposal accepted, bonus every round; gamma = 1 rounds
    eos = D.eos_ids(tok)
    g = torch.Generator(device=c.dev).manual_seed(0)
    out, st = speculative_generate(HFAdapter(t), HFAdapter(t), ids, 4, 24, set(), g)
    res["identical_draft"] = {"accepted": st.accepted, "proposed": st.proposed, "bonus": st.bonus,
                              "rounds": st.rounds, "tokens": len(out)}
    g = torch.Generator(device=c.dev).manual_seed(0)
    out1, st1 = speculative_generate(HFAdapter(t), HFAdapter(d), ids, 1, 24, eos, g)
    res["gamma1"] = {"rounds": st1.rounds, "proposed": st1.proposed, "tokens": len(out1), "termination": st1.termination}
    write_json(c.out / "check.json", {**res, "env": env_info()})
    print(json.dumps(res, indent=1))


def cmd_markov(c: Ctx):
    T = torch.tensor([[.5, .3, .2, 0], [.2, .2, .6, 0], [.3, .4, .3, 0], [.6, .3, .1, 0]])
    Dm = torch.tensor([[.2, .5, .3, 0], [.4, .4, .2, 0], [.1, .1, .8, 0], [.3, .3, .4, 0]])
    n = 2000 if c.a.smoke else 100_000
    res = [markov_chi2(T, Dm, 2, n), markov_chi2(T, Dm, 4, n), markov_chi2(T, Dm, 2, n, residual="target")]
    for r in res:
        print(r["gamma"], r["residual"], f"chi2={r['chi2']:.1f} df={r['df']} p={r['p_value']:.3g}")
    write_json(c.out / "markov_chi2.json", {"target": T.tolist(), "draft": Dm.tolist(), "start_symbol": 3,
                                            "sequence_length": 3, "results": res})


def cmd_make_course_banks(c: Ctx):
    """Teacher and original-draft banks (course definitions: same 120 prompts, seeds 6304 + 10007 j
    (+123 for the draft), 192-token cap, same position rule and schema) generated with our exact
    temperature-1 sampler. The course's setup_data.py --prefix-banks cannot run under the pinned
    transformers==4.57.1 (generate() rejects its generator= argument), so it produces no file."""
    tok, eos = c.tok(), D.eos_ids(c.tok())
    out = c.out / "course_banks" / "prefix_banks_local.jsonl.gz"
    if out.exists() and not c.a.force:
        print("exists:", out)
        return
    cap = 24 if c.a.smoke else 192
    rows, secs = [], {}
    for which, load in (("teacher", c.target), ("original_draft", c.fresh_draft)):
        m = load()
        t0 = time.perf_counter()
        part = B.generate_bank(c.test_prompts(), tok, which, B.policy_bank_fn(m, eos, cap), c.dev)
        secs[which] = time.perf_counter() - t0
        for r in part:
            r["producer"] = "pa4 sampler (course script incompatible with pinned transformers)"
        rows += part
        free(m)
    write_jsonl(out, rows)
    write_json(out.parent / "prefix_banks_local.json", {"seconds": secs, "rows": len(rows), "cap": cap,
                                                         "note": cmd_make_course_banks.__doc__, "env": env_info()})
    print("wrote", out, len(rows), "rows")


def cmd_make_spec_bank(c: Ctx):
    tok, t, d = c.tok(), c.target(), c.fresh_draft()
    prompts = c.test_prompts()
    t0 = time.perf_counter()
    bank = c.out / "banks" / "exact_spec_original_gamma4.jsonl.gz"
    if bank.exists() and not c.a.force:       # reuse a completed bank (generation is the slow part)
        rows = read_jsonl(bank)
        print("reusing", bank, len(rows), "rows")
    else:
        rows = B.generate_bank(prompts, tok, "exact_spec_original_gamma4", B.spec_bank_fn(t, d, D.eos_ids(tok), 4,
                               24 if c.a.smoke else 192), c.dev)
        write_jsonl(bank, rows)
    teach = [r for r in c.course_banks() if r["bank"] == "teacher"]
    pa = B.target_logprob_profile(t, tok, teach, c.dev)
    pb = B.target_logprob_profile(t, tok, rows, c.dev)
    ids = sorted(set(pa) & set(pb))
    res = {"seconds": time.perf_counter() - t0, "n_prompts": len(ids),
           "mean_target_logprob": paired_bootstrap_mean([pa[i]["mean_target_logprob"] for i in ids],
                                                        [pb[i]["mean_target_logprob"] for i in ids], c.a.n_boot, scale=1.0),
           "source_length": paired_bootstrap_mean([pa[i]["source_length"] for i in ids],
                                                  [pb[i]["source_length"] for i in ids], c.a.n_boot, scale=1.0),
           "eos_before_cap": paired_bootstrap_mean([float(pa[i]["source_length"] < 192) for i in ids],
                                                   [float(pb[i]["source_length"] < 192) for i in ids], c.a.n_boot),
           "note": "diff = exact-spec bank minus teacher bank; same prompts and sampling settings; CIs should cover 0"}
    write_json(c.out / "banks" / "consistency_teacher_vs_exact_spec.json", res)
    print(json.dumps({k: v for k, v in res.items() if k != "note"}, indent=1))


def cmd_distill(c: Ctx):
    a = c.a
    tok, eos = c.tok(), D.eos_ids(c.tok())
    teacher, student = c.target(), c.fresh_draft()
    prompts = c.train_prompts()
    d = c.out / "distill" / f"{a.method}_s{a.seed}"
    coll, coll_s = None, 0.0
    if a.method == "off":
        cp = c.out / "distill" / f"teacher_collection_s{a.seed}.jsonl.gz"
        if cp.exists():
            coll = {r["source_id"]: r for r in read_jsonl(cp)}
            coll_s = json.loads((cp.parent / f"teacher_collection_s{a.seed}.json").read_text())["seconds"]
        else:
            coll, coll_s = DS.teacher_collection(teacher, tok, prompts, a.seed, eos, c.dev, c.quota())
            write_jsonl(cp, coll.values())
            write_json(cp.parent / f"teacher_collection_s{a.seed}.json",
                       {"seconds": coll_s, "responses": len(coll),
                        "response_tokens": sum(len(r["response_ids"]) for r in coll.values())})
    state, summ, pres, upd = DS.train(student, teacher, tok, prompts, a.method, a.seed, eos, c.dev, coll, c.quota())
    summ["times_s"]["teacher_collection_s"] = coll_s
    c.ck.mkdir(parents=True, exist_ok=True)
    torch.save(state, c.ck / f"{a.method}_s{a.seed}.pt")
    write_json(d / "summary.json", {**summ, "env": env_info()})
    write_jsonl(d / "presentations.jsonl.gz", pres)
    write_jsonl(d / "updates.jsonl", upd)
    print(json.dumps({k: v for k, v in summ.items()}, indent=1, default=str))


@torch.no_grad()
def cmd_merge(c: Ctx):
    tok = c.tok()
    prompts = c.test_prompts()[:8]
    rows = []
    for name in c.a.students:
        st = c.adapter_state(name)
        un = c.fresh_draft()
        lora.attach_unmerged(un, st)
        m = c.fresh_draft()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        lora.merge_into(m, st)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        merge_s = time.perf_counter() - t0
        diffs = []
        for p in prompts:
            ids = torch.tensor([D.chat_ids(tok, p["text"])], device=c.dev)
            diffs.append((un(input_ids=ids).logits.float() - m(input_ids=ids).logits.float()).abs().max().item())
        orig = c.fresh_draft()
        ids = torch.tensor([D.chat_ids(tok, prompts[0]["text"])], device=c.dev)
        moved = (orig(input_ids=ids).logits.float() - m(input_ids=ids).logits.float()).abs().max().item()
        r = {"student": name, "merge_seconds": merge_s, "max_abs_logit_diff_merged_vs_unmerged": max(diffs),
             "max_abs_logit_diff_vs_original": moved, **lora.count_params(un)}
        if c.a.save_merged and not c.a.smoke:
            m.save_pretrained(c.ck / f"merged_{name}")
        rows.append(r)
        print(r)
        free(un, m, orig)
    write_jsonl(c.out / "merge_check.jsonl", rows)


def cmd_student_banks(c: Ctx):
    tok, eos = c.tok(), D.eos_ids(c.tok())
    for name in c.a.students:
        m = c.draft(name)
        rows = B.generate_bank(c.test_prompts(), tok, f"student_{name}", B.policy_bank_fn(m, eos, 24 if c.a.smoke else 192), c.dev)
        for r in rows:
            r["producer"] = name
        write_jsonl(c.out / "banks" / f"student_{name}.jsonl.gz", rows)
        free(m)


def all_banks(c: Ctx):
    rows = list(c.course_banks())
    for p in sorted((c.out / "banks").glob("*.jsonl.gz")):
        if p.name.startswith("smoke_course"):
            continue
        rows += read_jsonl(p)
    return rows


def cmd_bank_metrics(c: Ctx):
    tok = c.tok()
    t = c.target()
    rows = all_banks(c)
    meta = meta_of(c.test_prompts())
    if c.a.limit:
        rows = [r for r in rows if r["prompt_id"] in meta]
    out = []
    for name in ["original"] + c.a.students:
        d = c.draft(name)
        out += B.bank_metrics(t, {name: d}, tok, rows, meta, c.dev)
        print("bank metrics done for", name, flush=True)
        free(d)
    write_jsonl(c.out / "bank_metrics.jsonl.gz", out)


def cmd_accuracy(c: Ctx):
    tok, eos = c.tok(), D.eos_ids(c.tok())
    prompts = c.test_prompts()
    rows = []
    for name in ["target", "original"] + c.a.students:
        m = c.target() if name == "target" else c.draft(name)
        a = HFAdapter(m)
        for j, p in enumerate(prompts):
            cap = (24 if c.a.smoke else D.CAPS_ANSWER[p["domain"]])
            g = torch.Generator(device=c.dev).manual_seed(6304 + 7919 * j)
            from pa4.spec.sampler import target_generate
            out, st = target_generate(a, D.chat_ids(tok, p["text"]), cap, eos, g)
            text = tok.decode(out, skip_special_tokens=True)
            rows.append({"model": name, "prompt_id": p["id"], "domain": p["domain"], "workload": p["workload"],
                         "cap": cap, "output_tokens": len(out), "text": text,
                         **D.score_answer(p, text, st.termination == "eos")})
        print("accuracy done for", name, flush=True)
        free(m)
    write_jsonl(c.out / "accuracy.jsonl.gz", rows)


def cmd_spec_bench(c: Ctx):
    a = c.a
    tok, eos = c.tok(), D.eos_ids(c.tok())
    prompts = c.test_prompts()
    tag = "ignore_eos_diag" if a.ignore_eos_diag else ("unmerged" if a.unmerged else "main")
    if a.ignore_eos_diag:
        prompts = [p for p in prompts if p["domain"] == "math"][:24]
        eos_used = set()
    else:
        eos_used = eos
    names = [f"unmerged:{a.unmerged}"] if a.unmerged else (a.drafts or ["original"] + a.students)
    path = c.out / f"spec_{tag}.jsonl"
    rows = read_jsonl(path) if path.exists() else []
    done = {(r["draft"], r["gamma"], r["prompt_id"], r["rep"]) for r in rows}
    t0 = time.perf_counter()
    t = c.target()
    drafts = {n: c.draft(n) for n in names}
    load_s = time.perf_counter() - t0
    cap = 16 if a.smoke else 64
    warm = {}   # warm-setup: one untimed-for-results generation per draft (CUDA context, kernels, caches)
    wids = D.chat_ids(tok, prompts[0]["text"])
    for n in names:
        t0 = time.perf_counter()
        bench.run_once(t, drafts[n], wids, a.gammas[0], cap, eos_used, 0, c.dev)
        warm[n] = time.perf_counter() - t0
    for j, p in enumerate(prompts):
        ids = D.chat_ids(tok, p["text"])
        for rep in range(a.reps):
            conds = [(n, g) for n in names for g in a.gammas]
            k = (j + rep) % len(conds)                  # counterbalanced, rotating order
            conds = conds[k:] + conds[:k]
            if (j + rep) % 2:
                conds = conds[::-1]
            seed = 6304 + 100_003 * rep + 7919 * j       # common random numbers across conditions
            for n, g in conds:
                if (n, g, p["id"], rep) in done:
                    continue
                spec = bench.run_once(t, drafts[n], ids, g, cap, eos_used, seed, c.dev)
                base = bench.run_once(t, None, ids, g, cap, eos_used, seed, c.dev)   # adjacent target-only
                rows.append({"draft": n, "gamma": g, "prompt_id": p["id"], "domain": p["domain"],
                             "workload": p["workload"], "rep": rep, "seed": seed, "cap": cap,
                             "ignore_eos": a.ignore_eos_diag, "spec": spec, "target_only": base,
                             "ms_per_token": {"spec": spec["total_ms"] / max(spec["output_tokens"], 1),
                                              "target_only": base["total_ms"] / max(base["output_tokens"], 1)},
                             # per-token speedup (lengths differ under EOS-aware sampling)
                             "throughput_ratio": (spec["tokens_per_s"] or 0) / max(base["tokens_per_s"] or 1e-9, 1e-9)})
        write_jsonl(path, rows)
        print(f"spec-bench {tag}: prompt {j + 1}/{len(prompts)}", flush=True)
    write_json(c.out / f"spec_{tag}_env.json", {**env_info(), "drafts": names, "gammas": a.gammas, "reps": a.reps,
                                               "model_load_seconds": load_s, "warm_setup_seconds": warm})


def cmd_cost_profile(c: Ctx):
    tok = c.tok()
    t = c.target()
    base_ids = D.chat_ids(tok, c.test_prompts()[0]["text"])
    lengths = (16, 32) if c.a.smoke else (64, 256, 512)
    res = []
    for name in c.a.drafts or ["original", STUDENTS[0], f"unmerged:{STUDENTS[0]}"]:
        d = c.draft(name)
        for L in lengths:
            ids = (base_ids * (L // len(base_ids) + 1))[:L]
            r = bench.step_costs(t, d, ids, tuple(c.a.gammas), reps=2 if c.a.smoke else 10,
                                 warmup=1 if c.a.smoke else 3, device=c.dev)
            res.append({"draft": name, **r})
            print(name, L, f"c={r['c']:.3f}", {g: round(r[f'v_{g}'], 3) for g in c.a.gammas}, flush=True)
        free(d)
    write_jsonl(c.out / "cost_profile.jsonl", res)


def cmd_compare(c: Ctx):
    a, out = c.a, {}

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else None

    # ---- step 5: distribution alignment
    bp = c.out / "bank_metrics.jsonl.gz"
    if bp.exists():
        bm = read_jsonl(bp)
        agg = defaultdict(list)
        for r in bm:
            for key in [(r["draft"], r["bank"], "all"), (r["draft"], r["bank"], f"workload={r['workload']}"),
                        (r["draft"], r["bank"], f"pos={r['position_bin']}")]:
                agg[key].append(r)
        out["bank_alignment"] = [{"draft": k[0], "bank": k[1], "slice": k[2], "n_positions": len(v),
                                  **{m: mean([r[m] for r in v]) for m in ("fkl", "rkl", "tv", "greedy_agree", "exp_accept")}}
                                 for k, v in sorted(agg.items())]
        # seed dispersion for trained students
        disp = []
        for meth in ("off", "on"):
            for bank in sorted({r["bank"] for r in bm}):
                vals = [mean([r["exp_accept"] for r in bm if r["draft"] == f"{meth}_s{s}" and r["bank"] == bank]) for s in SEEDS]
                if all(v is not None for v in vals):
                    disp.append({"method": meth, "bank": bank, "exp_accept_by_seed": vals,
                                 "range": max(vals) - min(vals)})
        out["seed_dispersion"] = disp
        # paired (same prefixes) off vs on, original vs each
        pairs = []
        key = lambda r: (r["bank"], r["prompt_id"], r["position"])  # noqa: E731
        by = defaultdict(dict)
        for r in bm:
            by[r["draft"]][key(r)] = r
        for x, y in [("original", s) for s in STUDENTS] + [(f"off_s{s}", f"on_s{s}") for s in SEEDS]:
            if x in by and y in by:
                ks = sorted(set(by[x]) & set(by[y]))
                pairs.append({"a": x, "b": y, "metric": "exp_accept", "unit": "raw (prefix-level resampling)",
                              **paired_bootstrap_mean([by[x][k]["exp_accept"] for k in ks],
                                                      [by[y][k]["exp_accept"] for k in ks], a.n_boot, scale=1.0)})
        out["alignment_pairs"] = pairs
        # aligned prefix-level disagreements: largest-TV positions where greedy tokens differ
        try:
            tok = c.tok()
            dec = (lambda i: tok.decode([i])) if hasattr(tok, "decode") else str
        except Exception:  # noqa: BLE001 - tokenizer unavailable offline
            dec = str
        dis = []
        for dname in ["original"] + [s for s in STUDENTS if s in by]:
            cand = sorted((r for r in bm if r["draft"] == dname and r["bank"] == "teacher" and r.get("greedy_agree") == 0),
                          key=lambda r: -r["tv"])[:8]
            for r in cand:
                dis.append({"draft": dname, "prompt_id": r["prompt_id"], "position": r["position"], "workload": r["workload"],
                            "tv": r["tv"], "target_top": dec(r["target_top"]), "p_target_top": r["p_target_top"],
                            "draft_top": dec(r["draft_top"]), "q_draft_top": r["q_draft_top"],
                            "q_of_target_top": r["q_of_target_top"]})
        out["prefix_disagreements"] = dis

    # ---- step 6/7: speculative execution
    cp = c.out / "cost_profile.jsonl"
    costs = read_jsonl(cp) if cp.exists() else []
    sp = c.out / "spec_main.jsonl"
    if sp.exists():
        rows = read_jsonl(sp)
        summ = []
        for (dname, g) in sorted({(r["draft"], r["gamma"]) for r in rows}):
            rs = [r for r in rows if r["draft"] == dname and r["gamma"] == g]
            S = [r["spec"] for r in rs]
            rounds = sum(s["rounds"] for s in S)
            acc = sum(s["accepted"] for s in S) / max(sum(s["examined"] for s in S), 1)
            tdec = mean([s["times_ms"]["draft"] for s in S])
            row = {"draft": dname, "gamma": g, "n_runs": len(rs),
                   "accepted_over_examined": acc,
                   "accepted_over_proposed": sum(s["accepted"] for s in S) / max(sum(s["proposed"] for s in S), 1),
                   "mean_accepted_per_verification": sum(s["accepted"] for s in S) / max(rounds, 1),
                   "target_passes_per_token": sum(s["target_passes"] for s in S) / max(sum(s["output_tokens"] for s in S), 1),
                   "target_only_passes_per_token": sum(r["target_only"]["target_passes"] for r in rs) / max(sum(r["target_only"]["output_tokens"] for r in rs), 1),
                   "draft_passes_per_token": sum(s["draft_passes"] for s in S) / max(sum(s["output_tokens"] for s in S), 1),
                   "eos_rate": mean([float(s["eos"]) for s in S]),
                   "tokens_per_s": mean([s["tokens_per_s"] for s in S]),
                   "target_only_tokens_per_s": mean([r["target_only"]["tokens_per_s"] for r in rs]),
                   "throughput_ratio_mean": mean([r["throughput_ratio"] for r in rs]),
                   "time_decomposition_ms_mean": {k: mean([s["times_ms"][k] for s in S]) for k in S[0]["times_ms"]},
                   "draft_time_ms_mean": tdec,
                   "peak_allocated_MiB": mean([s["peak_allocated_MiB"] for s in S])}
            for wl in sorted({r["workload"] for r in rs}):
                sub = [r for r in rs if r["workload"] == wl]
                row[f"throughput_ratio_{wl}"] = mean([r["throughput_ratio"] for r in sub])
                row[f"accept_{wl}"] = sum(r["spec"]["accepted"] for r in sub) / max(sum(r["spec"]["examined"] for r in sub), 1)
            # paired bootstrap over prompts: speculative vs adjacent target-only time ratio
            per_prompt = defaultdict(list)
            for r in rs:
                per_prompt[r["prompt_id"]].append(r)
            pid = sorted(per_prompt)
            # paired over prompts: log(target ms/token) - log(spec ms/token) = log per-token speedup
            row["log_speedup_ci_over_prompts"] = paired_bootstrap_mean(
                [mean([math.log(r["ms_per_token"]["spec"]) for r in per_prompt[i]]) for i in pid],
                [mean([math.log(r["ms_per_token"]["target_only"]) for r in per_prompt[i]]) for i in pid],
                a.n_boot, scale=1.0)
            cst = [x for x in costs if x["draft"] == dname] or [x for x in costs if x["draft"] == "original"]
            if cst:
                cc = mean([x["c"] for x in cst])
                vv = mean([x[f"v_{g}"] for x in cst if f"v_{g}" in x])
                if vv is not None:
                    row.update(c=cc, v=vv, predicted_speedup=bench.predicted_speedup(acc, g, cc, vv),
                               break_even_alpha=bench.break_even_alpha(g, cc, vv),
                               measured_speedup_pooled=sum(r["target_only"]["total_ms"] for r in rs) / sum(r["target_only"]["output_tokens"] for r in rs)
                               / (sum(r["spec"]["total_ms"] for r in rs) / sum(r["spec"]["output_tokens"] for r in rs)))
            # host overhead = decode time not covered by the four timed round components
            row["host_overhead_ms_mean"] = mean([s["decode_ms"] - sum(s["times_ms"][k] for k in ("draft", "verify", "accept", "rollback"))
                                                 for s in S])
            for lo, hi in ((1, 16), (17, 32), (33, 64)):
                sub = [r for r in rs if lo <= r["spec"]["output_tokens"] <= hi]
                if sub:
                    row[f"len{lo}-{hi}_n"] = len(sub)
                    row[f"len{lo}-{hi}_throughput_ratio"] = mean([r["throughput_ratio"] for r in sub])
                    row[f"len{lo}-{hi}_accept"] = sum(r["spec"]["accepted"] for r in sub) / max(sum(r["spec"]["examined"] for r in sub), 1)
            summ.append(row)
        out["speculative"] = summ
        # expected one-token acceptance on common banks vs measured acceptance on own trajectories
        if bp.exists():
            ea = []
            for sr in summ:
                for wl in [None] + sorted({r["workload"] for r in rows}):
                    bank_rows = [r for r in bm if r["draft"] == sr["draft"] and r["bank"] in ("teacher", "exact_spec_original_gamma4")
                                 and (wl is None or r["workload"] == wl)]
                    sub = [r for r in rows if r["draft"] == sr["draft"] and r["gamma"] == sr["gamma"] and (wl is None or r["workload"] == wl)]
                    ea.append({"draft": sr["draft"], "gamma": sr["gamma"], "workload": wl or "all",
                               "expected_accept_target_prefix_banks": mean([r["exp_accept"] for r in bank_rows]),
                               "measured_accepted_over_examined": sum(r["spec"]["accepted"] for r in sub) / max(sum(r["spec"]["examined"] for r in sub), 1)})
            out["expected_vs_measured_acceptance"] = ea
        # paired comparisons between drafts on identical prompts/seeds
        idx = {(r["draft"], r["gamma"], r["prompt_id"], r["rep"]): r for r in rows}
        dp = []
        for g in sorted({r["gamma"] for r in rows}):
            for x, y in [("original", s) for s in STUDENTS] + [(f"off_s{s}", f"on_s{s}") for s in SEEDS]:
                ks = sorted({(k[2], k[3]) for k in idx if k[0] == x and k[1] == g} & {(k[2], k[3]) for k in idx if k[0] == y and k[1] == g})
                if not ks:
                    continue
                pp = sorted({k[0] for k in ks})

                def per(dn, f):
                    return [mean([f(idx[(dn, g, p_, rep)]) for (p_, rep) in ks if p_ == pi]) for pi in pp]
                dp.append({"gamma": g, "a": x, "b": y,
                           "acceptance": paired_bootstrap_mean(per(x, lambda r: r["spec"]["accepted_over_examined"]),
                                                               per(y, lambda r: r["spec"]["accepted_over_examined"]), a.n_boot, scale=1.0),
                           "throughput_ratio": paired_bootstrap_mean(per(x, lambda r: r["throughput_ratio"]),
                                                                     per(y, lambda r: r["throughput_ratio"]), a.n_boot, scale=1.0)})
        out["draft_pairs"] = dp

    # ---- standalone accuracy
    ap = c.out / "accuracy.jsonl.gz"
    if ap.exists():
        acc = read_jsonl(ap)
        out["accuracy"] = [{"model": m, "workload": w,
                            "correct": mean([r["correct"] for r in acc if r["model"] == m and r["workload"] == w]),
                            "format_compliant": mean([r.get("format_compliant") for r in acc if r["model"] == m and r["workload"] == w]),
                            "unextractable": mean([float(not r["extractable"]) for r in acc if r["model"] == m and r["workload"] == w]),
                            "truncated": mean([float(r["truncated"]) for r in acc if r["model"] == m and r["workload"] == w])}
                           for m in sorted({r["model"] for r in acc}) for w in sorted({r["workload"] for r in acc})]

    # ---- distillation cost and deployment break-even
    costs_d = []
    for s in STUDENTS:
        p = c.out / "distill" / s / "summary.json"
        if p.exists():
            sm = json.loads(p.read_text())
            tot = sum(v for k, v in sm["times_s"].items() if k in ("teacher_collection_s", "train_total_s"))
            row = {"student": s, "train_and_rollout_seconds": tot, **sm["times_s"], "updates": sm["updates"],
                   "skipped_updates": sm["skipped_updates"]}
            mc = c.out / "merge_check.jsonl"
            if mc.exists():
                mm = {r["student"]: r for r in read_jsonl(mc)}
                row["merge_seconds"] = mm.get(s, {}).get("merge_seconds")
                tot += row["merge_seconds"] or 0
            for sr in out.get("speculative", []):
                if sr["draft"] == s:
                    rs = [r for r in read_jsonl(sp) if r["draft"] == s and r["gamma"] == sr["gamma"]]
                    # per-request saving = per-token time difference x mean output length of this draft's runs
                    L_out = mean([r["spec"]["output_tokens"] for r in rs])
                    saving = mean([r["ms_per_token"]["target_only"] - r["ms_per_token"]["spec"] for r in rs]) * L_out / 1e3
                    orig = [r for r in read_jsonl(sp) if r["draft"] == "original" and r["gamma"] == sr["gamma"]]
                    # The original-draft rows may come from a different session (notebook 03) than the students'
                    # (notebook 04), so absolute ms are not comparable. Compare spec time normalized by each run's
                    # adjacent target-only time, then convert with this student's own target ms/token.
                    rel = lambda xs: mean([r["ms_per_token"]["spec"] / r["ms_per_token"]["target_only"] for r in xs])
                    tgt_ms = mean([r["ms_per_token"]["target_only"] for r in rs])
                    saving_vs_orig = ((rel(orig) - rel(rs)) * tgt_ms * L_out / 1e3) if orig else None
                    row[f"gamma{sr['gamma']}_saving_s_per_request_vs_target_only"] = saving
                    row[f"gamma{sr['gamma']}_saving_s_per_request_vs_original_draft"] = saving_vs_orig
                    row[f"gamma{sr['gamma']}_requests_to_amortize_vs_original"] = (tot / saving_vs_orig) if saving_vs_orig and saving_vs_orig > 0 else None
            costs_d.append(row)
    out["distillation_costs"] = costs_d
    write_json(c.out / "summary.json", out)
    for k, v in out.items():
        print(f"== {k}: {len(v) if isinstance(v, list) else ''}")
        for r in (v[:12] if isinstance(v, list) else []):
            print("  ", {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in r.items() if not isinstance(vv, (dict, list))})


COMMANDS = {"check": cmd_check, "markov": cmd_markov, "make-course-banks": cmd_make_course_banks,
            "make-spec-bank": cmd_make_spec_bank, "distill": cmd_distill,
            "merge": cmd_merge, "student-banks": cmd_student_banks, "bank-metrics": cmd_bank_metrics,
            "accuracy": cmd_accuracy, "spec-bench": cmd_spec_bench, "cost-profile": cmd_cost_profile,
            "compare": cmd_compare}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=list(COMMANDS))
    p.add_argument("--method", choices=["off", "on"])
    p.add_argument("--seed", type=int, choices=list(SEEDS), default=6304)
    p.add_argument("--students", nargs="+", default=list(STUDENTS))
    p.add_argument("--drafts", nargs="+")
    p.add_argument("--gammas", type=int, nargs="+", default=[2, 4])
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--limit", type=int)
    p.add_argument("--ignore-eos-diag", action="store_true")
    p.add_argument("--unmerged")
    p.add_argument("--save-merged", action="store_true", default=True)
    p.add_argument("--n-boot", type=int, default=10_000)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=Path("results/task3"))
    p.add_argument("--ckpt", type=Path, default=Path("checkpoints/task3"))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--force", action="store_true", help="regenerate banks that already exist")
    args = p.parse_args()
    if args.command == "distill" and not args.method:
        p.error("distill needs --method off|on")
    if args.smoke:
        args.n_boot = 200
    COMMANDS[args.command](Ctx(args))


if __name__ == "__main__":
    main()
