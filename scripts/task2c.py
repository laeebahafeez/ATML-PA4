"""Task 2C driver: KV-cache memory for Qwen2.5-1.5B-Instruct (FP16, greedy).

    python scripts/task2c.py validate          # C1: split-prefill/decode == full forward; 100% cache == generate()
    python scripts/task2c.py eviction-check    # exact check of eviction + rotary/storage position handling
    python scripts/task2c.py run               # C2-C5 accuracy/NLL/KL/bytes/time for 180 prompts x 6 methods
    python scripts/task2c.py bench             # C5 packed INT4 encode/decode + decode-step latency, B in {1,8}
    python scripts/task2c.py examples          # aligned generations + evidence spans + selection masks (6 prompts)
    python scripts/task2c.py compare           # tables by factor + paired bootstrap over prompts

Add --smoke for a CPU run on a tiny random Qwen2 model with synthetic prompts.
No retention parameter is tuned: 8 sinks / 64 recent / INT2 are fixed by the manual, so no
development prompts are needed and the 180 frozen prompts are used only for evaluation.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pa4.common import default_data_root, env_info, read_jsonl, summarize_times, write_json, write_jsonl  # noqa: E402
from pa4.kv.policies import METHODS, cache_kv, set_cache_kv  # noqa: E402
from pa4.kv.quant import GROUP, manual_bytes, pack_tokens, unpack_tokens  # noqa: E402
from pa4.kv.run import _fwd, build_prompt, run_case  # noqa: E402
from pa4.stats import paired_bootstrap_mean  # noqa: E402

TARGET = "Qwen/Qwen2.5-1.5B-Instruct"


# =================================================================================== loading
def load(args):
    if args.smoke:
        return smoke_model(args.device)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    lock = default_data_root() / "data" / "local_source_revisions.json"
    rev = json.loads(lock.read_text())["revisions"]["model_target"] if lock.exists() else None
    tok = AutoTokenizer.from_pretrained(TARGET, revision=rev)
    m = AutoModelForCausalLM.from_pretrained(TARGET, revision=rev, torch_dtype=torch.float16,
                                             attn_implementation="sdpa").to(args.device).eval()
    m.pa4_revision = rev
    return m, tok


def cases(args):
    if args.smoke:
        return smoke_cases()
    rows = read_jsonl(default_data_root() / "data" / "kv_retrieval" / "kv_retrieval_cases.jsonl.gz")
    assert len(rows) == 180
    return rows[: args.limit] if args.limit else rows


def smoke_model(device):
    """Tiny random Qwen2 with GQA plus a character-level tokenizer exposing the bits we use."""
    from transformers import Qwen2Config, Qwen2ForCausalLM
    cfg = Qwen2Config(vocab_size=160, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096)
    torch.manual_seed(0)
    return Qwen2ForCausalLM(cfg).to(device).eval(), SmokeTok()


class SmokeTok:
    eos_token_id = 1

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        text = "<u>" + msgs[0]["content"] + "</u><a>"
        return self(text)["input_ids"] if tokenize else text

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids = [2 + ord(c) % 150 for c in text]
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return out

    def convert_tokens_to_ids(self, t):
        return 1

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(48 + i % 10) for i in ids)


def smoke_cases():
    out = []
    for i, (pos, dis) in enumerate([("start", 0), ("middle", 2), ("end", 8)]):
        filler = "".join(f"line {j:04d} shipped {j * 7 % 997} parcels.\n" for j in range(14 + 3 * i))
        ev = f"IMPORTANT RECORD: access code for CASE-{i} is {10000 + i * 1111}.\n"
        cut = {"start": 0, "middle": len(filler) // 2, "end": len(filler)}[pos]
        text = filler[:cut] + ev + filler[cut:] + f"QUESTION_BEGIN\nWhat is the access code for CASE-{i}? Reply with only five digits."
        a = text.index(ev)
        out.append({"id": f"smoke-{i}", "user_text": text, "code": str(10000 + i * 1111), "position": pos,
                    "distractors": dis, "target_tokens": 2048, "evidence_char_start": a,
                    "evidence_char_end": a + len(ev) - 1})
    return out


# =================================================================================== commands
@torch.no_grad()
def cmd_validate(args):
    """C1. (a) direct full-forward logits vs context-prefill + suffix-prefill + token-by-token decode
    on prompt + gold answer; (b) our FP16 pipeline's greedy tokens == model.generate greedy tokens."""
    from transformers import DynamicCache
    model, tok = load(args)
    rows = []
    for case in cases(args)[: args.n_validate]:
        P = build_prompt(tok, case)
        ids = torch.tensor(P["ids"] + P["answer_ids"], device=args.device)[None]
        L, S = P["L"], P["suffix_len"]
        full = model(input_ids=ids).logits[0].float()
        cache = DynamicCache()
        parts = [model(input_ids=ids[:, :L], past_key_values=cache, use_cache=True).logits[0]]
        parts.append(_fwd(model, ids[:, L:L + S], cache, L, L).logits[0])
        for t in range(L + S, ids.shape[1]):
            parts.append(_fwd(model, ids[:, t:t + 1], cache, t, t).logits[0])
        split = torch.cat(parts).float()
        d = (full - split).abs()
        gen = model.generate(ids[:, :L + S], max_new_tokens=args.max_new, do_sample=False,
                             pad_token_id=tok.eos_token_id, attention_mask=torch.ones_like(ids[:, :L + S]))
        ref_text = tok.decode(gen[0, L + S:].tolist(), skip_special_tokens=True)
        ours = run_case(model, tok, case, methods=("fp16",), max_new=args.max_new, device=args.device)[0]
        rows.append({"id": case["id"], "L_context": L, "suffix_tokens": S,
                     "max_abs_logit_diff_split_vs_full": d.max().item(),
                     "max_abs_logit_diff_last_positions": d[L - 1:].max().item(),
                     "argmax_agree_all": float((full.argmax(-1) == split.argmax(-1)).float().mean()),
                     "all_finite": bool(torch.isfinite(split).all() and torch.isfinite(full).all()),
                     "generate_text": ref_text, "pipeline_text": ours["generation"],
                     "pipeline_matches_generate": ours["generation"].strip() == ref_text.strip()})
        print(rows[-1], flush=True)
    write_jsonl(args.out / "c1_validation.jsonl", rows)
    write_json(args.out / "env.json", {**env_info(), "model": TARGET, "revision": getattr(model, "pa4_revision", None)})


@torch.no_grad()
def eviction_equivalence(model, tok, case, keep_frac=0.5, device="cpu") -> dict:
    """Keep the same random subset of context positions in every layer/head. Suffix logits from the
    evicted cache (original rotary positions, storage cache_position) must equal a full forward in
    which the evicted positions are masked out with a 2-D attention mask and positions are unchanged."""
    from transformers import DynamicCache
    P = build_prompt(tok, case)
    ids = torch.tensor(P["ids"], device=device)[None]
    L = P["L"]
    g = torch.Generator().manual_seed(0)
    keep = torch.rand(L, generator=g) < keep_frac
    keep[:8] = True
    keep[-8:] = True
    idx = keep.nonzero().squeeze(1).to(device)
    cache = DynamicCache()
    model(input_ids=ids[:, :L], past_key_values=cache, use_cache=True)
    for i in range(len(cache.layers)):
        k, v = cache_kv(cache, i)
        set_cache_kv(cache, i, k[:, :, idx], v[:, :, idx])
    ev = _fwd(model, ids[:, L:], cache, L, len(idx)).logits[0].float()
    # 4-D additive mask: context rows are plain causal (kept K/V were computed with full context),
    # suffix rows additionally cannot see evicted context positions.
    T = ids.shape[1]
    allowed = torch.ones(T, T, dtype=torch.bool, device=device).tril()
    allowed[L:, :L] &= keep.to(device)[None, :]
    dt = next(model.parameters()).dtype
    mask4 = torch.zeros(1, 1, T, T, dtype=dt, device=device).masked_fill(~allowed, torch.finfo(dt).min)
    full = model(input_ids=ids, attention_mask=mask4,
                 position_ids=torch.arange(T, device=device)[None]).logits[0, L:].float()
    return {"id": case["id"], "kept": int(keep.sum()), "L": L, "max_abs_diff": (ev - full).abs().max().item(),
            "argmax_agree": float((ev.argmax(-1) == full.argmax(-1)).float().mean())}


def cmd_eviction_check(args):
    model, tok = load(args)
    rows = [eviction_equivalence(model, tok, c, device=args.device) for c in cases(args)[: args.n_validate]]
    for r in rows:
        print(r)
    write_jsonl(args.out / "c1_eviction_equivalence.jsonl", rows)


def cmd_run(args):
    model, tok = load(args)
    path = args.out / "cases.jsonl"
    done = {r["id"] for r in read_jsonl(path)} if path.exists() and not args.force else set()
    rows = read_jsonl(path) if done else []
    write_json(args.out / "run_env.json", {**env_info(), "model": TARGET, "methods": args.methods,
                                           "max_new_tokens": args.max_new, "revision": getattr(model, "pa4_revision", None)})
    for c in cases(args):
        if c["id"] in done:
            continue
        t0 = time.perf_counter()
        rs = run_case(model, tok, c, methods=args.methods, max_new=args.max_new, device=args.device)
        rows.extend(rs)
        write_jsonl(path, rows)
        print(c["id"], f"L={rs[0]['L_context']}", " ".join(f"{r['method']}={r['exact_match']}" for r in rs),
              f"({time.perf_counter() - t0:.1f}s)", flush=True)


@torch.no_grad()
def cmd_examples(args):
    """Aligned generations for a fixed, pre-declared prompt set (2 distractors, case 00, every
    length x evidence position): generations, evidence spans and FP16 selection masks."""
    model, tok = load(args)
    cs = cases(args)
    pick = [c for c in cs if c["distractors"] == 2 and c["id"].endswith("-00")] if not args.smoke else cs
    rows = []
    for c in pick:
        rows += run_case(model, tok, c, methods=args.methods, max_new=args.max_new, device=args.device, detail=True)
        print(c["id"], " ".join(f"{r['method']}={r['generation']!r}" for r in rows[-len(args.methods):]), flush=True)
    write_jsonl(args.out / "c_examples.jsonl", rows)


@torch.no_grad()
def cmd_bench(args):
    """C5: packed INT4 (channel-K / token-V) encode and decode cost, and one decode step that first
    unpacks the whole cache vs. an FP16 decode step on the same shapes. Random cache contents."""
    from transformers import DynamicCache
    model, _ = load(args)
    cfg = model.config
    nl, nkv = cfg.num_hidden_layers, cfg.num_key_value_heads
    d = cfg.hidden_size // cfg.num_attention_heads
    dev = args.device
    lengths = (2048, 4096) if not args.smoke else (128,)
    rows = []

    def timed(fn):
        for _ in range(args.warmup):
            fn()
        ts = []
        for _ in range(args.reps):
            if dev == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            if dev == "cuda":
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
        return summarize_times(ts)

    for B in (1, 8):
        for L in lengths:
            g = torch.Generator(device="cpu").manual_seed(6304)
            kv = [(torch.randn(B, nkv, L, d, generator=g).half().to(dev),
                   torch.randn(B, nkv, L, d, generator=g).half().to(dev)) for _ in range(nl)]
            Lq = (L // GROUP) * GROUP
            packed = {}

            def encode():
                packed["p"] = [(pack_tokens(k[:, :, :Lq], 4, "channel"), pack_tokens(v[:, :, :Lq], 4, "token"))
                               for k, v in kv]

            def decode_only():
                return [(unpack_tokens(pk), unpack_tokens(pv)) for pk, pv in packed["p"]]

            def fp16_cache():
                c = DynamicCache()
                for i, (k, v) in enumerate(kv):
                    c.update(k, v, i)
                return c

            x = torch.zeros(B, 1, dtype=torch.long, device=dev)

            def step_fp16():
                c = fp16_cache()
                _fwd(model, x, c, L, L)

            def step_unpack():
                c = DynamicCache()
                for i, (k, v) in enumerate(decode_only()):
                    c.update(k, v, i)
                _fwd(model, x, c, L, L)

            r = {"B": B, "L": L, "reps": args.reps, "warmup": args.warmup}
            try:
                r["encode"] = timed(encode)
                r["decode_unpack_dequant"] = timed(decode_only)
                r["serialized_bytes"] = sum(pk["bytes"] + pv["bytes"] for pk, pv in packed["p"])
                r["formula_bytes"] = B * manual_bytes(L, nl, nkv, d, 4)
                r["fp16_bytes"] = B * manual_bytes(L, nl, nkv, d, 16)
                r["decode_step_fp16_cache_build_plus_step"] = timed(step_fp16)
                r["decode_step_with_unpack"] = timed(step_unpack)
                if dev == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                    step_unpack()
                    r["peak_allocated_MiB_unpack_step"] = torch.cuda.max_memory_allocated() / 2**20
                r["status"] = "ok"
            except torch.cuda.OutOfMemoryError as e:
                r["status"], r["error"] = "oom", str(e)[:200]
            rows.append(r)
            print({k: (v["median"] if isinstance(v, dict) and "median" in v else v) for k, v in r.items()}, flush=True)
            del kv, packed
            if dev == "cuda":
                torch.cuda.empty_cache()
    write_jsonl(args.out / "c5_pack_bench.jsonl", rows)


def cmd_compare(args):
    rows = read_jsonl(args.out / "cases.jsonl")
    by = defaultdict(dict)
    for r in rows:
        by[r["id"]][r["method"]] = r
    ids = sorted(by)
    methods = [m for m in METHODS if all(m in by[i] for i in ids)]
    ref_ok = {i: by[i]["fp16"]["exact_match"] for i in ids} if "fp16" in methods else {}

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else None

    table = []
    for m in methods:
        rs = [by[i][m] for i in ids]
        row = {"method": m, "n": len(rs), "exact_match": mean([r["exact_match"] for r in rs]),
               "exact_match_given_ref_correct": mean([r["exact_match"] for r in rs if ref_ok.get(r["id"])]),
               "answer_nll": mean([r["answer_nll"] for r in rs]),
               "kl_first_token": mean([r.get("kl_first_token") for r in rs]),
               "kl_teacher_forced_mean": mean([r.get("kl_teacher_forced_mean") for r in rs]),
               "evidence_retained": mean([r["evidence_retained"]["mean_over_layer_heads"] if r["evidence_retained"] else None for r in rs]),
               "fraction_of_fp16_bytes": mean([r["fraction_of_fp16"] for r in rs]),
               "bytes_le_budget": all(r["context_bytes"]["total"] <= r["budget_bytes"] or r["method"] == "fp16" for r in rs),
               "compress_ms": mean([r["time_ms"]["compress"] for r in rs]),
               "suffix_prefill_ms": mean([r["time_ms"]["suffix_prefill"] for r in rs]),
               "decode_ms_per_token": mean([r["time_ms"]["decode_per_token"] for r in rs]),
               "scoring_ms": mean([r["time_ms"]["scoring_shared"] for r in rs]),
               "peak_allocated_MiB": mean([r["peak_allocated_MiB"] for r in rs])}
        for fac in ("target_tokens", "position", "distractors"):
            for lv in sorted({r[fac] for r in rs}, key=str):
                sub = [r for r in rs if r[fac] == lv]
                row[f"em_{fac}={lv}"] = mean([r["exact_match"] for r in sub])
                row[f"nll_{fac}={lv}"] = mean([r["answer_nll"] for r in sub])
        table.append(row)
    pairs = [("fp16", m) for m in methods if m != "fp16"] + [
        ("evict_recent", "evict_qaware"), ("int4_token", "int4_kchan"), ("evict_qaware", "hybrid"),
        ("int4_kchan", "hybrid"), ("int4_kchan", "evict_qaware")]
    boots = []
    for a, b in pairs:
        if a in methods and b in methods:
            boots.append({"a": a, "b": b, "exact_match": paired_bootstrap_mean(
                [by[i][a]["exact_match"] for i in ids], [by[i][b]["exact_match"] for i in ids], args.n_boot),
                "answer_nll": paired_bootstrap_mean([by[i][a]["answer_nll"] for i in ids],
                                                    [by[i][b]["answer_nll"] for i in ids], args.n_boot, scale=1.0)})
    write_json(args.out / "summary.json", {"table": table, "paired_bootstrap_over_prompts": boots,
                                           "n_prompts": len(ids)})
    import csv
    with open(args.out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    for r in table:
        print(f"{r['method']:13s} EM={r['exact_match']:.3f} NLL={r['answer_nll']:.3f} "
              f"bytes/FP16={r['fraction_of_fp16_bytes']:.3f}")
    for b in boots:
        print(f"{b['b']} - {b['a']}: dEM={b['exact_match']['diff']:+.1f} pts {b['exact_match']['ci95']}")


COMMANDS = {"validate": cmd_validate, "eviction-check": cmd_eviction_check, "run": cmd_run, "examples": cmd_examples,
            "bench": cmd_bench, "compare": cmd_compare}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=list(COMMANDS))
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    p.add_argument("--max-new", type=int, default=16)
    p.add_argument("--n-validate", type=int, default=6)
    p.add_argument("--limit", type=int)
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--n-boot", type=int, default=10_000)
    p.add_argument("--force", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path, default=Path("results/task2c"))
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.methods[0] != "fp16" and args.command == "run":
        p.error("fp16 must run first (it is the KL reference)")
    if args.smoke:
        args.n_boot, args.reps, args.warmup = 200, 2, 1
    COMMANDS[args.command](args)


if __name__ == "__main__":
    main()
