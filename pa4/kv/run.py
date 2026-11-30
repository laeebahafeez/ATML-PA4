"""Per-prompt Task 2C pipeline (Qwen2.5-1.5B-Instruct, FP16, greedy).

For one retrieval case:
 1. Chat-template the user text once; split tokens at 'QUESTION_BEGIN' into the pre-question context
    (L tokens) and the question suffix (question + assistant prefix). Gold evidence characters are
    mapped to token positions for evaluation only.
 2. Prefill the context once into an FP16 DynamicCache (shared by every method).
 3. Question-aware scores (only for evict_qaware / hybrid): run the suffix over the full context
    cache with hooks that capture rotary-positioned query projections, compute masked FP32 softmax
    attention against the cached keys, sum over suffix positions and the query heads of each KV
    group -> score[layer][kv_head, L]. The suffix entries are then cropped away (scoring pass is
    discarded; its cost is reported as scoring time).
 4. For each method: copy the context cache, compress it, prefill the suffix on the compressed
    cache (original rotary positions L.., storage indices N..), teacher-force the gold code for the
    reference-answer NLL and logit KL from FP16, then greedy-decode up to `max_new` tokens.
"""
from __future__ import annotations

import copy
import re
import time

import torch
import torch.nn.functional as F

from .policies import METHODS, TailQuantizer, compress, evidence_retention, shape_info
from .quant import manual_bytes

QMARK = "QUESTION_BEGIN"


def build_prompt(tok, case) -> dict:
    text = tok.apply_chat_template([{"role": "user", "content": case["user_text"]}], tokenize=False,
                                   add_generation_prompt=True)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    ref_ids = tok.apply_chat_template([{"role": "user", "content": case["user_text"]}], tokenize=True,
                                      add_generation_prompt=True)
    if hasattr(ref_ids, "input_ids"):
        ref_ids = ref_ids["input_ids"]
    assert list(ids) == list(ref_ids), "offset tokenization differs from chat-template tokenization"
    u0 = text.index(case["user_text"])
    qchar = u0 + case["user_text"].index(QMARK)
    L = next(t for t, (s, e) in enumerate(offs) if e > qchar)          # first token touching the question
    ev_a, ev_b = u0 + case["evidence_char_start"], u0 + case["evidence_char_end"]
    ev = [t for t, (s, e) in enumerate(offs) if s < ev_b and e > ev_a]
    assert ev and max(ev) < L, "evidence must lie in the pre-question context"
    ans = tok(case["code"], add_special_tokens=False)["input_ids"]
    return {"ids": ids, "L": L, "suffix_len": len(ids) - L, "evidence_tokens": ev, "answer_ids": ans}


def extract_code(text: str) -> str | None:
    """Deterministic extractor: the first maximal digit run of length exactly 5, else None."""
    for m in re.finditer(r"\d+", text):
        if len(m.group()) == 5:
            return m.group()
    return None


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _fwd(model, ids, cache, pos0, store0):
    n = ids.shape[1]
    dev = ids.device
    return model(input_ids=ids, past_key_values=cache, use_cache=True,
                 position_ids=torch.arange(pos0, pos0 + n, device=dev)[None],
                 cache_position=torch.arange(store0, store0 + n, device=dev))


@torch.no_grad()
def question_scores(model, cache, suffix: torch.Tensor, L: int) -> list[torch.Tensor]:
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
    cfg = model.config
    H, Hkv = cfg.num_attention_heads, cfg.num_key_value_heads
    hd = cfg.hidden_size // H
    qs = {}

    def mk(i):
        def hook(mod, args, kwargs):
            h = kwargs.get("hidden_states", args[0] if args else None)
            cos, sin = kwargs["position_embeddings"] if "position_embeddings" in kwargs else args[1]
            q = mod.q_proj(h).view(h.shape[0], h.shape[1], H, hd).transpose(1, 2)
            qs[i] = apply_rotary_pos_emb(q, q, cos, sin)[0].float()
        return hook

    hooks = [l.self_attn.register_forward_pre_hook(mk(i), with_kwargs=True) for i, l in enumerate(model.model.layers)]
    try:
        _fwd(model, suffix, cache, L, L)
    finally:
        for h in hooks:
            h.remove()
    S = suffix.shape[1]
    allowed = torch.ones(S, L + S, dtype=torch.bool, device=suffix.device)
    allowed[:, L:] = torch.ones(S, S, dtype=torch.bool, device=suffix.device).tril()
    out = []
    for i, layer in enumerate(cache.layers):
        K = layer.keys.float().repeat_interleave(H // Hkv, dim=1)               # [1, H, L+S, d]
        a = (qs[i] @ K.transpose(-1, -2)) / hd ** 0.5
        p = torch.softmax(a.masked_fill(~allowed, float("-inf")), -1)[0, :, :, :L]   # [H, S, L]
        out.append(p.sum(1).view(Hkv, H // Hkv, L).sum(1))                       # [Hkv, L]
    cache.crop(L)
    return out


@torch.no_grad()
def run_case(model, tok, case, methods=METHODS, max_new: int = 16, device="cuda", detail: bool = False) -> list[dict]:
    from transformers import DynamicCache
    P = build_prompt(tok, case)
    ids = torch.tensor(P["ids"], device=device)[None]
    L, S = P["L"], P["suffix_len"]
    ctx, suf = ids[:, :L], ids[:, L:]
    ans = torch.tensor(P["answer_ids"], device=device)[None]
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    _sync(); t0 = time.perf_counter()
    cache0 = DynamicCache()
    model(input_ids=ctx, past_key_values=cache0, use_cache=True)
    _sync(); prefill_ms = (time.perf_counter() - t0) * 1e3
    prefill_peak = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None
    si = shape_info(cache0)

    scores, score_ms = None, None
    if any(m in ("evict_qaware", "hybrid") for m in methods):
        _sync(); t0 = time.perf_counter()
        scores = question_scores(model, cache0, suf, L)
        _sync(); score_ms = (time.perf_counter() - t0) * 1e3
        assert cache0.get_seq_length() == L

    rows, ref = [], None
    for m in methods:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        cache = copy.deepcopy(cache0)
        _sync(); t0 = time.perf_counter()
        comp = compress(cache, m, L, scores)
        _sync(); compress_ms = (time.perf_counter() - t0) * 1e3
        N = cache.get_seq_length()
        tq = TailQuantizer(comp, N)

        _sync(); t0 = time.perf_counter()
        out = _fwd(model, suf, cache, L, N)
        _sync(); suffix_ms = (time.perf_counter() - t0) * 1e3
        tq(cache)
        first = out.logits[0, -1].float()

        # teacher-forced gold answer (on a copy)
        tf_cache = copy.deepcopy(cache)
        tf = _fwd(model, ans[:, :-1], tf_cache, L + S, N + S).logits[0].float() if ans.shape[1] > 1 else None
        del tf_cache
        dists = torch.cat([first[None], tf], 0) if tf is not None else first[None]       # predicts ans[0..]
        logp = torch.log_softmax(dists, -1)
        ans_nll = -logp.gather(1, ans[0][:, None]).sum().item()

        # greedy decode
        gen = []
        nxt = first.argmax().view(1, 1)
        _sync(); t0 = time.perf_counter()
        for t in range(max_new):
            tok_id = nxt.item()
            if tok_id in eos:
                break
            gen.append(tok_id)
            if t == max_new - 1:
                break
            o = _fwd(model, nxt, cache, L + S + t, N + S + t)
            tq(cache)
            nxt = o.logits[0, -1].argmax().view(1, 1)
        _sync(); decode_ms = (time.perf_counter() - t0) * 1e3
        text = tok.decode(gen, skip_special_tokens=True)
        pred = extract_code(text)
        final_len = cache.get_seq_length()

        r = {"id": case["id"], "method": m, "target_tokens": case["target_tokens"], "position": case["position"],
             "distractors": case["distractors"], "L_context": L, "suffix_tokens": S, "prompt_tokens": L + S,
             "n_layers": si["n_layers"], "n_kv": si["n_kv"], "d_head": si["d"],
             "budget_bytes": comp.budget_bytes, "fp16_context_bytes": manual_bytes(L, si["n_layers"], si["n_kv"], si["d"], 16),
             "context_bytes": comp.bytes, "fraction_of_fp16": comp.bytes["total"] / manual_bytes(L, si["n_layers"], si["n_kv"], si["d"], 16),
             "decode_time_component_bytes": (final_len - N) * 4 * si["n_layers"] * si["n_kv"] * si["d"]
             if comp.quant_layouts is None else None,
             "n_fp16_positions": comp.n_fp16_positions, "n_low_positions": comp.n_low_positions,
             "recon": comp.recon, "evidence_retained": evidence_retention(comp.kept, P["evidence_tokens"]),
             "n_evidence_tokens": len(P["evidence_tokens"]),
             "gold": case["code"], "generation": text, "pred": pred, "exact_match": int(pred == case["code"]),
             "answer_nll": ans_nll, "answer_tokens": ans.shape[1],
             "first_token_argmax": int(first.argmax()),
             "time_ms": {"context_prefill_shared": prefill_ms, "scoring_shared": score_ms if m in ("evict_qaware", "hybrid") else None,
                         "compress": compress_ms, "suffix_prefill": suffix_ms, "decode_total": decode_ms,
                         "decode_per_token": decode_ms / max(len(gen), 1)},
             "generated_tokens": len(gen),
             "peak_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None,
             "context_prefill_peak_MiB": prefill_peak}
        if detail:  # aligned example: evidence span and the FP16 selection masks of three layers
            r["evidence_token_positions"] = P["evidence_tokens"]
            r["evidence_text"] = case.get("evidence_text")
            if comp.kept is not None:
                nl = len(comp.kept)
                r["kept_fp16_positions"] = {f"layer{l}_kvhead{h}": comp.kept[l][h].tolist()
                                            for l in (0, nl // 2, nl - 1) for h in range(comp.kept[l].shape[0])}
        if comp.quant_layouts is not None:
            from .quant import stream_bytes
            streams = 2 * si["n_layers"] * si["n_kv"]
            r["final_cache_bytes"] = streams * stream_bytes(final_len, si["d"], 4)
            r["decode_time_component_bytes"] = r["final_cache_bytes"] - comp.bytes["total"]
        if m == "fp16":
            ref = torch.log_softmax(dists, -1)
        if ref is not None:
            kl = (ref.exp() * (ref - logp)).sum(-1)                  # KL(p_fp16 || p_method) per position
            r["kl_first_token"] = kl[0].item()
            r["kl_teacher_forced_mean"] = kl.mean().item()
        rows.append(r)
        del cache
    return rows
