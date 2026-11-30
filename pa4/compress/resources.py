"""Storage accounting and measured latency / memory (Task 1 shared resources).

Storage formats (labelled explicitly; nothing here is a hardware-accelerated sparse/low-bit model):
  * dense FP16           : 2 bytes per stored parameter (tied embedding counted once)
  * specified sparse-16  : per eligible matrix ceil(numel/8) mask bytes + 2 bytes per nonzero,
                           plus FP16 for all non-eligible parameters
  * packed group-INT     : per eligible matrix out * ceil(in/128) * (16*b + 3) bytes (see quant.py),
                           plus FP16 for all non-eligible parameters
All compressed models are *executed* as dense FP16 (zeros / dequantized weights), so their measured
latency and memory equal the dense FP16 baseline unless a dedicated kernel is used.
"""
from __future__ import annotations

import math
import time

import torch

from ..common import summarize_times, sync
from .model import eligible_linears, param_accounting
from .quant import packed_matrix_bytes


def fp16_dense_bytes(model) -> int:
    return 2 * param_accounting(model)["total_params"]


def other_fp16_bytes(model) -> int:
    return 2 * param_accounting(model)["other_params"]


def sparse16_bytes(model) -> dict:
    mask = nz = 0
    elig = 0
    for e in eligible_linears(model):
        w = e.module.weight
        elig += w.numel()
        mask += math.ceil(w.numel() / 8)
        nz += int((w != 0).sum())
    other = other_fp16_bytes(model)
    return {"format": "sparse16 (1 mask bit/eligible weight + FP16 nonzeros, byte-aligned per matrix)",
            "mask_bytes": mask, "nonzero_value_bytes": 2 * nz, "other_fp16_bytes": other,
            "total_bytes": mask + 2 * nz + other, "eligible_nonzeros": nz, "eligible_params": elig,
            "achieved_sparsity": 1 - nz / elig, "dense_fp16_bytes": fp16_dense_bytes(model)}


def quant_bytes(model, bits_map: dict[int, dict[str, int]]) -> dict:
    payload = 0
    hist = {}
    for e in eligible_linears(model):
        b = bits_map[e.layer][e.name]
        payload += packed_matrix_bytes(*e.module.weight.shape, b)
        hist[b] = hist.get(b, 0) + e.module.weight.numel()
    other = other_fp16_bytes(model)
    elig = sum(hist.values())
    return {"format": "group-128 asymmetric, packed b-bit payload + FP16 scale + uint8 zero per group",
            "eligible_packed_bytes": payload, "other_fp16_bytes": other, "total_bytes": payload + other,
            "nominal_bits_per_eligible_weight": sum(b * n for b, n in hist.items()) / elig,
            "effective_bits_per_eligible_weight": 8 * payload / elig,
            "params_by_bits": {str(k): v for k, v in sorted(hist.items())},
            "dense_fp16_bytes": fp16_dense_bytes(model)}


@torch.no_grad()
def latency_memory(model, prefill_lengths=(512, 2048), decode_tokens=64, decode_prompt=512, reps=5, warmup=2,
                   seed=6304, device="cuda") -> dict:
    """Prefill latency (batch 1) and greedy decode of 64 new tokens with a KV cache.
    Prompts are fixed pseudo-random token IDs; CUDA-synchronized; >= 5 timed reps after warmup."""
    from transformers import DynamicCache
    g = torch.Generator().manual_seed(seed)
    vocab = model.config.vocab_size
    out = {"reps": reps, "warmup": warmup, "unit": "ms", "executed_as": "dense FP16 (torch SDPA)"}

    def timed(fn):
        ts = []
        for k in range(warmup + reps):
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            sync(device)
            s = time.perf_counter()
            fn()
            sync(device)
            if k >= warmup:
                ts.append((time.perf_counter() - s) * 1e3)
        mem = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None
        return summarize_times(ts), mem

    for L in prefill_lengths:
        ids = torch.randint(0, vocab, (1, L), generator=g).to(device)
        t, mem = timed(lambda: model(input_ids=ids, use_cache=True))
        out[f"prefill_{L}"] = {**t, "peak_allocated_MiB": mem}

    ids = torch.randint(0, vocab, (1, decode_prompt), generator=g).to(device)

    def decode():
        cache = DynamicCache()
        o = model(input_ids=ids, past_key_values=cache, use_cache=True)
        nxt = o.logits[:, -1:].argmax(-1)
        sync(device)
        t0 = time.perf_counter()
        for _ in range(decode_tokens):
            o = model(input_ids=nxt, past_key_values=cache, use_cache=True)
            nxt = o.logits[:, -1:].argmax(-1)
        sync(device)
        decode.last = (time.perf_counter() - t0) * 1e3

    times = []
    for k in range(warmup + reps):
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        decode()
        if k >= warmup:
            times.append(decode.last)
    out[f"decode_{decode_tokens}_after_{decode_prompt}"] = {
        **summarize_times(times), "per_token_ms": sum(times) / len(times) / decode_tokens,
        "peak_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None,
        "note": "decode loop only; prefill excluded"}
    return out
