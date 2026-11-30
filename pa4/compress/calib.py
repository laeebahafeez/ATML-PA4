"""Sequential block-by-block calibration (shared by Wanda, AWQ and the error diagnostics).

For block i the calibration hidden states (outputs of the *already modified* blocks < i) are fed
through block i with forward-pre-hooks that accumulate, per projection-input group:
    gram   = X^T X  (fp32, d_in x d_in)          -> exact output error tr(dW G dW^T), Wanda norms
    abs_sum = sum |x| per channel                 -> AWQ activation statistic
    n       = number of tokens
A callback may modify block i (prune / scale / quantize); block i's outputs are then recomputed
with the modified weights and become the inputs of block i+1 (as in the Wanda and AWQ code).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .model import layers, proj

GROUPS = {"attn_in": ("q_proj", "k_proj", "v_proj"), "o_in": ("o_proj",),
          "mlp_in": ("gate_proj", "up_proj"), "down_in": ("down_proj",)}
GROUP_OF = {p: g for g, ps in GROUPS.items() for p in ps}


@dataclass
class Stats:
    gram: torch.Tensor | None = None
    abs_sum: torch.Tensor | None = None
    n: int = 0
    extra: dict = field(default_factory=dict)

    def add(self, x: torch.Tensor, want_gram: bool):
        x = x.reshape(-1, x.shape[-1]).float()
        if self.abs_sum is None:
            self.abs_sum = torch.zeros(x.shape[-1], device=x.device)
            if want_gram:
                self.gram = torch.zeros(x.shape[-1], x.shape[-1], device=x.device)
        self.abs_sum += x.abs().sum(0)
        if want_gram:
            self.gram.addmm_(x.T, x)
        self.n += x.shape[0]

    @property
    def mean_abs(self):
        return self.abs_sum / self.n

    @property
    def col_norm(self):  # ||X_j||_2 over all calibration tokens (Wanda)
        return self.gram.diagonal().clamp_min(0).sqrt()


def _call_layer(layer, h, pe):
    out = layer(h, attention_mask=None, position_embeddings=pe, use_cache=False)
    return out[0] if isinstance(out, tuple) else out


@torch.no_grad()
def embed(model, ids: torch.Tensor, mb: int, device) -> torch.Tensor:
    return torch.cat([model.model.embed_tokens(ids[s:s + mb].to(device)) for s in range(0, len(ids), mb)])


def rotary(model, h):
    pos = torch.arange(h.shape[1], device=h.device)[None]
    return model.model.rotary_emb(h[:1], pos)


@torch.no_grad()
def layer_stats(layer, h, pe, mb: int, want_gram: bool = True) -> dict[str, Stats]:
    stats = {g: Stats() for g in GROUPS}
    hooks = [proj(layer, ps[0]).register_forward_pre_hook(
        (lambda g: lambda m, a: stats[g].add(a[0], want_gram))(g)) for g, ps in GROUPS.items()]
    try:
        for s in range(0, h.shape[0], mb):
            _call_layer(layer, h[s:s + mb], pe)
    finally:
        for hk in hooks:
            hk.remove()
    return stats


@torch.no_grad()
def layer_outputs(layer, h, pe, mb: int) -> torch.Tensor:
    return torch.cat([_call_layer(layer, h[s:s + mb], pe) for s in range(0, h.shape[0], mb)])


@torch.no_grad()
def sequential(model, calib_ids: torch.Tensor, callback, mb: int = 8, want_gram: bool = True, device="cuda"):
    """callback(i, layer, stats) is called once per block before its outputs are recomputed."""
    t0 = time.perf_counter()
    h = embed(model, calib_ids, mb, device)
    pe = rotary(model, h)
    results = []
    for i, layer in enumerate(layers(model)):
        st = layer_stats(layer, h, pe, mb, want_gram)
        results.append(callback(i, layer, st))
        del st
        h = layer_outputs(layer, h, pe, mb)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return results, time.perf_counter() - t0


def output_error(w_ref: torch.Tensor, w_new: torch.Tensor, gram: torch.Tensor) -> dict:
    """Exact squared output error over calibration tokens, ||(W' - W) X||_F^2 = tr(dW G dW^T),
    and its value relative to ||W X||_F^2."""
    w_ref, w_new = w_ref.float(), w_new.float()
    d = w_new - w_ref
    err = (d @ gram * d).sum().item()
    ref = (w_ref @ gram * w_ref).sum().item()
    return {"sq_err": err, "rel_err": err / max(ref, 1e-30)}


@torch.no_grad()
def mean_nll(model, ids: torch.Tensor, mb: int = 4, device="cuda") -> float:
    """Mean next-token NLL over all targets of fixed-length sequences (probe objective)."""
    tot, n = 0.0, 0
    for s in range(0, len(ids), mb):
        x = ids[s:s + mb].to(device)
        lg = model(input_ids=x).logits[:, :-1].float()
        tot += F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction="sum").item()
        n += x[:, 1:].numel()
    return tot / n
