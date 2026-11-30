"""Minimal LoRA (Hu et al., 2022) for q/k/v/o projections, with explicit merging.

Adapter: W x + (alpha / r) * B A x, A ~ kaiming-uniform(a=sqrt(5)) (as in PEFT), B = 0, FP32 parameters;
the frozen base stays FP16. Merging computes W + (alpha/r) B A in FP32 and stores it in FP16.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16, gen: torch.Generator | None = None):
        super().__init__()
        self.base, self.r, self.scale = base, r, alpha / r
        dev = base.weight.device
        A = torch.empty(r, base.in_features)
        bound = 1 / math.sqrt(base.in_features)          # kaiming_uniform_(a=sqrt(5)) bound
        A.uniform_(-bound, bound, generator=gen)
        self.A = nn.Parameter(A.to(dev))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=dev))

    def forward(self, x):
        y = self.base(x)
        d = (x.to(self.A.dtype) @ self.A.T) @ self.B.T
        return y + (self.scale * d).to(y.dtype)


def add_lora(model, r=8, alpha=16, seed=6304, targets=TARGETS) -> list[nn.Parameter]:
    for p in model.parameters():
        p.requires_grad_(False)
    gen = torch.Generator().manual_seed(seed)
    params = []
    for layer in model.model.layers:
        for n in targets:
            lin = getattr(layer.self_attn, n)
            mod = LoRALinear(lin, r, alpha, gen)
            setattr(layer.self_attn, n, mod)
            params += [mod.A, mod.B]
    return params


def lora_state(model) -> dict[str, torch.Tensor]:
    out = {}
    for i, layer in enumerate(model.model.layers):
        for n in TARGETS:
            m = getattr(layer.self_attn, n)
            if isinstance(m, LoRALinear):
                out[f"{i}.{n}.A"], out[f"{i}.{n}.B"] = m.A.detach().cpu(), m.B.detach().cpu()
                out[f"{i}.{n}.scale"] = torch.tensor(m.scale)
    return out


@torch.no_grad()
def merge_into(model, state: dict) -> None:
    """Add (alpha/r) B A to the plain Linear weights of a fresh model (in place)."""
    for i, layer in enumerate(model.model.layers):
        for n in TARGETS:
            if f"{i}.{n}.A" not in state:
                continue
            lin = getattr(layer.self_attn, n)
            A, B, s = state[f"{i}.{n}.A"], state[f"{i}.{n}.B"], state[f"{i}.{n}.scale"].item()
            delta = (B.float() @ A.float()) * s
            lin.weight.copy_((lin.weight.float() + delta.to(lin.weight.device)).to(lin.weight.dtype))


def attach_unmerged(model, state: dict) -> None:
    """Wrap a fresh model with LoRA modules holding the given adapter weights (unmerged path)."""
    add_lora(model)
    for i, layer in enumerate(model.model.layers):
        for n in TARGETS:
            m = getattr(layer.self_attn, n)
            m.A.data.copy_(state[f"{i}.{n}.A"].to(m.A.device))
            m.B.data.copy_(state[f"{i}.{n}.B"].to(m.B.device))


def count_params(model) -> dict:
    lora = sum(p.numel() for n, p in model.named_parameters() if n.endswith(".A") or n.endswith(".B"))
    total = sum(p.numel() for p in model.parameters())
    return {"lora_params": lora, "total_params_incl_lora": total, "backbone_params": total - lora}
