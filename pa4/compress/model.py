"""Model loading, eligible-projection enumeration and parameter accounting (Task 1)."""
from __future__ import annotations

import json
from dataclasses import dataclass

import torch
import torch.nn as nn

from ..common import default_data_root

BASE_MODEL = "Qwen/Qwen2.5-1.5B"
ATTN_PROJ = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_PROJ = ("gate_proj", "up_proj", "down_proj")
ELIGIBLE = ATTN_PROJ + MLP_PROJ


def locked_revision(key: str = "model_base") -> str | None:
    """Commit hash recorded by the data repo's setup_data.py (None if not prepared yet)."""
    lock = default_data_root() / "data" / "local_source_revisions.json"
    if not lock.exists():
        return None
    return json.loads(lock.read_text())["revisions"].get(key)


def load_model(name: str = BASE_MODEL, revision: str | None = "locked", device="cuda", dtype=torch.float16):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if revision == "locked":
        revision = locked_revision("model_base") if name == BASE_MODEL else None
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, torch_dtype=dtype,
                                                 attn_implementation="sdpa").to(device).eval()
    model.config.use_cache = False
    model.pa4_revision = revision
    return model, tok


def layers(model):
    return model.model.layers


def proj(layer, name: str) -> nn.Linear:
    return getattr(layer.self_attn if name in ATTN_PROJ else layer.mlp, name)


@dataclass
class Eligible:
    layer: int
    name: str
    module: nn.Linear

    @property
    def key(self):
        return f"{self.layer}.{self.name}"


def eligible_linears(model) -> list[Eligible]:
    return [Eligible(i, n, proj(l, n)) for i, l in enumerate(layers(model)) for n in ELIGIBLE]


def param_accounting(model) -> dict:
    """Count parameters once per storage (tied embedding/LM head counted once)."""
    elig_ids = {id(e.module.weight) for e in eligible_linears(model)}
    seen, eligible, other, other_names = set(), 0, 0, {}
    for n, p in model.named_parameters(remove_duplicate=False):
        key = p.data_ptr()
        if key in seen:
            continue
        seen.add(key)
        if id(p) in elig_ids:
            eligible += p.numel()
        else:
            other += p.numel()
            cat = n.split(".")[-2] if "layers" in n else n
            other_names[cat] = other_names.get(cat, 0) + p.numel()
    tied = model.get_input_embeddings().weight.data_ptr() == model.get_output_embeddings().weight.data_ptr()
    return {"eligible_params": eligible, "other_params": other, "total_params": eligible + other,
            "tied_embeddings": tied, "other_breakdown": other_names}


def check_enumeration(model) -> dict:
    """Sanity checks for Step 1: 7 projections per block, shapes, nothing else counted as eligible."""
    el = eligible_linears(model)
    cfg = model.config
    assert len(el) == 7 * cfg.num_hidden_layers
    hd = cfg.hidden_size // cfg.num_attention_heads
    expect = {"q_proj": (cfg.num_attention_heads * hd, cfg.hidden_size),
              "k_proj": (cfg.num_key_value_heads * hd, cfg.hidden_size),
              "v_proj": (cfg.num_key_value_heads * hd, cfg.hidden_size),
              "o_proj": (cfg.hidden_size, cfg.num_attention_heads * hd),
              "gate_proj": (cfg.intermediate_size, cfg.hidden_size),
              "up_proj": (cfg.intermediate_size, cfg.hidden_size),
              "down_proj": (cfg.hidden_size, cfg.intermediate_size)}
    for e in el:
        assert tuple(e.module.weight.shape) == expect[e.name], (e.key, e.module.weight.shape)
    acc = param_accounting(model)
    assert acc["eligible_params"] == sum(e.module.weight.numel() for e in el)
    return {"n_eligible_matrices": len(el), "shapes": {k: list(v) for k, v in expect.items()}, **acc}


def snapshot(model) -> dict:
    """CPU copy of all eligible weights plus norms (to restore after a probe)."""
    out = {}
    for i, l in enumerate(layers(model)):
        for n in ELIGIBLE:
            m = proj(l, n)
            out[f"{i}.{n}.w"] = m.weight.detach().cpu().clone()
            if m.bias is not None:
                out[f"{i}.{n}.b"] = m.bias.detach().cpu().clone()
        out[f"{i}.ln1"] = l.input_layernorm.weight.detach().cpu().clone()
        out[f"{i}.ln2"] = l.post_attention_layernorm.weight.detach().cpu().clone()
    return out


@torch.no_grad()
def restore_layer(model, snap: dict, i: int) -> None:
    l = layers(model)[i]
    for n in ELIGIBLE:
        m = proj(l, n)
        m.weight.copy_(snap[f"{i}.{n}.w"])
        if m.bias is not None:
            m.bias.copy_(snap[f"{i}.{n}.b"])
    l.input_layernorm.weight.copy_(snap[f"{i}.ln1"])
    l.post_attention_layernorm.weight.copy_(snap[f"{i}.ln2"])
