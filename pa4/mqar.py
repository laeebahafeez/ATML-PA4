"""Task 2B: MQAR data handling and small Transformer models with swappable attention.

Task framing (manual): query-position classification. At each supervised query position the
model predicts which of the 64 value IDs (128..191) belongs to the queried key; every other
position is masked out of the loss. Chance in label space is 1/64; the random-choice baseline
over values present in the example is 1/K.
"""
from __future__ import annotations

import importlib.util
import math
from multiprocessing import Pool
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import default_data_root, read_jsonl

T = 256
VOCAB = 256
VALUE_LO, N_VALUES = 128, 64
W = 64                              # sliding-window size (positions i-63..i)
DILATION, DILATED_SPAN = 4, 64      # dilated heads: offsets {0, 4, ..., 252}
DIST_BINS = [(0, 32), (32, 64), (64, 128), (128, 256)]

# Architectures trained in B1/B2: name -> (attention, train K, train regime)
RUNS = {
    # B1 dense and local baselines
    "dense_mixed_K4": ("dense", 4, "mixed"),
    "dense_mixed_K8": ("dense", 8, "mixed"),
    "dense_mixed_K16": ("dense", 16, "mixed"),
    "dense_near_K16": ("dense", 16, "near"),
    "window_near_K4": ("window", 4, "near"),
    "window_near_K8": ("window", 8, "near"),
    "window_near_K16": ("window", 16, "near"),
    "window_mixed_K16": ("window", 16, "mixed"),
    # B2 linear and mixed local/dilated
    "linear_mixed_K4": ("linear", 4, "mixed"),
    "linear_mixed_K8": ("linear", 8, "mixed"),
    "linear_mixed_K16": ("linear", 16, "mixed"),
    "localdil_mixed_K4": ("localdil", 4, "mixed"),
    "localdil_mixed_K16": ("localdil", 16, "mixed"),
    # B3 intervention: same linear model as linear_mixed_K16, trained with a K curriculum
    "linear_curric_K16": ("linear", 16, "mixed"),
}
SEEDS = (6304, 6305, 6306)

# B3: (first update, K) phases. Fixed before any B3 result was seen, from the B2 curves: linear
# attention learned K=4 on all three seeds but K=16 on only one, so the curriculum spends equal
# thirds of the unchanged 4,500-update budget on K = 4, 8, 16 (mixed regime throughout).
CURRICULA = {"linear_curric_K16": [(0, 4), (1500, 8), (3000, 16)]}
B3_PREDICTION = ("Stated before evaluation: at least 2 of 3 seeds exceed 0.9 accuracy on the K=16 mixed test set "
                 "(baseline linear_mixed_K16: 1 of 3), with accuracy flat across source-query distance as in B2; "
                 "parameters and recurrent state are identical to the baseline.")


# ------------------------------------------------------------------------------------- data
def load_generator(data_root: Path | None = None):
    path = (data_root or default_data_root()) / "scripts" / "mqar_generator.py"
    spec = importlib.util.spec_from_file_location("mqar_generator", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def batch_from_examples(examples: list[dict]) -> dict:
    """Pack examples into tensors. labels = value index (0..63) at query positions, -100 elsewhere."""
    n = len(examples)
    tokens = torch.tensor([e["tokens"] for e in examples], dtype=torch.uint8)
    labels = torch.full((n, T), -100, dtype=torch.int16)
    dist = torch.full((n, T), -1, dtype=torch.int16)
    for i, e in enumerate(examples):
        q = torch.tensor(e["query_positions"])
        labels[i, q] = torch.tensor(e["answer_ids"], dtype=torch.int16) - VALUE_LO
        dist[i, q] = torch.tensor(e["distances"], dtype=torch.int16)
    return {"tokens": tokens, "labels": labels, "dist": dist,
            "K": torch.tensor([e["K"] for e in examples], dtype=torch.int16),
            "ids": [e["id"] for e in examples], "regime": [e["regime"] for e in examples]}


def load_frozen(split: str, data_root: Path | None = None) -> dict:
    root = data_root or default_data_root()
    rows = read_jsonl(root / "data" / "mqar" / f"mqar_{split}.jsonl.gz")
    gen = load_generator(root)
    for r in rows:
        gen.validate(r)  # invariant checks before use
    return batch_from_examples(rows)


def _make(args):
    data_root, split, k, regime, start, count = args
    gen = load_generator(Path(data_root))
    return [gen.make_example(split, k, regime, i) for i in range(start, start + count)]


def train_stream_offset(seed: int, stream: str = "shared") -> int:
    """'shared': every seed sees train indices 0..n-1 (seeds vary initialization only).
    'per-seed': each seed draws a disjoint block of the deterministic 'train' split indices."""
    return 0 if stream == "shared" else (seed - 6304) * 10_000_000


def build_train_cache(k: int, regime: str, seed: int, n: int, cache_dir: Path,
                      data_root: Path | None = None, workers: int = 4, stream: str = "shared") -> Path:
    """Generate (once) and cache n training examples for (K, regime[, seed])."""
    root = data_root or default_data_root()
    tag = "shared" if stream == "shared" else f"seed{seed}"
    out = Path(cache_dir) / f"train_K{k}_{regime}_{tag}_n{n}.pt"
    if out.exists():
        return out
    start, chunk = train_stream_offset(seed, stream), 4096
    jobs = [(str(root), "train", k, regime, start + s, min(chunk, n - s)) for s in range(0, n, chunk)]
    examples = []
    if workers > 1:
        with Pool(workers) as pool:
            for part in pool.imap(_make, jobs):
                examples += part
    else:
        for j in jobs:
            examples += _make(j)
    b = batch_from_examples(examples)
    b.update(stream={"split": "train", "K": k, "regime": regime, "start_index": start, "count": n,
                     "mode": stream})
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(b, out)
    return out


# ------------------------------------------------------------------------------------- masks
def window_mask(t: int, w: int = W, device=None) -> torch.Tensor:
    i = torch.arange(t, device=device)[:, None]
    j = torch.arange(t, device=device)[None, :]
    return (j <= i) & (j > i - w)


def dilated_mask(t: int, dilation: int = DILATION, span: int = DILATED_SPAN, device=None) -> torch.Tensor:
    i = torch.arange(t, device=device)[:, None]
    j = torch.arange(t, device=device)[None, :]
    delta = i - j
    return (delta >= 0) & (delta % dilation == 0) & (delta < dilation * span)


def head_masks(kind: str, t: int, n_heads: int, device=None) -> torch.Tensor | None:
    """[H, T, T] boolean masks (True = attend) or None for plain causal attention."""
    if kind == "dense":
        return None
    if kind == "window":
        return window_mask(t, device=device).expand(n_heads, t, t)
    if kind == "localdil":
        half = n_heads // 2
        return torch.stack([window_mask(t, device=device)] * half +
                           [dilated_mask(t, device=device)] * (n_heads - half))
    raise ValueError(kind)


def accessible_positions(kind: str, t: int = T) -> dict:
    """Theoretical per-query candidate key/value positions (summed over the sequence, per head)."""
    if kind == "dense":
        per_head = [t * (t + 1) // 2]
    elif kind == "window":
        per_head = [int(window_mask(t).sum())]
    elif kind == "localdil":
        per_head = [int(window_mask(t).sum())] * 2 + [int(dilated_mask(t).sum())] * 2
    elif kind == "linear":
        per_head = [0]  # no pairwise scores; reads a d x d state
    else:
        raise ValueError(kind)
    return {"pairs_per_head": per_head, "pairs_total_4_heads": sum(per_head) * (4 // len(per_head)),
            "mean_positions_per_query": sum(per_head) / len(per_head) / t}


def state_bytes_per_layer(kind: str, t: int, n_heads: int = 4, d_head: int = 32, bytes_per=4) -> int:
    """Persistent decode-time state needed at sequence position t (per sequence, per layer)."""
    if kind == "dense":
        kept = t
    elif kind == "window":
        kept = min(t, W)
    elif kind == "localdil":  # 2 heads keep last 64; 2 heads keep last 253 positions (every 4th used)
        return int(2 * d_head * bytes_per * (2 * min(t, W) + 2 * min(t, DILATION * (DILATED_SPAN - 1) + 1)))
    elif kind == "linear":
        return n_heads * (d_head * d_head + d_head) * bytes_per
    else:
        raise ValueError(kind)
    return 2 * n_heads * d_head * kept * bytes_per


# ------------------------------------------------------------------------------------- model
def sinusoidal(t: int, d: int) -> torch.Tensor:
    pos = torch.arange(t).float()[:, None]
    div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
    pe = torch.zeros(t, d)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


def elu1(x):
    return F.elu(x) + 1.0


def causal_linear_attention(q, k, v, eps: float = 1e-6):
    """ELU+1 causal linear attention, parallel prefix-sum form (equivalent to the recurrence)."""
    fq, fk = elu1(q), elu1(k)
    S = torch.cumsum(fk.unsqueeze(-1) * v.unsqueeze(-2), dim=2)        # [B,H,T,d,dv]
    z = torch.cumsum(fk, dim=2)                                        # [B,H,T,d]
    num = torch.einsum("bhtd,bhtde->bhte", fq, S)
    den = torch.einsum("bhtd,bhtd->bht", fq, z).unsqueeze(-1) + eps
    return num / den


def recurrent_linear_attention(q, k, v, eps: float = 1e-6):
    """Token-by-token recurrence S_t = S_{t-1} + phi(k_t) v_t^T (used to verify the parallel form)."""
    B, H, L, d = q.shape
    S = q.new_zeros(B, H, d, v.shape[-1])
    z = q.new_zeros(B, H, d)
    outs = []
    for t in range(L):
        fk, fq = elu1(k[:, :, t]), elu1(q[:, :, t])
        S = S + fk.unsqueeze(-1) * v[:, :, t].unsqueeze(-2)
        z = z + fk
        outs.append(torch.einsum("bhd,bhde->bhe", fq, S) / (torch.einsum("bhd,bhd->bh", fq, z)[..., None] + eps))
    return torch.stack(outs, dim=2)


class Attention(nn.Module):
    def __init__(self, dim: int, n_heads: int, kind: str):
        super().__init__()
        self.h, self.dh, self.kind = n_heads, dim // n_heads, kind
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, x, mask_override=None):
        B, L, D = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        if self.kind == "linear":
            y = causal_linear_attention(q, k, v)
        else:
            mask = mask_override if mask_override is not None else head_masks(self.kind, L, self.h, x.device)
            if mask is None:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(y.transpose(1, 2).reshape(B, L, D))


class Block(nn.Module):
    def __init__(self, dim, n_heads, kind, mlp_mult=4):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = Attention(dim, n_heads, kind)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_mult * dim), nn.GELU(), nn.Linear(mlp_mult * dim, dim))

    def forward(self, x, mask_override=None):
        x = x + self.attn(self.ln1(x), mask_override)
        return x + self.mlp(self.ln2(x))


class MQARModel(nn.Module):
    """2 pre-norm blocks, hidden 128, 4 heads x 32, 4x MLP, learned token + sinusoidal positions."""

    def __init__(self, kind: str, dim=128, n_heads=4, n_layers=2, vocab=VOCAB, t=T):
        super().__init__()
        self.kind = kind
        self.emb = nn.Embedding(vocab, dim)
        self.register_buffer("pe", sinusoidal(t, dim), persistent=False)
        self.blocks = nn.ModuleList(Block(dim, n_heads, kind) for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, N_VALUES)

    def forward(self, tokens, mask_override=None):
        x = self.emb(tokens) + self.pe[: tokens.shape[1]]
        for b in self.blocks:
            x = b(x, mask_override)
        return self.head(self.ln_f(x))  # [B, T, 64] value logits at every position


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def masked_loss_acc(logits, labels):
    sel = labels >= 0
    lg, lb = logits[sel], labels[sel].long()
    loss = F.cross_entropy(lg.float(), lb)
    acc = (lg.argmax(-1) == lb).float().mean()
    return loss, acc
