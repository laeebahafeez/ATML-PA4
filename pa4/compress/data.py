"""Locked Task 1 data: C4 calibration/development, scored perplexity windows, HellaSwag."""
from __future__ import annotations

import re
from pathlib import Path

import torch

from ..common import default_data_root, read_jsonl


def locked_dir(data_root: Path | None = None) -> Path:
    d = (data_root or default_data_root()) / "data" / "public_locked"
    if not d.exists():
        raise FileNotFoundError(f"{d} missing: run `python scripts/setup_data.py --public` in the data repo")
    return d


def c4_sequences(split: str, data_root=None) -> tuple[torch.Tensor, list[int]]:
    """split in {'calibration', 'development'} -> LongTensor [N, 512] and source row IDs."""
    rows = read_jsonl(locked_dir(data_root) / f"c4_{split}_locked.jsonl.gz")
    assert all(len(r["token_ids"]) == 512 for r in rows)
    return torch.tensor([r["token_ids"] for r in rows]), [r["source_row"] for r in rows]


def ppl_windows(suite: str, data_root=None) -> list[dict]:
    """suite in {'wikitext2', 'c4'}; each window scores token_ids[a:b] given the preceding tokens."""
    name = {"wikitext2": "wikitext2_test_windows", "c4": "c4_validation_windows"}[suite]
    rows = read_jsonl(locked_dir(data_root) / f"{name}_locked.jsonl.gz")
    assert sum(r["scored_tokens"] for r in rows) == 50_000
    return rows


def dev_windows(data_root=None) -> list[dict]:
    """32 development C4 sequences as scoring windows (all 511 next-token targets)."""
    ids, rows = c4_sequences("development", data_root)
    return [{"source": "c4_development", "source_row": r, "token_ids": x.tolist(),
             "score_target_offsets": [1, 512], "scored_tokens": 511} for x, r in zip(ids, rows)]


# ---------------------------------------------------------------------------------- HellaSwag
def _hs_preprocess(text: str) -> str:
    """lm-evaluation-harness hellaswag preprocessing."""
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def hellaswag(data_root=None, limit: int | None = None) -> list[dict]:
    """lm-eval 'hellaswag' task format: query = activity_label: ctx_a + ' ' + ctx_b.capitalize();
    choices = ' ' + ending. First 512 IDs (by `order`) are the diagnostic subset."""
    rows = sorted(read_jsonl(locked_dir(data_root) / "hellaswag_val_locked.jsonl.gz"), key=lambda r: r["order"])
    out = []
    for r in rows[:limit]:
        ex = r["example"]
        ctx = ex["ctx_a"] + " " + ex["ctx_b"].capitalize()
        out.append({"order": r["order"], "source_row_index": r["source_row_index"],
                    "query": _hs_preprocess(ex["activity_label"] + ": " + ctx),
                    "choices": [" " + _hs_preprocess(e) for e in ex["endings"]],
                    "label": int(ex["label"])})
    return out
