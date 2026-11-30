"""Task 3 prompts, chat formatting, answer extraction and prefix banks."""
from __future__ import annotations

import random
import re

from ..common import default_data_root, read_jsonl

TARGET = "Qwen/Qwen2.5-1.5B-Instruct"
DRAFT = "Qwen/Qwen2.5-0.5B-Instruct"
CAPS_TRAIN = {"math": 192, "short": 32}
CAPS_ANSWER = {"math": 512, "short": 32}
BANK_BINS = [(1, 16, 8), (17, 32, 8), (33, 64, 16), (65, 192, 16)]


def chat_ids(tok, text: str) -> list[int]:
    """Common non-thinking assistant format: one user turn + generation prompt (as the course banks)."""
    ids = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True)
    return list(ids["input_ids"] if hasattr(ids, "keys") else ids)


def eos_ids(tok) -> set[int]:
    s = {tok.eos_token_id}
    for t in ("<|im_end|>", "<|endoftext|>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i >= 0:
            s.add(i)
    return {x for x in s if x is not None}


def gsm8k_answer(ans_field: str) -> str:
    return ans_field.split("####")[-1].strip().replace(",", "")


def train_prompts(root=None) -> dict[str, list[dict]]:
    root = root or default_data_root()
    gsm = read_jsonl(root / "data" / "public_locked" / "gsm8k_train_locked.jsonl.gz")
    short = read_jsonl(root / "data" / "short_form" / "short_train.jsonl")
    math = [{"id": f"GSM8K-train-{r['order']:04d}", "domain": "math", "text": r["example"]["question"],
             "answer": gsm8k_answer(r["example"]["answer"])} for r in sorted(gsm, key=lambda r: r["order"])]
    sf = [{"id": r["id"], "domain": "short", "text": r["input"], "answer": r["answer"], "family": r["family"]}
          for r in short]
    assert len(math) == 500 and len(sf) == 300
    return {"math": math, "short": sf}


def test_prompts(root=None) -> list[dict]:
    """The 120 held-out prompts in the course bank order: 60 GSM8K test, then 60 short-form test."""
    root = root or default_data_root()
    gsm = sorted(read_jsonl(root / "data" / "public_locked" / "gsm8k_test_locked.jsonl.gz"), key=lambda r: r["order"])
    out = [{"id": f"GSM8K-{r['order']:04d}", "domain": "math", "text": r["example"]["question"],
            "answer": gsm8k_answer(r["example"]["answer"]), "workload": "math"} for r in gsm]
    for r in read_jsonl(root / "data" / "short_form" / "short_test.jsonl"):
        out.append({"id": r["id"], "domain": "short", "text": r["input"], "answer": r["answer"],
                    "family": r["family"], "workload": f"short_{r['split']}"})
    assert len(out) == 120
    return out


# ----------------------------------------------------------------------------- answers
def extract_math(text: str) -> str | None:
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text.replace("$", ""))
    if not nums:
        return None
    v = nums[-1].replace(",", "").rstrip(".")
    try:
        f = float(v)
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return None


def score_answer(prompt: dict, text: str, terminated_eos: bool) -> dict:
    if prompt["domain"] == "math":
        pred = extract_math(text)
        gold = str(int(float(prompt["answer"]))) if re.fullmatch(r"-?\d+(\.\d+)?", prompt["answer"]) else prompt["answer"]
        return {"pred": pred, "correct": int(pred == gold), "extractable": pred is not None,
                "truncated": not terminated_eos}
    norm = text.strip().strip(".\"'` ").strip()
    gold = prompt["answer"]
    words = re.findall(r"[A-Za-z0-9]+", text)
    return {"pred": norm, "correct": int(any(w.lower() == gold.lower() for w in words)),
            "format_compliant": int(norm.lower() == gold.lower()), "extractable": bool(words),
            "truncated": not terminated_eos}


# ----------------------------------------------------------------------------- banks
def sample_positions(seq_len: int, pid: str, which: str) -> list[int]:
    """Exactly the course rule (setup_data.prefix_banks): stratified response positions."""
    rng = random.Random(f"PA4-banks-v1:6304:{pid}:{which}")
    pos = []
    for lo, hi, n in BANK_BINS:
        cand = list(range(lo, min(hi, seq_len) + 1))
        pos.extend(sorted(rng.sample(cand, min(n, len(cand)))))
    return pos


def bank_rows(pid, domain, prompt_text, seq, which, seed) -> list[dict]:
    return [{"prompt_id": pid, "domain": domain, "bank": which, "position": p, "prompt": prompt_text,
             "response_prefix_token_ids": seq[:p - 1], "source_length": len(seq), "source_generation_seed": seed}
            for p in sample_positions(len(seq), pid, which)]


def bank_seed(j: int, which: str) -> int:
    """Course seeds: 6304 + 10007 j (+123 for the original draft). Our extra banks use other offsets."""
    off = {"teacher": 0, "original_draft": 123, "exact_spec_original_gamma4": 0}.get(which, 777)
    return 6304 + 10007 * j + off


def load_course_banks(root=None) -> list[dict]:
    root = root or default_data_root()
    return read_jsonl(root / "data" / "prefix_banks" / "prefix_banks_locked.jsonl.gz")
