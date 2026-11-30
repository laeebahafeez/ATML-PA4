"""Shared utilities: seeding, environment capture, timing and result IO."""
from __future__ import annotations

import gzip
import json
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Callable, Iterable

import torch

SEED = 6304
REPO_ROOT = Path(__file__).resolve().parents[1]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def default_data_root() -> Path:
    """Course data repo: $PA4_DATA, else a sibling checkout named atml-pa4-datasets."""
    env = os.environ.get("PA4_DATA")
    if env:
        return Path(env).resolve()
    return (REPO_ROOT.parent / "atml-pa4-datasets").resolve()


def env_info() -> dict:
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(gpu=p.name, gpu_mem_gb=round(p.total_memory / 2**30, 2),
                    compute_capability=f"{p.major}.{p.minor}")
    try:
        import transformers
        info["transformers"] = transformers.__version__
    except ImportError:
        pass
    return info


def write_json(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str), encoding="utf-8")


def write_jsonl(path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, default=str) + "\n")


def read_jsonl(path) -> list[dict]:
    path = Path(path)
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sync(device) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def time_fn(fn: Callable[[], object], reps: int = 10, warmup: int = 3, device="cuda") -> list[float]:
    """Return per-repetition wall times in milliseconds, CUDA-synchronized around each call."""
    for _ in range(warmup):
        fn()
    sync(device)
    times = []
    for _ in range(reps):
        sync(device)
        t0 = time.perf_counter()
        fn()
        sync(device)
        times.append((time.perf_counter() - t0) * 1e3)
    return times


def summarize_times(ts: list[float]) -> dict:
    s = sorted(ts)
    n = len(s)
    mean = sum(s) / n
    std = (sum((x - mean) ** 2 for x in s) / max(n - 1, 1)) ** 0.5
    return {"unit": "ms", "n": n, "mean": mean, "std": std, "median": s[n // 2], "min": s[0], "max": s[-1]}


def is_oom(e: BaseException) -> bool:
    return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in str(e).lower()
