"""Task 3 sampler / schedule / cost-model tests (python -m pytest tests -q)."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pa4.spec import bench, distill  # noqa: E402
from pa4.spec.data import extract_math, sample_positions, score_answer  # noqa: E402
from pa4.spec.sampler import MarkovAdapter, markov_chi2, speculative_generate  # noqa: E402

T = torch.tensor([[.5, .3, .2, 0], [.2, .2, .6, 0], [.3, .4, .3, 0], [.6, .3, .1, 0]])
D = torch.tensor([[.2, .5, .3, 0], [.4, .4, .2, 0], [.1, .1, .8, 0], [.3, .3, .4, 0]])


def test_chi2_correct_vs_negative_control():
    ok = markov_chi2(T, D, 2, n=20_000, seed=1)
    bad = markov_chi2(T, D, 2, n=20_000, seed=1, residual="target")
    assert ok["p_value"] > 1e-3 and bad["p_value"] < 1e-6


def test_eos_stops_and_cap_truncates():
    # symbol 2 is EOS; it must end the output; outputs never exceed the cap
    g = torch.Generator().manual_seed(0)
    for gamma in (1, 2, 4):
        for cap in (1, 3, 5, 7):
            for _ in range(50):
                out, st = speculative_generate(MarkovAdapter(T), MarkovAdapter(D), [3], gamma, cap, {2}, g)
                assert 1 <= len(out) <= cap
                assert 2 not in out[:-1]
                assert (out[-1] == 2) == (st.termination == "eos")
                assert st.accepted <= st.examined <= st.proposed


def test_identical_draft_accepts_everything():
    g = torch.Generator().manual_seed(0)
    out, st = speculative_generate(MarkovAdapter(T), MarkovAdapter(T), [3], 4, 23, set(), g)
    assert st.accepted == st.proposed and len(out) == 23 and st.bonus == st.rounds  # last bonus cut by the cap


def test_schedule_meets_quota_exactly():
    prompts = {"math": [{"id": f"m{i}"} for i in range(5)], "short": [{"id": f"s{i}"} for i in range(3)]}
    sch = distill.Schedule(prompts, 6304, {"math": 1000, "short": 300})
    seen = []
    while not sch.done():
        c, p, _ = sch.next()
        sch.take(c, 37 if c == "math" else 4)
        seen.append(p["id"])
    assert sch.used == {"math": 1000, "short": 300}
    assert seen.count("s0") > 1          # categories are cycled after exhaustion


def test_cost_model():
    assert abs(bench.predicted_speedup(1.0, 4, 0.0, 1.0) - 5.0) < 1e-12
    a = bench.break_even_alpha(4, 0.25, 1.2)
    assert abs(1 + sum(a ** j for j in range(1, 5)) - (4 * 0.25 + 1.2)) < 1e-9
    assert bench.break_even_alpha(2, 1.0, 1.5) is None   # 1 + 2 alpha^... <= 3.5 never exceeded


def test_answer_scoring_and_positions():
    assert extract_math("so the total is $1,234.") == "1234"
    p = {"domain": "short", "answer": "May"}
    assert score_answer(p, "May.", True)["format_compliant"] == 1
    assert score_answer(p, "The month is May", True) == {**score_answer(p, "The month is May", True), "correct": 1, "format_compliant": 0}
    pos = sample_positions(100, "GSM8K-0000", "teacher")
    assert len(pos) == 8 + 8 + 16 + 16 and max(pos) <= 100
