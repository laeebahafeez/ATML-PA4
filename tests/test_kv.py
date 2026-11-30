"""Task 2C checks on a tiny random Qwen2 (GQA, d_head=64) (python -m pytest tests -q)."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("transformers")
from pa4.kv import policies, quant  # noqa: E402
from pa4.kv.run import build_prompt, extract_code, run_case  # noqa: E402
import task2c  # noqa: E402


@pytest.mark.parametrize("layout", ["token", "channel"])
@pytest.mark.parametrize("bits", [2, 4])
def test_pack_roundtrip_matches_fake_quant_and_formula(layout, bits):
    x = torch.randn(1, 2, 192, 128).half()
    p = quant.pack_tokens(x, bits, layout)
    torch.testing.assert_close(quant.unpack_tokens(p), quant.fake_quant_tokens(x, bits, layout), rtol=0, atol=1e-3)
    assert p["bytes"] == 2 * quant.stream_bytes(192, 128, bits)


def test_manual_budget_formula():
    L, nl, nkv, d = 2100, 28, 2, 128
    per_stream = quant.stream_bytes(L, d, 4)
    assert quant.manual_bytes(L, nl, nkv, d, 4) == 2 * nl * nkv * per_stream
    assert quant.manual_bytes(L, nl, nkv, d, 16) == 4 * nl * nkv * d * L


def test_budget_capacities():
    L, nl, nkv, d = 2100, 28, 2, 128
    B = quant.manual_bytes(L, nl, nkv, d, 4)
    n = policies.eviction_capacity(L, nl, nkv, d, B, per_pos_index=True)
    assert nl * nkv * n * (4 * d + 2) <= B < nl * nkv * (n + 1) * (4 * d + 2)
    n_sel, n_fp, n_low = policies.hybrid_split(L, nl, nkv, d, B)
    assert n_low % 64 == 0 and n_fp + n_low == L and n_fp >= 72


def test_extractor():
    assert extract_code("The code is 26836.") == "26836"
    assert extract_code("123456 then 54321") == "54321"
    assert extract_code("none") is None


def test_eviction_matches_masked_full_forward():
    model, tok = task2c.smoke_model("cpu")
    for c in task2c.smoke_cases():
        r = task2c.eviction_equivalence(model.float(), tok, c, device="cpu")
        assert r["max_abs_diff"] < 1e-4, r


def test_run_case_all_methods_respect_budget():
    model, tok = task2c.smoke_model("cpu")
    case = task2c.smoke_cases()[1]
    P = build_prompt(tok, case)
    rows = run_case(model.float(), tok, case, max_new=4, device="cpu")
    by = {r["method"]: r for r in rows}
    assert set(by) == set(policies.METHODS)
    for m, r in by.items():
        if m != "fp16":
            assert r["context_bytes"]["total"] <= r["budget_bytes"], (m, r["context_bytes"])
    assert by["int4_kchan"]["context_bytes"]["total"] == by["int4_kchan"]["budget_bytes"]
    assert by["fp16"]["kl_first_token"] == pytest.approx(0, abs=1e-6)
    assert by["evict_recent"]["L_context"] == P["L"]
    assert all(0 <= by[m]["evidence_retained"]["mean_over_layer_heads"] <= 1 for m in ("evict_recent", "evict_qaware", "hybrid"))


def test_tail_quantizer_quantizes_completed_groups_only():
    from transformers import DynamicCache
    c = DynamicCache()
    k = torch.randn(1, 2, 130, 64)
    c.update(k.clone(), k.clone(), 0)
    comp = policies.Compressed("int4_kchan", 100, 0, quant_layouts=("channel", "token", 4))
    tq = policies.TailQuantizer(comp, 100)       # complete groups end at 64; next group 64..127
    tq(c)
    got = c.layers[0].keys
    assert torch.equal(got[:, :, 128:], k[:, :, 128:])          # incomplete tail untouched
    assert not torch.equal(got[:, :, 64:128], k[:, :, 64:128])   # newly completed group quantized
    assert torch.equal(got[:, :, :64], k[:, :, :64])             # earlier block was quantized at compress time, not here
