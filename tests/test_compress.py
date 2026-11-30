"""Task 1 unit tests on a tiny random Qwen2 (GQA) model (python -m pytest tests -q)."""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
transformers = pytest.importorskip("transformers")
from pa4.compress import alloc, calib, model as M, prune, quant, resources  # noqa: E402
from pa4.compress.evaluate import pooled_ppl, window_nll  # noqa: E402


def tiny(dtype=torch.float32):
    cfg = transformers.Qwen2Config(vocab_size=128, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True)
    torch.manual_seed(0)
    m = transformers.Qwen2ForCausalLM(cfg).to(dtype).eval()
    with torch.no_grad():  # non-trivial norms/biases so scale folding is really tested
        for l in m.model.layers:
            l.input_layernorm.weight.uniform_(0.5, 1.5)
            l.post_attention_layernorm.weight.uniform_(0.5, 1.5)
            for n in ("q_proj", "k_proj", "v_proj"):
                getattr(l.self_attn, n).bias.normal_(0, 0.1)
    return m


IDS = torch.randint(0, 128, (4, 48), generator=torch.Generator().manual_seed(0))


def test_enumeration_and_tied_params():
    m = tiny()
    info = M.check_enumeration(m)
    assert info["n_eligible_matrices"] == 14 and info["tied_embeddings"]
    assert info["total_params"] == sum(p.numel() for p in m.parameters())  # parameters() dedups ties


def test_pack_roundtrip_and_bytes():
    w = torch.randn(64, 384)
    for b in (2, 3, 4, 8):
        q, sc, z, w_hat = quant.quantize(w, b)
        buf = quant.pack_bits(q, b)
        assert torch.equal(quant.unpack_bits(buf, b, q.numel()), q.flatten())
        assert quant.serialized_bytes(q, sc, z, b) == quant.packed_matrix_bytes(64, 384, b) == 64 * 3 * (16 * b + 3)
        err = (w_hat - w).abs().view(64, 3, 128)
        # half a step from rounding; up to one step at a clipped edge (rounded zero / FP16 scale)
        assert torch.all(err <= sc.float()[..., None] + 1e-6)
        assert (err <= sc.float()[..., None] * 0.5 + 1e-6).float().mean() > 0.99


def test_quantizer_formula_matches_manual():
    w = torch.tensor([[-1.0, 0.0, 0.5, 2.0] * 32])
    q, sc, z, w_hat = quant.quantize(w, 3)
    s = (2.0 - (-1.0)) / 7
    assert math.isclose(sc.item(), torch.tensor(s).half().item())
    assert z.item() == round(1.0 / sc.float().item())
    assert torch.allclose(w_hat, (q.float().view(1, -1) - z.float()) * sc.float(), atol=0)


def test_prune_exact_counts_and_nm():
    s = torch.rand(10, 64)
    counts = prune.row_counts(10, 333)
    mask = prune.row_mask(s, counts)
    assert int(mask.sum()) == 333 and mask.sum(1).tolist() == counts.tolist()
    # pruned entries are the smallest of each row
    for r in range(10):
        assert s[r][mask[r]].max() <= s[r][~mask[r]].min()
    nm = prune.nm_mask(s)
    assert torch.all(nm.view(10, 16, 4).sum(-1) == 2)


def test_gram_error_equals_direct_output_error():
    m = tiny()
    res, _ = calib.sequential(m, IDS, lambda i, layer, st: st["down_in"] if i == 0 else None, mb=2, device="cpu")
    st = res[0]
    w = m.model.layers[0].mlp.down_proj.weight.detach()
    w2 = w * (torch.rand_like(w) > 0.3)
    # direct output error over all calibration tokens (first block sees the same inputs)
    xs = []
    h = m.model.layers[0].mlp.down_proj.register_forward_pre_hook(lambda mod, a: xs.append(a[0].reshape(-1, a[0].shape[-1])))
    with torch.no_grad():
        m(input_ids=IDS)
    h.remove()
    x = torch.cat(xs)
    direct = ((x @ (w2 - w).T) ** 2).sum().item()
    assert st.n == IDS.numel()
    assert math.isclose(calib.output_error(w, w2, st.gram)["sq_err"], direct, rel_tol=1e-3)
    assert torch.allclose(st.col_norm ** 2, st.gram.diagonal())


@pytest.mark.parametrize("group", ["attn_in", "o_in", "mlp_in", "down_in"])
def test_awq_scale_folding_preserves_function(group):
    m = tiny(torch.float64)
    ref = m(input_ids=IDS).logits
    cfg = m.config
    hd = cfg.hidden_size // cfg.num_attention_heads
    n = {"attn_in": cfg.hidden_size, "mlp_in": cfg.hidden_size, "down_in": cfg.intermediate_size,
         "o_in": cfg.num_key_value_heads * hd}[group]
    for layer in m.model.layers:
        quant.apply_scale(layer, group, torch.rand(n, dtype=torch.float64) * 3 + 0.2, cfg)
    torch.testing.assert_close(m(input_ids=IDS).logits, ref)


def test_projection_scales_recover_original_weights():
    m = tiny(torch.float64)
    cfg = m.config
    hd = cfg.hidden_size // cfg.num_attention_heads
    layer = m.model.layers[0]
    orig = {n: M.proj(layer, n).weight.detach().clone() for n in M.ELIGIBLE}
    sizes = {"attn_in": cfg.hidden_size, "o_in": cfg.num_key_value_heads * hd, "mlp_in": cfg.hidden_size,
             "down_in": cfg.intermediate_size}
    scales = {g: torch.rand(k, dtype=torch.float64) + 0.5 for g, k in sizes.items()}
    for g, t in scales.items():
        quant.apply_scale(layer, g, t, cfg)
    fac = quant.projection_scales(scales, cfg, "cpu")
    for n in M.ELIGIBLE:
        row, col = fac[n]
        w_eq = M.proj(layer, n).weight.detach() / row[:, None].double() / col[None, :].double()
        torch.testing.assert_close(w_eq, orig[n])


def test_awq_never_worse_than_rtn_on_calibration_objective():
    m = tiny()
    recs, awq_recs, _ = quant.quantize_model(m, IDS, quant.uniform_bits(m, 3), awq=True, mb=2, device="cpu", n_grid=10)
    assert all(r["sq_err"] <= r["rtn_sq_err"] + 1e-9 for r in awq_recs)
    assert all(r["packed_bytes"] == r["formula_bytes"] for r in recs)


def test_rtn_quantize_model_matches_fake_quant():
    m = tiny()
    w0 = m.model.layers[1].mlp.up_proj.weight.detach().clone()
    quant.quantize_model(m, IDS, quant.uniform_bits(m, 4), awq=False, mb=2, device="cpu")
    torch.testing.assert_close(m.model.layers[1].mlp.up_proj.weight, quant.fake_quant(w0, 4))


def test_exact_block_budget():
    n = [1000] * 6
    for target in (0.5, 0.75):
        z, s = alloc.exact_block_counts([0.9, 0.2, 0.6, 0.5, 0.95, 0.05], n, target)
        assert sum(z) == round(target * 6000)
        assert all(0.10 <= x <= 0.85 for x in s)
        split = alloc.split_block_zeros(z[0], {"a": 600, "b": 400}, {"a": 6, "b": 4})
        assert sum(split.values()) == z[0]


def test_prune_model_meets_exact_target_nonuniform():
    m = tiny()
    n_block = [sum(M.proj(l, k).weight.numel() for k in M.ELIGIBLE) for l in m.model.layers]
    z, _ = alloc.exact_block_counts([0.3, 0.7], n_block, 0.5)
    zeros = {i: alloc.split_block_zeros(z[i], {k: M.proj(l, k).weight.numel() for k in M.ELIGIBLE}, {})
             for i, l in enumerate(m.model.layers)}
    recs, _ = prune.prune_model(m, IDS, "wanda", zeros, mb=2, device="cpu")
    assert sum(r["zeroed"] for r in recs) == round(0.5 * sum(n_block))
    st = resources.sparse16_bytes(m)
    assert abs(st["achieved_sparsity"] - 0.5) < 1e-6


def test_bits_knapsack_respects_budget():
    units = [{"key": f"u{i}", "cost": {2: 10, 3: 14, 4: 18, 8: 34}, "dnll": {2: 1.0 * (i + 1), 3: 0.3 * (i + 1),
                                                                           4: 0.1 * (i + 1), 8: 0.0}} for i in range(5)]
    sol = alloc.bits_knapsack(units, budget_bytes=100 + 5 * 18, fixed_bytes=100)
    assert sol["total_bytes"] <= 190
    assert sol["bits"]["u4"] >= sol["bits"]["u0"]  # most sensitive unit gets at least as many bits


def test_window_nll_matches_manual():
    m = tiny()
    w = [{"token_ids": IDS[0].tolist(), "score_target_offsets": [1, 48], "scored_tokens": 47}]
    r = window_nll(m, w, device="cpu")[0]
    lg = m(input_ids=IDS[:1]).logits[0, :-1]
    manual = torch.nn.functional.cross_entropy(lg, IDS[0, 1:], reduction="sum").item()
    assert math.isclose(r["nll_sum"], manual, rel_tol=1e-5)
    assert pooled_ppl([r])["N_scored"] == 47
