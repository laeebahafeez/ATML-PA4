"""Task 2B model and data checks (python -m pytest tests -q)."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pa4.common import default_data_root  # noqa: E402
from pa4.mqar import (MQARModel, batch_from_examples, causal_linear_attention, dilated_mask,  # noqa: E402
                      load_generator, n_params, recurrent_linear_attention, window_mask)

KINDS = ["dense", "window", "linear", "localdil"]


def test_linear_parallel_equals_recurrence():
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(2, 3, 40, 8, generator=g, dtype=torch.float64) for _ in range(3))
    torch.testing.assert_close(causal_linear_attention(q, k, v), recurrent_linear_attention(q, k, v))


def test_mask_geometry():
    w = window_mask(256)
    assert w[100, 37] and not w[100, 36] and not w[100, 101]   # exactly 64 positions: 37..100
    assert int(w[200].sum()) == 64 and int(w[10].sum()) == 11
    dmask = dilated_mask(256)
    assert dmask[255, 3] and not dmask[255, 2] and dmask[252, 0]   # offset 252 reachable
    assert int(dmask[255].sum()) == 64


@pytest.mark.parametrize("kind", KINDS)
def test_models_are_causal(kind):
    torch.manual_seed(0)
    m = MQARModel(kind).eval()
    x = torch.randint(2, 256, (2, 256))
    y = m(x)
    x2 = x.clone()
    x2[:, 151:] = torch.randint(2, 256, (2, 105))
    torch.testing.assert_close(m(x2)[:, :151], y[:, :151])


def test_window_receptive_field_is_126():
    """Two W=64 layers: output at i depends on positions >= i - 126 only."""
    torch.manual_seed(0)
    m = MQARModel("window").eval()
    x = torch.randint(2, 256, (1, 256))
    y = m(x)[0, 200]
    x2 = x.clone()
    x2[0, :74] = torch.randint(2, 256, (74,))       # positions 0..73 (distance >= 127)
    torch.testing.assert_close(m(x2)[0, 200], y)
    x3 = x.clone()
    x3[0, 74] = (x[0, 74] + 1) % 254 + 2             # distance 126: reachable
    assert not torch.allclose(m(x3)[0, 200], y)


def test_parameter_counts_match_across_attention_kinds():
    counts = {k: n_params(MQARModel(k)) for k in KINDS}
    assert len(set(counts.values())) == 1, counts


def test_labels_at_query_positions():
    gen = load_generator(default_data_root())
    ex = gen.make_example("train", 8, "mixed", 0)
    b = batch_from_examples([ex])
    q = torch.tensor(ex["query_positions"])
    assert (b["labels"][0] >= 0).nonzero().squeeze(1).tolist() == q.tolist()
    assert (b["labels"][0, q] + 128).tolist() == ex["answer_ids"]
