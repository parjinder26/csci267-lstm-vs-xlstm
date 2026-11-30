import torch

from tradebot.models import LSTMClassifier, SLSTMClassifier
from tradebot.train import build_model


def naive_slstm(model, x):
    """The sLSTM equations with no stabiliser (fine for small inputs)."""
    H = model.hidden
    h = c = n = torch.zeros(x.shape[0], H)
    for s in range(x.shape[1]):
        z_, i_, f_, o_ = (model.w(x[:, s]) + model.r(h)).chunk(4, -1)
        i, f = torch.exp(i_), torch.sigmoid(f_)
        c = f * c + i * torch.tanh(z_)
        n = f * n + i
        h = torch.sigmoid(o_) * c / n
    return model.head(h)


def test_shapes_and_three_class_output():
    m = SLSTMClassifier(7, hidden=16, outputs=3).eval()
    assert m(torch.randn(5, 12, 7)).shape == (5, 3)
    assert SLSTMClassifier(7, hidden=16).eval()(torch.randn(5, 12, 7)).shape == (5,)


def test_stabiliser_matches_plain_equations():
    torch.manual_seed(0)
    m = SLSTMClassifier(4, hidden=8, outputs=3).eval()
    x = torch.randn(6, 12, 4) * 0.5
    with torch.no_grad():
        assert torch.allclose(m(x), naive_slstm(m, x), atol=1e-5)


def test_huge_inputs_stay_finite():
    torch.manual_seed(0)
    m = SLSTMClassifier(4, hidden=8, outputs=3).eval()
    with torch.no_grad():
        assert torch.isfinite(m(torch.randn(3, 12, 4) * 200)).all()


def test_same_size_as_lstm():
    lstm = sum(p.numel() for p in LSTMClassifier(20, 32, outputs=3).parameters())
    slstm = sum(p.numel() for p in SLSTMClassifier(20, 32, outputs=3).parameters())
    assert abs(lstm - slstm) / lstm < 0.05


def test_build_model_and_gradients_flow():
    m = build_model("slstm", 5, 12, {"hidden": 8, "dropout": 0.0, "outputs": 3})
    m(torch.randn(4, 12, 5)).sum().backward()
    assert all(p.grad is not None for p in m.parameters())


def test_later_bars_do_not_change_earlier_state():
    torch.manual_seed(0)
    m = SLSTMClassifier(3, hidden=8, outputs=3).eval()
    x = torch.randn(2, 12, 3)
    y = x.clone(); y[:, 8:] += 5.0
    with torch.no_grad():
        assert torch.allclose(m(x[:, :8]), m(y[:, :8]))
