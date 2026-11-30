import numpy as np
import pandas as pd
import pytest

from tradebot.data import synthetic_ohlcv
from tradebot.panel import Panel, TARGET_HORIZON_DAYS, build_panel, cross_section_z, open_to_open_return
from tradebot.portfolio import backtest_weights, block_bootstrap_ci, daily_ic, topk_weights
from tradebot.rank_train import make_folds, score_model, valid_mask

CFG = dict(epochs=5, days_per_epoch=200, batch_days=4, lr=1e-3, weight_decay=0.0, patience=2, hidden=8, layers=1,
           dropout=0.0, d_model=8, heads=2, transformer_layers=1, gbm_trees=10)


def small_universe(n=8):
    return {f"S{i}": synthetic_ohlcv("2012-01-01", "2016-12-31", seed=i + 1) for i in range(n)}


def test_target_is_next_open_to_following_open():
    df = pd.DataFrame({"open": [10.0, 11.0, 22.0, 33.0]}, index=pd.bdate_range("2020-01-01", periods=4))
    r = open_to_open_return(df)
    assert r.iloc[0] == pytest.approx(1.0)   # decided after close 0, buy open 1 at 11, sell open 2 at 22
    assert r.iloc[1] == pytest.approx(0.5)
    assert r.iloc[2:].isna().all()


def test_future_prices_do_not_change_past_features():
    u = small_universe()
    before = build_panel(u, ["returns", "volatility", "trend", "volume", "candles"])
    cut = 600  # a raw bar number; panel rows start later because early bars lack history
    changed = {k: v.copy() for k, v in u.items()}
    changed["S0"].iloc[cut + 1:, :4] *= 3.0
    after = build_panel(changed, ["returns", "volatility", "trend", "volume", "candles"])
    past = before.dates <= u["S0"].index[cut]
    assert past.sum() > 400 and (~past).sum() > 400
    np.testing.assert_array_equal(before.x[past], after.x[past])
    assert not np.array_equal(before.x[~past], after.x[~past], equal_nan=True)  # the change did land


def test_cross_section_z_uses_only_that_day():
    a = np.array([[1.0, 2.0, 3.0], [100.0, 100.0, 100.0], [1.0, np.nan, 3.0]])[:, :, None]
    z = cross_section_z(a)
    assert z[0, :, 0].mean() == pytest.approx(0.0)
    assert (z[1] == 0).all()                  # constant day
    assert np.isnan(z[2, 1, 0])               # missing stays missing


def test_topk_buffer_keeps_holding_until_it_leaves_buffer():
    s = np.array([[4.0, 3.0, 2.0, 1.0],
                  [3.0, 4.0, 2.0, 1.0],       # stock 0 slips to rank 2, still within k + buffer
                  [1.0, 4.0, 3.0, 2.0]])      # stock 0 is now last, so it is replaced
    w = topk_weights(s, k=1, buffer=1)
    assert w[0].tolist() == [1, 0, 0, 0]
    assert w[1].tolist() == [1, 0, 0, 0]
    assert w[2].tolist() == [0, 1, 0, 0]


def test_costs_and_drift():
    w = np.array([[0.5, 0.5], [0.5, 0.5]])
    r = np.array([[0.1, -0.1], [0.0, 0.0]])
    bt = backtest_weights(w, r, cost_bps=10)
    assert bt["turnover"][0] == pytest.approx(1.0)
    assert bt["net"][0] == pytest.approx(0.0 - 10 / 1e4)
    # After day 0 the holdings drift to 0.55 / 0.45, so re-equalizing trades 0.05 + 0.05.
    assert bt["turnover"][1] == pytest.approx(0.1)


def test_replacing_whole_book_costs_both_sides():
    w = np.array([[1.0, 0.0], [0.0, 1.0]])
    bt = backtest_weights(w, np.zeros((2, 2)), cost_bps=10)
    assert bt["turnover"][1] == pytest.approx(2.0)


def test_folds_leave_gap_before_each_later_period():
    dates = pd.bdate_range("2010-01-01", "2016-12-31")
    folds = make_folds(dates, 2014, 2, 1, window=30)
    assert [f.label for f in folds] == ["2014-2015", "2016-2017"]
    for f in folds:
        assert f.train.max() + TARGET_HORIZON_DAYS < f.val.min()
        assert f.val.max() + TARGET_HORIZON_DAYS < f.test.min()
        assert f.train.min() >= 29


def test_valid_mask_requires_full_window():
    x = np.ones((6, 1, 1), dtype=np.float32)
    x[2] = np.nan
    p = Panel(pd.bdate_range("2020-01-01", periods=6), ["A"], ["f"], x, np.zeros((6, 1)), np.zeros((6, 1)))
    assert valid_mask(p, 3)[:, 0].tolist() == [False, False, False, False, False, True]


def planted(signal_strength, days=1200, n=30, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2012-01-01", periods=days)
    x = rng.standard_normal((days, n, 2)).astype(np.float32)
    noise = rng.standard_normal((days, n))
    ret = (signal_strength * x[:, :, 0] + noise) * 0.01
    return Panel(dates, [f"S{i}" for i in range(n)], ["signal", "junk"], x, ret, cross_section_z(ret))


@pytest.mark.parametrize("model", ["ridge", "gbm", "lstm", "transformer"])
def test_models_find_a_real_signal(model):
    p = planted(1.0)
    folds = make_folds(p.dates, p.dates.year.max() - 1, 2, 1, window=5)
    s = score_model(model, p, folds, 5, CFG, seed=0)
    days = np.concatenate([f.test for f in folds])
    assert daily_ic(s[days], p.ret[days])["ic"].mean() > 0.6  # about 0.71 is the maximum possible


@pytest.mark.parametrize("model", ["ridge", "lstm", "transformer"])
def test_models_find_nothing_in_noise(model):
    """If features leaked the target, this would show a large IC."""
    p = planted(0.0)
    folds = make_folds(p.dates, p.dates.year.max() - 1, 2, 1, window=5)
    s = score_model(model, p, folds, 5, CFG, seed=0)
    days = np.concatenate([f.test for f in folds])
    assert abs(daily_ic(s[days], p.ret[days])["ic"].mean()) < 0.05


def test_neural_training_is_reproducible():
    p = planted(0.5, days=800, n=10)
    folds = make_folds(p.dates, p.dates.year.max() - 1, 2, 1, window=5)
    a = score_model("lstm", p, folds, 5, CFG, seed=3)
    b = score_model("lstm", p, folds, 5, CFG, seed=3)
    np.testing.assert_array_equal(a, b)


def test_bootstrap_interval_contains_mean():
    x = np.random.default_rng(0).normal(0.001, 0.01, 1000)
    lo, hi = block_bootstrap_ci(x)
    assert lo < x.mean() * 252 < hi
