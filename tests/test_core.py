import numpy as np
import pandas as pd
import pytest

from tradebot.backtest import performance, run_backtest, signals_to_positions
from tradebot.data import synthetic_ohlcv
from tradebot.features import build_features, feature_columns
from tradebot.splits import chronological_split, make_windows
from tradebot.train import fit_predict


@pytest.fixture
def ohlcv():
    return synthetic_ohlcv("2015-01-01", "2018-01-01")


def test_features_do_not_use_future_data(ohlcv):
    """Changing prices after day k must not change any feature at rows <= k."""
    base = build_features(ohlcv)
    k = base.index[200]
    altered = ohlcv.copy()
    altered.loc[altered.index > k, ["open", "high", "low", "close"]] *= 3
    altered.loc[altered.index > k, "volume"] *= 10
    new = build_features(altered)
    cols = feature_columns(base)
    pd.testing.assert_frame_equal(base.loc[:k, cols], new.loc[:k, cols])


def test_target_is_next_session_return(ohlcv):
    f = build_features(ohlcv)
    t = f.index[50]
    nxt = ohlcv.index[ohlcv.index.get_loc(t) + 1]
    assert f.loc[t, "next_ret"] == pytest.approx(ohlcv.loc[nxt, "close"] / ohlcv.loc[t, "close"] - 1)
    assert f.loc[t, "label"] == float(f.loc[t, "next_ret"] > 0)


def test_split_is_chronological_and_disjoint():
    s = chronological_split(100, 0.6, 0.2)
    assert (s.train.stop, s.val.start, s.val.stop, s.test.start, s.test.stop) == (60, 60, 80, 80, 100)


def test_windows_end_at_target_row():
    x = np.arange(20, dtype=float).reshape(10, 2)
    w, idx = make_windows(x, slice(5, 10), window=3)
    assert list(idx) == [5, 6, 7, 8, 9]
    np.testing.assert_array_equal(w[0], x[3:6])  # includes past rows from before the split
    assert w[-1][-1][0] == x[9][0]


def test_backtest_timing_and_costs():
    dates = pd.bdate_range("2020-01-01", periods=4)
    next_ret = np.array([0.10, -0.05, 0.02, 0.01])
    pos = np.array([1.0, 1.0, 0.0, 1.0])
    daily, ledger = run_backtest(dates, pos, next_ret, np.ones(4), cost_bps=10, slippage_bps=0, initial_cash=100)
    # day0: buy (cost 0.1%) then +10%; day1: hold, -5%; day2: sell (0.1%), flat; day3: buy (0.1%) +1%
    expected = np.array([0.10 - 0.001, -0.05, -0.001, 0.01 - 0.001])
    np.testing.assert_allclose(daily["strat_ret"], expected)
    assert daily["equity"].iloc[-1] == pytest.approx(100 * np.prod(1 + expected))
    assert list(ledger["action"]) == ["BUY", "SELL", "BUY"]


def test_buy_and_hold_without_costs_matches_market():
    dates = pd.bdate_range("2020-01-01", periods=5)
    r = np.array([0.01, -0.02, 0.03, 0.0, 0.01])
    daily, _ = run_backtest(dates, np.ones(5), r, np.ones(5), 0, 0)
    assert performance(daily)["total_return"] == pytest.approx(np.prod(1 + r) - 1)


def test_threshold_policy():
    assert list(signals_to_positions([0.4, 0.5, 0.51], 0.5)) == [0, 0, 1]


def test_models_train_and_are_seed_reproducible(ohlcv):
    f = build_features(ohlcv)
    x, y = f[feature_columns(f)].to_numpy(), f["label"].to_numpy()
    split = chronological_split(len(f), 0.6, 0.2)
    cfg = dict(epochs=2, batch_size=64, lr=1e-3, weight_decay=0.0, patience=2, hidden=8, layers=1,
               dropout=0.0, d_model=8, heads=2, transformer_layers=1)
    for model in ("logistic", "lstm", "transformer"):
        a = fit_predict(model, x, y, split, 10, cfg, seed=1)
        b = fit_predict(model, x, y, split, 10, cfg, seed=1)
        assert len(a["test"]["prob"]) == split.test.stop - split.test.start
        assert np.all((a["test"]["prob"] >= 0) & (a["test"]["prob"] <= 1))
        np.testing.assert_allclose(a["test"]["prob"], b["test"]["prob"], rtol=1e-5)
