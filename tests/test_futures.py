import numpy as np
import pandas as pd
import pytest

from tradebot.futures_bot import (Dataset, EMBARGO_ROWS, backtest, build_dataset, is_session_bar, make_folds, metrics,
                                  positions, prop_sim, score_fold)
from tradebot.futures_data import clean_bars, quarantine_days

CFG = dict(epochs=8, batch_size=64, lr=2e-3, weight_decay=0.0, patience=4, hidden=8, layers=1, dropout=0.0,
           d_model=8, heads=2, transformer_layers=1, gbm_trees=40)
GROUPS = ["returns", "volatility", "trend", "volume", "candles", "time"]


def bars(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01 00:00", periods=n, freq="60min")
    close = 5000 * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    open_ = np.concatenate([[5000.0], close[:-1]])
    return pd.DataFrame({"open": open_, "high": np.maximum(open_, close) + 1, "low": np.minimum(open_, close) - 1,
                         "close": close, "volume": rng.integers(100, 1000, n).astype(float)}, index=idx)


def simple_ds(opens, closes, times, highs=None, lows=None):
    idx = pd.DatetimeIndex(times)
    o, c = np.array(opens, float), np.array(closes, float)
    return Dataset(idx, idx, np.zeros((len(o), 1), np.float32), ["f"], o, np.array(highs if highs else np.maximum(o, c), float),
                   np.array(lows if lows else np.minimum(o, c), float), c, np.ones(len(o), bool))


def frame(rows):
    return pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"],
                        index=pd.date_range("2026-01-05 10:00", periods=len(rows), freq="60min"))


def test_bad_print_is_repaired_without_moving_other_bars():
    df = frame([[100, 101, 99, 100, 1], [100, 101, 99, 100, 1], [130, 130, 99, 101, 1], [101, 102, 100, 101, 1]])
    out, rep = clean_bars(df, 60)
    assert len(rep["bad_prints"]) == 1 and not rep["rolls"]
    assert out["open"].iat[2] == 100 and out["high"].iat[2] == 101
    assert out["close"].iat[0] == 100


def test_roll_gap_is_joined_by_shifting_earlier_prices():
    df = frame([[100, 101, 99, 100, 1], [100, 101, 99, 100, 1], [120, 121, 119, 120, 1], [120, 121, 119, 121, 1]])
    out, rep = clean_bars(df, 60)
    assert len(rep["rolls"]) == 1 and not rep["bad_prints"]
    assert out["close"].iat[1] == out["open"].iat[2] == 120
    assert out["close"].iat[3] == 121


def test_gap_after_a_closed_market_is_real_and_kept():
    df = frame([[100, 101, 99, 100, 1], [130, 131, 129, 130, 1]])
    df.index = [pd.Timestamp("2026-01-02 16:00"), pd.Timestamp("2026-01-04 18:00")]
    out, rep = clean_bars(df, 60)
    assert not rep["rolls"] and not rep["bad_prints"] and out["close"].iat[0] == 100


def test_session_bars_end_by_the_close():
    ts = pd.DatetimeIndex(["2026-01-05 09:00", "2026-01-05 09:30", "2026-01-05 15:00", "2026-01-05 15:30", "2026-01-05 16:00", "2026-01-03 10:00"])
    assert is_session_bar(ts, 60).tolist() == [False, True, True, False, False, False]


def test_future_bars_do_not_change_past_features_and_hold_bar_is_next():
    df = bars()
    a = build_dataset(df, GROUPS, 60)
    cut = 1500
    changed = df.copy()
    changed.iloc[cut + 1:, :4] *= 2.0
    b = build_dataset(changed, GROUPS, 60)
    past = a.index <= df.index[cut]
    np.testing.assert_array_equal(a.x[past], b.x[past])
    assert not np.array_equal(a.x[~past], b.x[~past])
    assert (a.hold_time == a.index + pd.Timedelta(minutes=60)).all()
    i = 500
    assert a.open[i] == df.loc[a.hold_time[i], "open"] and a.close[i] == df.loc[a.hold_time[i], "close"]


def test_backtest_pnl_costs_and_flat_each_day():
    ds = simple_ds([100, 102, 104, 100], [102, 104, 103, 101],
                   ["2026-01-05 10:00", "2026-01-05 11:00", "2026-01-05 12:00", "2026-01-06 10:00"])
    r = backtest(ds, np.arange(4), np.array([1, 1, -1, 1]), cost_points=0.5, point_value=5, contracts=2)
    assert r["gross"].tolist() == [20, 20, 10, 10]
    # Entry 1 side; hold 0; reverse 2 sides + forced exit 1 side; next day enter 1 + exit 1.
    assert r["sides"].tolist() == [2, 0, 6, 4]
    assert r["cost"].iloc[0] == pytest.approx(1 * 0.5 * 5 * 2)
    assert r["net"].iloc[3] == pytest.approx(10 - 2 * 0.5 * 5 * 2)


def test_worst_uses_the_adverse_side():
    ds = simple_ds([100, 100], [101, 99], ["2026-01-05 10:00", "2026-01-05 11:00"], highs=[105, 103], lows=[98, 96])
    r = backtest(ds, np.arange(2), np.array([1, -1]), 0.0, 1.0, 1)
    assert r["worst"].tolist() == [-2, -3]


def test_positions_threshold():
    assert positions(np.array([-2.0, -0.5, 0.5, 2.0]), 1.0).tolist() == [-1, 0, 0, 1]


def test_folds_leave_a_gap_and_never_overlap():
    ds = build_dataset(bars(5000), GROUPS, 60)
    folds = make_folds(ds, 60, 20, 20, 24)
    assert len(folds) >= 3
    for f in folds:
        assert f.train.max() + EMBARGO_ROWS <= f.val.min()
        assert f.val.max() + EMBARGO_ROWS <= f.test.min()
        assert ds.tradable[f.test].all() and f.train.min() >= 23
    tests = np.concatenate([f.test for f in folds])
    assert len(tests) == len(set(tests.tolist()))


def daily_results(values, worst=None):
    idx = pd.date_range("2026-01-05 10:00", periods=len(values), freq="D")
    v = np.array(values, float)
    w = np.array(worst, float) if worst else np.minimum(v, 0)
    return pd.DataFrame({"gross": v, "cost": 0.0, "worst": w, "sides": 2, "position": 1.0, "net": v}, index=idx)


def test_prop_sim_pass_and_new_attempt():
    assert prop_sim(daily_results([1500, 1500, 100]), 3000, 2000, 1000)["prop_passed"] == 1


def test_prop_sim_floor_rises_only_at_end_of_day_and_includes_open_losses():
    # The floor rises to -500 after the first day. The last day's open loss touches it and fails.
    r = prop_sim(daily_results([1500, -900, -900, -100], worst=[0, -900, -900, -900]), 3000, 2000, 1000)
    assert r["prop_failed"] == 1 and r["prop_passed"] == 0


def test_prop_sim_floor_locks_at_the_start_balance():
    # After +2,500 the floor would be +500, but it locks at 0, so a later -900 days stay alive until 0.
    r = prop_sim(daily_results([1600, 900, -900, -900]), 5000, 2000, 1000)
    assert r["prop_failed"] == 0 and r["prop_open_balance"] == 700


def test_prop_sim_daily_loss_stops_the_day_without_failing():
    r = prop_sim(daily_results([-400], worst=[-1200]), 3000, 2000, 1000)
    assert r["prop_failed"] == 0 and r["prop_open_balance"] == -1000


def test_prop_sim_big_best_day_raises_the_target():
    # A $2,200 best day raises the target to $4,000, so $3,100 is not a pass but $4,000 is.
    assert prop_sim(daily_results([2200, 900]), 3000, 2000, 1000)["prop_passed"] == 0
    assert prop_sim(daily_results([2200, 900, 900]), 3000, 2000, 1000)["prop_passed"] == 1


def test_quarantine_flags_session_repairs_and_repeated_repairs():
    rep = {"bad_prints": [("2026-01-05 10:00:00", 9.0)],
           "rolls": [("2026-01-06 00:00:00", 5.0), ("2026-01-07 01:00:00", 5.0), ("2026-01-07 03:00:00", -5.0)]}
    days = {str(d) for d in quarantine_days(rep)}
    assert days == {"2026-01-05", "2026-01-07"}


def planted(strength, n=4000, seed=0):
    """Hold-bar returns partly follow a known feature; with strength 0 they are pure noise."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01 10:00", periods=n, freq="4h")
    f = rng.standard_normal(n).astype(np.float32)
    o = np.full(n, 5000.0)
    c = o * (1 + 0.002 * (strength * f + rng.standard_normal(n)))
    x = np.stack([f, rng.standard_normal(n).astype(np.float32)], axis=1)
    return Dataset(idx, idx, x, ["signal", "junk"], o, np.maximum(o, c), np.minimum(o, c), c, np.ones(n, bool))


@pytest.mark.parametrize("model", ["ridge", "gbm", "lstm", "transformer"])
def test_models_find_a_real_signal(model):
    ds = planted(1.0)
    f = make_folds(ds, 300, 100, 100, 5)[0]
    _, s = score_fold(model, ds, f, 5, CFG, 0)
    assert np.corrcoef(s, ds.y[f.test])[0, 1] > 0.55  # about 0.71 is the maximum possible


@pytest.mark.parametrize("model", ["ridge", "lstm", "transformer"])
def test_models_find_nothing_in_noise(model):
    """A leak from the target into the features would show up here as a large correlation."""
    ds = planted(0.0)
    f = make_folds(ds, 300, 100, 100, 5)[0]
    _, s = score_fold(model, ds, f, 5, CFG, 0)
    if np.ptp(s) > 0:
        assert abs(np.corrcoef(s, ds.y[f.test])[0, 1]) < 0.15


def test_training_is_reproducible():
    ds = planted(0.5, n=1500)
    f = make_folds(ds, 100, 40, 40, 5)[0]
    np.testing.assert_array_equal(score_fold("lstm", ds, f, 5, CFG, 3)[1], score_fold("lstm", ds, f, 5, CFG, 3)[1])


def test_metrics_counts_only_active_bars_for_win_rate():
    r = daily_results([100, -100])
    r["position"] = [1.0, 0.0]
    r.loc[r.index[1], ["gross", "net"]] = 0.0
    assert metrics(r)["bar_win_rate"] == 1.0
