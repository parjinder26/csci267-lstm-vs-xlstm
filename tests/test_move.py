import numpy as np
import pandas as pd

from tradebot.move_model import alerts, build_move_data, day_folds, label_moves, session_features


def _bars(days=6, seed=0):
    rng = np.random.default_rng(seed)
    idx = []
    for d in pd.bdate_range("2026-01-05", periods=days):
        idx += list(pd.date_range(d + pd.Timedelta(hours=9, minutes=30), d + pd.Timedelta(hours=15, minutes=55), freq="5min"))
    idx = pd.DatetimeIndex(idx)
    close = 5000 + np.cumsum(rng.normal(0, 3, len(idx)))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) + rng.uniform(0, 2, len(idx))
    low = np.minimum(open_, close) - rng.uniform(0, 2, len(idx))
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": rng.integers(100, 1000, len(idx))}, index=idx)


def test_label_up_first_and_trade_points():
    o = np.array([100, 100, 101, 105, 111, 111.0])
    h = np.array([100, 101, 104, 110.5, 112, 112.0])
    l = np.array([99, 99, 100, 104, 110, 110.0])
    c = np.array([100, 101, 104, 110, 111, 111.0])
    lab, up, down, exit_row, ok = label_moves(o, h, l, c, np.zeros(6), move=10, horizon=4, cost=0.5)
    assert ok[0] and lab[0] == 1          # entry 100 at bar 1 open, bar 3 high 110.5 reaches +10 first
    assert up[0] == 9.5 and down[0] == -10.5


def test_bar_touching_both_is_neither_and_a_stop():
    o, c = np.array([100, 100, 100.0]), np.array([100, 100, 100.0])
    h, l = np.array([100, 111, 100.0]), np.array([100, 89, 100.0])
    lab, up, down, _, ok = label_moves(o, h, l, c, np.zeros(3), move=10, horizon=2, cost=0.0)
    assert ok[0] and lab[0] == 0 and up[0] == -10 and down[0] == -10


def test_label_never_crosses_a_day():
    o = h = l = c = np.full(4, 100.0)
    _, _, _, _, ok = label_moves(o, h, l, c, np.array([1, 1, 2, 2]), move=10, horizon=2, cost=0.0)
    assert not ok[0] and not ok[1]


def test_session_features_ignore_the_future():
    bars = _bars()
    cut = bars.index[200]
    a = session_features(bars)
    changed = bars.copy()
    changed.loc[changed.index > cut, ["open", "high", "low", "close"]] *= 1.5
    b = session_features(changed)
    past = a.index <= cut
    pd.testing.assert_frame_equal(a[past], b[past])


def test_folds_are_ordered_by_day_and_do_not_overlap():
    data = build_move_data(_bars(days=12), ["returns", "volatility", "trend"], 10.0, 6, 0.5, set())
    folds = day_folds(data, 4, 2, 2, window=6)
    assert folds
    for f in folds:
        assert max(data.day[f["train"]]) < min(data.day[f["val"]]) <= max(data.day[f["val"]]) < min(data.day[f["test"]])


def test_alerts_one_at_a_time_and_capped():
    data = build_move_data(_bars(days=3), ["returns", "volatility", "trend"], 10.0, 6, 0.5, set())
    rows = np.flatnonzero(data.usable)
    probs = np.tile([0.1, 0.8, 0.1], (len(rows), 1))
    a = alerts(data, rows, probs, threshold=0.5, max_per_day=2)
    assert (a.groupby("day").size() <= 2).all() and (a["side"] == 1).all()
    times = list(a["time"])
    for r0, t1 in zip(times, times[1:]):
        assert t1 > r0


def test_trinity_board_is_from_before_the_bar_close(monkeypatch):
    from datetime import date
    from tradebot import trinity_features as tf
    snap = lambda at, spot: {"at": at, **{s: {"spot": spot * m, "strikes": [[spot * m - 5 * m, -100.0], [spot * m + 10 * m, 50.0], [spot * m + 20 * m, 40.0]]}
                                          for s, m in (("SPXW", 1.0), ("SPY", 0.1), ("QQQ", 0.09))}}
    snaps = [snap("2026-01-05T09:35:20-05:00", 5000.0), snap("2026-01-05T09:40:20-05:00", 5010.0)]
    monkeypatch.setattr(tf, "load_day", lambda d: snaps)
    f = tf.day_features(date(2026, 1, 5))
    # the 09:35:20 snapshot is known before the 09:35-09:40 bar closes, so it belongs to that bar
    assert list(f.index) == [pd.Timestamp("2026-01-05 09:35"), pd.Timestamp("2026-01-05 09:40")]
    assert f.loc["2026-01-05 09:35", "spx_king_dist"] == -5.0


def test_15_minute_board_only_fills_forward(monkeypatch):
    from datetime import date
    from tradebot import trinity_features as tf
    snap = lambda at, spot: {"at": at, **{s: {"spot": spot * m, "strikes": [[spot * m - 5 * m, -100.0], [spot * m + 10 * m, 50.0], [spot * m + 20 * m, 40.0]]}
                                          for s, m in (("SPXW", 1.0), ("SPY", 0.1), ("QQQ", 0.09))}}
    snaps = [snap("2026-01-05T09:35:20-05:00", 5000.0), snap("2026-01-05T09:40:20-05:00", 5050.0),
             snap("2026-01-05T09:50:20-05:00", 5010.0)]
    monkeypatch.setattr(tf, "load_day", lambda d: snaps)
    f = tf.trinity_frame([date(2026, 1, 5)], every=15)
    # 09:40:20 is off the 15-minute grid and is ignored; the 09:35:20 board serves the 09:35, 09:40 and 09:45 bars
    assert pd.Timestamp("2026-01-05 09:30") not in f.index
    assert (f.loc["2026-01-05 09:35":"2026-01-05 09:45", "spx_king_dist"] == -5.0).all()
    assert len(f.loc["2026-01-05 09:35":"2026-01-05 09:45"]) == 3
    assert f.loc["2026-01-05 09:50", "spx_king_dist"] == -5.0 and len(f.loc["2026-01-05 09:50":]) == 3


def test_best_move_shows_the_full_move_past_10():
    from tradebot.move_model import best_moves
    o = np.array([100, 100, 105, 115, 120.0])
    h = np.array([100, 106, 116, 126, 121.0])
    l = np.array([100, 99, 104, 114, 119.0])
    up, down = best_moves(o, h, l, np.zeros(5), horizon=3)
    assert up[0] == 26.0 and down[0] == 1.0   # a 26-point run is shown as 26, not capped at 10
