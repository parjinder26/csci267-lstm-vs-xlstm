import numpy as np
import pandas as pd
import pytest

from tradebot import ib_strategy as st
from tradebot import popular_strategies as ps
from tradebot.ib_strategy import Params


def make_day(seed=0, n=78, date="2026-10-20", vol=8.0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(f"{date} 09:30", periods=n, freq="5min")
    c = 20000 + np.cumsum(rng.normal(0, vol, n))
    o = np.concatenate([[20000.0], c[:-1]])
    h = np.maximum(o, c) + rng.uniform(0, 5, n)
    l = np.minimum(o, c) - rng.uniform(0, 5, n)
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": rng.integers(100, 1000, n)}, index=idx)


FNS = [
    (ps.first_candle_orb, {}),
    (ps.vwap_trend, {}),
    (ps.orb_breakout, {}),
    (ps.order_blocks, {}),
    (ps.order_blocks, {"risk_reward": 2.0}),
    (ps.fair_value_gaps, {}),
    (ps.fair_value_gaps, {"risk_reward": 2.0}),
]


@pytest.mark.parametrize("fn,kw", FNS)
def test_future_bars_cannot_change_past_trades(fn, kw):
    p = Params(tp=60, sl=30, contracts=5, mode="stop_first")
    for seed in range(40):
        g = make_day(seed)
        full = fn(g, p=p, **kw)
        for cut in (30, 50, 70):
            part = fn(g.iloc[:cut], p=p, **kw)
            # Every trade that finished before the cut must be identical in the truncated run.
            finished = [t for t in part if t.exit != g["close"].iloc[cut - 1]]
            for a, b in zip(finished, full):
                assert (a.entry_time, a.side, a.entry) == (b.entry_time, b.side, b.entry)


def test_zone_trade_fills_at_next_open_never_inside_touch_bar():
    p = Params(tp=60, sl=30, contracts=5, mode="stop_first")
    for seed in range(40):
        g = make_day(seed)
        for t in ps.order_blocks(g, p=p) + ps.fair_value_gaps(g, p=p):
            assert t.entry == g.loc[t.entry_time, "open"]


def test_first_candle_orb_direction_and_stop():
    idx = pd.date_range("2026-10-20 09:30", periods=4, freq="5min")
    g = pd.DataFrame({"open": [100.0, 110, 112, 114], "high": [111.0, 113, 115, 116], "low": [99.0, 109, 111, 113],
                      "close": [110.0, 112, 114, 115], "volume": 100}, index=idx)
    t = ps.first_candle_orb(g, p=Params(contracts=5, mode="stop_first"))[0]
    assert t.side == 1 and t.entry == 110 and t.exit == 115  # the stop at 99 and target at 220 never trade, so it exits at the close


def test_vwap_positions_never_overlap():
    p = Params(contracts=5)
    tr = ps.vwap_trend(make_day(3), p=p)
    assert all(a.side != b.side for a, b in zip(tr, tr[1:]))


def test_noise_band_uses_only_earlier_days():
    days = {pd.Timestamp("2026-10-01") + pd.Timedelta(days=i): make_day(i, date=str((pd.Timestamp("2026-10-01") + pd.Timedelta(days=i)).date())) for i in range(20)}
    keys = sorted(days)
    a = ps.noise_inputs(days)
    changed = dict(days)
    changed[keys[15]] = make_day(99, date=str(keys[15].date()), vol=50)
    b = ps.noise_inputs(changed)
    assert np.allclose(a[keys[15]][0], b[keys[15]][0], equal_nan=True)
    assert not np.allclose(a[keys[16]][0], b[keys[16]][0], equal_nan=True)


def test_cost_is_charged_per_trade():
    dates = pd.date_range("2026-10-01", periods=12)
    days = {d: make_day(i, date=str(d.date())) for i, d in enumerate(dates)}
    p = Params(contracts=5, mode="stop_first")
    r = ps.evaluate(ps.long_every_day, days, p)
    gross = sum(ps.long_every_day(g, p=p)[0].points for g in days.values()) * 10
    assert r["net"] == pytest.approx(gross - 12 * 2 * p.cost_points_per_side * 10)


# --- frozen first-candle versions

def candle_frame(rows, start="2026-11-06 09:30"):
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"],
                        index=pd.date_range(start, periods=len(rows), freq="5min")).assign(volume=100.0)


GREEN = [100.0, 111.0, 90.0, 110.0]


def test_frozen_first_candle_versions_do_not_change():
    assert ps.FIRST_CANDLE == {
        "first candle, 60/20 move stop, 3 MNQ": dict(exits=(60.0, 20.0), contracts=3, runner=True),
        "first candle, 60/30, 3 MNQ": dict(exits=(60.0, 30.0), contracts=3, runner=False),
    }


def test_candle_stop_sits_at_far_end_and_target_is_ten_times_risk():
    t = ps.first_candle_trade(candle_frame([GREEN, [110, 112, 108, 111], [111, 112, 89, 95]]))
    assert t.side == 1 and t.entry == 110 and t.sl == 20 and t.tp == 200
    assert t.reason == "stop" and t.exit == 90


def test_fixed_exit_uses_60_30():
    t = ps.first_candle_trade(candle_frame([GREEN, [110, 171, 109, 170]]), exits=(60.0, 30.0), contracts=5)
    assert t.reason == "target" and t.points == 60


def test_red_candle_sells_and_flat_candle_skips():
    red = [110.0, 120.0, 99.0, 100.0]
    t = ps.first_candle_trade(candle_frame([red, [100, 101, 98, 99]]))
    assert t.side == -1 and t.sl == 20
    assert ps.first_candle_trade(candle_frame([[100.0, 105, 95, 100], [100, 101, 99, 100]])) is None


def test_second_bar_opening_past_the_stop_is_no_trade():
    assert ps.first_candle_trade(candle_frame([GREEN, [89, 90, 80, 85]])) is None


def test_results_charge_costs_at_each_size():
    t = ps.first_candle_trade(candle_frame([GREEN, [110, 171, 109, 170]]), exits=(60.0, 30.0), contracts=5)
    r = ps.first_candle_results([t], 5)
    assert r["net"].iat[0] == pytest.approx(600 - 2 * 0.555 * 10)
    t1 = ps.first_candle_trade(candle_frame([GREEN, [110, 112, 89, 95]]), contracts=1)
    r1 = ps.first_candle_results([t1], 1)
    assert r1["net"].iat[0] == pytest.approx(-40 - 2 * 0.555 * 2)
    assert r1["worst"].iat[0] == -40


def test_forward_score_ignores_days_before_the_start():
    from tradebot.ib_forward import score_first_candle
    bars = pd.concat([make_day(1, date="2026-11-05"), make_day(2, date="2026-11-06")])
    tr, r, n = score_first_candle(bars, set(), "2026-11-06", None, 1, "stop_first")
    assert n == 1 and len(tr) == 1 and tr[0].entry_time.date() == pd.Timestamp("2026-11-06").date()


def test_live_signal_appears_only_on_first_bar_and_matches_backtest():
    from tradebot.ib_live import evaluate_first_candle
    for seed in range(30):
        g = make_day(seed)
        for cfg in ps.FIRST_CANDLE.values():
            s = evaluate_first_candle(g.iloc[:1], cfg["exits"], cfg["contracts"], cfg["runner"])
            full = ps.first_candle_trade(g, cfg["exits"], cfg["contracts"], runner=cfg["runner"])
            if s.new_signal and full:
                assert s.new_signal.side == full.side and s.new_signal.entry_time == full.entry_time
            for n in (2, 30):
                assert evaluate_first_candle(g.iloc[:n], cfg["exits"], cfg["contracts"], cfg["runner"]).new_signal is None
            end = evaluate_first_candle(g, cfg["exits"], cfg["contracts"], cfg["runner"])
            assert end.open_trade is None
            if full:
                assert end.closed.exit == full.exit and end.closed.reason == full.reason


def test_live_reports_open_trade_and_needs_the_true_first_bar():
    from tradebot.ib_live import describe_first_candle, evaluate_first_candle
    g = candle_frame([GREEN, [110, 112, 108, 111], [111, 113, 110, 112]])
    s = evaluate_first_candle(g, None, 1)
    assert s.open_trade.entry == 110 and "open LONG" in describe_first_candle(s, 1)[0]
    assert evaluate_first_candle(g.iloc[1:], None, 1) == type(s)()


# --- stop moves to target after the target is hit

def exit_with(rows, mode="target_first", runner=True, side=1, tp=60.0, sl=20.0):
    a = np.array(rows, dtype=float)
    return st.simulate_exit(a[:, 0], a[:, 1], a[:, 2], a[:, 3], 0, a[0, 0], side, Params(tp=tp, sl=sl, mode=mode, runner=runner), False)


def test_plain_exit_is_unchanged_when_runner_is_off():
    assert exit_with([[100, 170, 99, 165], [165, 300, 164, 290]], runner=False)[:3] == (160, 0, "target")


def test_runner_keeps_going_then_exits_at_the_moved_stop():
    px, j, reason, _ = exit_with([[100, 170, 99, 165], [165, 200, 170, 190], [190, 195, 150, 155]])
    assert (px, j, reason) == (160, 2, "target")


def test_runner_rides_to_the_close_when_never_stopped():
    px, j, reason, _ = exit_with([[100, 170, 99, 165], [165, 200, 170, 190], [190, 215, 180, 210]])
    assert (px, j, reason) == (210, 2, "runner")


def test_runner_gap_below_moved_stop_fills_at_the_open():
    assert exit_with([[100, 170, 99, 165], [165, 200, 170, 190], [150, 155, 140, 145]])[:3] == (150, 2, "target")


def test_runner_short_side_mirrors_long():
    px, j, reason, _ = exit_with([[100, 101, 30, 35], [35, 39, 10, 15], [15, 45, 14, 44]], side=-1)
    assert (px, j, reason) == (40, 2, "target")


def test_runner_worst_case_equals_taking_the_target_only():
    rows = [[100, 170, 99, 165], [165, 300, 164, 290]]
    assert exit_with(rows, mode="stop_first")[:3] == (160, 0, "target")


def test_candle_closing_back_at_or_below_target_exits_at_target():
    assert exit_with([[100, 170, 99, 158], [158, 300, 150, 290]])[:3] == (160, 0, "target")


def test_runner_stop_before_target_still_loses_the_stop():
    assert exit_with([[100, 105, 79, 90], [90, 300, 89, 290]])[:3] == (80, 0, "stop")


def test_runner_cannot_use_future_bars_to_decide_past_exit():
    rows = [[100, 170, 99, 165], [165, 200, 170, 190], [190, 195, 150, 155]]
    assert exit_with(rows[:2])[2] == "runner" and exit_with(rows)[1] == 2


def test_runner_results_never_count_an_open_loss_after_target():
    t = ps.T(pd.Timestamp("2026-11-06 09:35"), 1, 100.0, 210.0, False, "runner", 60.0, 20.0)
    assert ps.first_candle_results([t], 5)["worst"].iat[0] == 0


def test_live_runner_reports_move_stop_on_signal_and_stays_open():
    from tradebot.ib_live import MOVE_STOP, describe_first_candle, evaluate_first_candle
    g = candle_frame([GREEN, [110, 112, 108, 111]])
    s = evaluate_first_candle(g.iloc[:1], (60.0, 20.0), 5, True)
    assert MOVE_STOP in describe_first_candle(s, 5, True)
    assert evaluate_first_candle(g, (60.0, 20.0), 5, True).open_trade.entry == 110


def test_live_ib_includes_the_runner_version():
    from tradebot.ib_live import describe, profiles, MOVE_STOP
    pr = profiles(5)
    assert pr["60/20 move stop"].runner and not pr["60/30"].runner
    t = st.Trade(pd.Timestamp("2026-11-06"), pd.Timestamp("2026-11-06 10:40"), pd.Timestamp("2026-11-06 10:40"), "breakout", 1, 100.0, 100.0, 0.0, "close", False)
    from tradebot.ib_live import Status
    assert MOVE_STOP in describe(Status(1, 0, t, None, [], False), pr["60/20 move stop"])


def test_frozen_runner_versions_do_not_change():
    assert st.RUNNERS == {"60/20 move stop": (60.0, 20.0), "120/40 move stop": (120.0, 40.0)}
