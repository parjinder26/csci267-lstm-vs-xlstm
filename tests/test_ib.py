import numpy as np
import pandas as pd

from tradebot.ib_strategy import Params, Zone, blocked_by_zone, find_zones, run_day, simulate_exit, zone_confirms_fade


def day(rows, start="2026-01-05 09:30"):
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"],
                        index=pd.date_range(start, periods=len(rows), freq="5min")).assign(volume=100.0)


def ib_bars(lo=100.0, hi=120.0):
    rows = [[110, hi, lo, 110]] + [[110, 112, 108, 110]] * 11
    return rows


P = Params(tp=30, sl=15, contracts=5, max_trades=1, daily_goal=1e9)


def test_breakout_enters_next_bar_open_not_the_signal_close():
    rows = ib_bars() + [[118, 126, 117, 125], [127, 160, 126, 158], [158, 160, 150, 155]]
    tr, prof = run_day(day(rows), [], {"breakout"}, P)
    assert prof["ibh"] == 120 and prof["ibl"] == 100
    assert len(tr) == 1 and tr[0].side == 1 and tr[0].entry == 127
    assert tr[0].reason == "target" and tr[0].points == 30


def test_no_trade_is_decided_inside_the_initial_balance():
    rows = [[110, 130, 90, 125]] * 12 + [[110, 112, 108, 110]]
    assert run_day(day(rows), [], {"breakout"}, P)[0] == []


def test_fade_requires_a_close_outside_then_back_inside():
    rows = ib_bars() + [[118, 126, 117, 125], [125, 126, 115, 116], [116, 117, 85, 86]]
    tr, _ = run_day(day(rows), [], {"fade"}, P)
    assert tr[0].setup == "fade" and tr[0].side == -1 and tr[0].entry == 116 and tr[0].reason == "target"


def test_wick_outside_without_a_close_is_not_a_break():
    rows = ib_bars() + [[118, 130, 117, 119], [119, 119, 110, 111], [111, 111, 105, 106]]
    assert run_day(day(rows), [], {"fade", "breakout"}, P)[0] == []


def arrays(rows):
    a = np.array(rows, float)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


def test_bar_hitting_both_uses_the_chosen_order():
    o, h, l, c = arrays([[100, 140, 80, 100]])
    assert simulate_exit(o, h, l, c, 0, 100, 1, Params(mode="stop_first"))[2] == "stop"
    assert simulate_exit(o, h, l, c, 0, 100, 1, Params(mode="target_first"))[2] == "target"
    assert simulate_exit(o, h, l, c, 0, 100, 1, Params(mode="stop_first"))[3] is True


def test_gap_through_stop_fills_at_the_worse_open():
    o, h, l, c = arrays([[100, 101, 99, 100], [70, 72, 69, 71]])
    px, _, reason, _ = simulate_exit(o, h, l, c, 0, 100, 1, Params())
    assert px == 70 and reason == "stop"


def test_short_stop_and_target_directions():
    o, h, l, c = arrays([[100, 101, 69, 70]])
    px, _, reason, _ = simulate_exit(o, h, l, c, 0, 100, -1, Params())
    assert px == 70 and reason == "target"


def test_unfinished_trade_exits_at_the_last_close():
    o, h, l, c = arrays([[100, 105, 95, 102], [102, 106, 96, 103]])
    px, _, reason, _ = simulate_exit(o, h, l, c, 0, 100, 1, Params())
    assert px == 103 and reason == "close"


def zone_bars(impulse_up=True, n=20):
    idx = pd.date_range("2026-01-05 00:00", periods=n + 5, freq="15min")
    base = [[100, 110, 90, 100]] * n  # ATR 20, so a base must span no more than 12
    sign = 1 if impulse_up else -1
    tail = [[100, 104, 98, 101], [101 , 102, 99, 100], [100, 100 + 60 * max(sign, 0) + 1, 100 - 60 * max(-sign, 0) - 1, 100 + 60 * sign],
            [100 + 60 * sign, 100 + 60 * sign + 2, 100 + 60 * sign - 2, 100 + 60 * sign], [100 + 60 * sign, 100 + 60 * sign + 2, 100 + 60 * sign - 2, 100 + 60 * sign]]
    return pd.DataFrame(base + tail, columns=["open", "high", "low", "close"], index=idx).assign(volume=1.0), idx


def test_zone_kind_range_and_no_future_use():
    b, idx = zone_bars(True)
    z = [x for x in find_zones(b) if x.kind == "demand"][0]
    assert z.low == 98 and z.high == 104
    assert z.available == idx[22] + pd.Timedelta(minutes=15)
    b2, _ = zone_bars(False)
    assert any(x.kind == "supply" for x in find_zones(b2))


def test_zones_are_unaffected_by_later_bars():
    b, _ = zone_bars(True)
    z1 = find_zones(b)
    later = pd.concat([b, b.iloc[-1:].assign(high=999.0).set_axis([b.index[-1] + pd.Timedelta(minutes=15)])])
    z2 = find_zones(later)
    assert [(a.kind, a.low, a.high, a.available) for a in z1] == [(a.kind, a.low, a.high, a.available) for a in z2][: len(z1)]


def test_filter_blocks_only_a_fresh_zone_in_the_path_and_already_available():
    now = pd.Timestamp("2026-01-05 11:00")
    z = Zone("supply", 120, 125, now - pd.Timedelta(hours=1))
    assert blocked_by_zone([z], now, 100, 1, 30)
    assert not blocked_by_zone([z], now, 100, -1, 30)
    assert not blocked_by_zone([Zone("supply", 120, 125, now + pd.Timedelta(hours=1))], now, 100, 1, 30)
    assert not blocked_by_zone([Zone("supply", 120, 125, now - pd.Timedelta(hours=1), touched=True)], now, 100, 1, 30)
    assert not blocked_by_zone([Zone("supply", 200, 205, now - pd.Timedelta(hours=1))], now, 100, 1, 30)


def test_fade_confirm_needs_matching_zone_near_level():
    now = pd.Timestamp("2026-01-05 11:00")
    z = Zone("supply", 118, 122, now - pd.Timedelta(hours=1))
    assert zone_confirms_fade([z], now, 120, -1)
    assert not zone_confirms_fade([z], now, 120, 1)
    assert not zone_confirms_fade([z], now, 300, -1)


def test_daily_goal_stops_after_the_win():
    rows = ib_bars() + [[118, 126, 117, 125], [127, 160, 126, 158], [158, 159, 90, 95], [95, 96, 60, 61], [61, 61, 20, 21]]
    p = Params(tp=30, sl=15, contracts=5, max_trades=5, daily_goal=250)
    tr, _ = run_day(day(rows), [], {"breakout", "fade"}, p)
    assert len(tr) == 1


def test_neutral_mode_uses_stop_over_stop_plus_target_odds():
    import tradebot.ib_strategy as st

    st.NEUTRAL_RNG = np.random.default_rng(1)
    o, h, l, c = arrays([[100, 140, 70, 100]])
    p = Params(tp=30, sl=20, mode="neutral")
    wins = sum(simulate_exit(o, h, l, c, 0, 100, 1, p)[2] == "target" for _ in range(5000))
    assert abs(wins / 5000 - 0.4) < 0.03
