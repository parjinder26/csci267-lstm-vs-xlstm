from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tradebot.futures_data import cache_path, clean_bars
from tradebot.ib_live import completed_session, evaluate
from tradebot.ib_strategy import FINALISTS, Params, SESSION_END, SESSION_OPEN, run_day

P = Params(tp=30, sl=20, contracts=5)


def frame(rows, start="2026-01-05 09:30"):
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"],
                        index=pd.date_range(start, periods=len(rows), freq="5min")).assign(volume=100.0)


def ib_rows(lo=100.0, hi=120.0):
    return [[110, hi, lo, 110]] + [[110, 112, 108, 110]] * 11


def test_nothing_before_the_ib_finishes():
    s = evaluate(frame(ib_rows()[:6]), P)
    assert s.ibh is None and s.new_signal is None


def test_signal_appears_on_the_close_that_triggers_it_and_only_then():
    rows = ib_rows() + [[110, 118, 108, 115]]
    assert evaluate(frame(rows), P).new_signal is None
    rows2 = rows + [[118, 126, 117, 125]]
    s = evaluate(frame(rows2), P)
    assert s.new_signal.side == 1 and s.new_signal.setup == "breakout"
    assert s.new_signal.entry_time == pd.Timestamp("2026-01-05 10:40")


def test_open_trade_is_reported_and_no_duplicate_signal():
    rows = ib_rows() + [[118, 126, 117, 125], [125, 130, 124, 128]]
    s = evaluate(frame(rows), P)
    assert s.new_signal is None and s.open_trade is not None and s.open_trade.entry == 125


def test_daily_goal_ends_the_day():
    rows = ib_rows() + [[118, 126, 117, 125], [125, 160, 124, 158], [158, 159, 150, 151]]
    # One 30-point win on 5 MNQ nets $288.90, below the $300 goal, so the day continues...
    assert not evaluate(frame(rows), P).done_for_day
    # ...while a goal the win does reach ends the day.
    s = evaluate(frame(rows), Params(tp=30, sl=20, contracts=5, daily_goal=250))
    assert s.done_for_day and s.new_signal is None and len(s.closed) == 1


def test_a_forming_bar_is_never_used():
    rows = ib_rows() + [[118, 126, 117, 125], [125, 300, 124, 290]]
    raw = frame(rows)
    now = raw.index[-1] + pd.Timedelta(minutes=2)
    session, _ = completed_session(raw, now)
    assert session.index[-1] == raw.index[-2]


@pytest.mark.parametrize("tp,sl", list(FINALISTS.values()))
def test_replaying_bar_by_bar_matches_the_backtest_on_saved_data(tp, sl):
    """Every signal the monitor shows must be a trade the backtest takes, at the same time and direction."""
    path = cache_path("NQ=F", "5m", "data/raw")
    if not Path(path).exists():
        pytest.skip("no saved data")
    bars, _ = clean_bars(pd.read_csv(path, index_col="datetime", parse_dates=True), 5)
    total = 0
    for day, g in list(bars.groupby(bars.index.normalize()))[-30:]:
        t = np.array([x.time() for x in g.index])
        session = g[(t >= SESSION_OPEN) & (t < SESSION_END)]
        if len(session) < 60:
            continue
        p = Params(tp=tp, sl=sl, contracts=5)
        backtest, _ = run_day(session, [], {"breakout", "fade"}, p)
        live = []
        for n in range(1, len(session)):
            s = evaluate(session.iloc[:n], p)
            if s.new_signal:
                live.append((s.new_signal.entry_time, s.new_signal.side, s.new_signal.setup))
        assert live == [(x.entry_time, x.side, x.setup) for x in backtest], day
        total += len(backtest)
    assert total > 10


def test_finalists_are_frozen():
    assert FINALISTS == {"60/30": (60.0, 30.0), "60/40": (60.0, 40.0), "30/20": (30.0, 20.0)}


# --- daily limits: at most 3 trades, stop at +$300 or -$150, checked when a trade closes

LOSS_DAY = ib_rows() + [[110, 126, 108, 125], [125, 126, 100, 101], [101, 102, 100, 101]]


def test_one_small_loss_does_not_end_the_day():
    s = evaluate(frame(LOSS_DAY), Params(tp=30, sl=20, contracts=3))
    assert len(s.closed) == 1 and not s.done_for_day and s.new_signal is not None


def test_a_loss_past_the_limit_ends_the_day_with_no_new_signal():
    s = evaluate(frame(LOSS_DAY), Params(tp=30, sl=20, contracts=3, daily_loss=100))
    assert len(s.closed) == 1 and s.done_for_day and s.new_signal is None


def test_two_20_point_losses_on_3_mnq_end_the_day_past_the_limit():
    rows = LOSS_DAY + [[101, 122, 100, 121], [121, 122, 110, 111], [111, 112, 110, 111]]
    p = Params(tp=30, sl=20, contracts=3)
    s = evaluate(frame(rows), p)
    net = sum((x.points - 2 * p.cost_points_per_side) * p.point_value * p.contracts for x in s.closed)
    assert len(s.closed) == 2 and net == pytest.approx(-253.32) and s.done_for_day and s.new_signal is None


def test_run_day_never_trades_past_3_and_can_reach_3():
    p = Params(tp=30, sl=20, contracts=1)
    counts = set()
    for seed in range(200):
        rng = np.random.default_rng(seed)
        c = 20000 + np.cumsum(rng.normal(0, 14, 78))
        o = np.concatenate([[20000.0], c[:-1]])
        rows = np.column_stack([o, np.maximum(o, c) + 3, np.minimum(o, c) - 3, c])
        counts.add(len(run_day(frame(rows.tolist()), [], {"breakout", "fade"}, p)[0]))
    assert max(counts) == 3


def test_rules_are_3_trades_plus_300_minus_150():
    p = Params()
    assert (p.max_trades, p.daily_goal, p.daily_loss) == (3, 300.0, 150.0)
