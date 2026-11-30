"""Scores the frozen rules on days after they were frozen. No account needed, and it places no orders.

    .venv/bin/python -m tradebot.ib_forward

Run it after the close on any day. It downloads the newest free bars, then simulates the rules from
2026-11-06 onward. Those days played no part in choosing the rules, which makes this a fairer test than
the backtest. It cannot show real fills or live data lag.
"""
from __future__ import annotations

import argparse

import pandas as pd

from .futures_data import clean_bars, load_bars, quarantine_days, refresh
from .ib_strategy import FINALISTS, RUNNERS, Params, Trade, prop_sim, run_all, to_results
from .popular_strategies import FIRST_CANDLE, first_candle_results, first_candle_trade, sessions

FROZEN_ON = "2026-11-06"  # first day after the rules were frozen
NOT_SIGNIFICANT_BELOW = 100  # trades; fewer than this says little


def score(bars: pd.DataFrame, skip: set, start: str, contracts: int, mode: str, tp: float, sl: float, runner: bool = False) -> tuple[list[Trade], pd.DataFrame, int]:
    p = Params(tp=tp, sl=sl, contracts=contracts, mode=mode, runner=runner)
    # Whole sessions only, so an unfinished day can never be scored.
    period = bars[bars.index >= pd.Timestamp(start)]
    trades, profile = run_all(period, [], skip, p, setups={"breakout", "fade"})
    return trades, to_results(trades, p), len(profile)


def score_first_candle(bars: pd.DataFrame, skip: set, start: str, exits, contracts: int, mode: str, runner: bool = False):
    days = sessions(bars[bars.index >= pd.Timestamp(start)], skip, min_bars=30)
    trades = [t for t in (first_candle_trade(g, exits, contracts, mode, runner) for _, g in sorted(days.items())) if t]
    return trades, first_candle_results(trades, contracts), len(days)


def report_case(label, tr, r) -> None:
    if not tr:
        print(f"{label}: no trades")
        return
    day = r["net"].groupby(r.index.normalize()).sum()
    eq = day.cumsum()
    dd = (eq - eq.cummax().clip(lower=0)).min()
    ps = prop_sim(r, 3000, 2000, 1000)
    print(f"{label}: {len(tr)} trades, win rate {(r['net'] > 0).mean():.0%}, net ${r['net'].sum():,.0f}, "
          f"worst day ${day.min():,.0f}, max drawdown ${dd:,.0f}, Topstep sim {ps['prop_passed']} passed / {ps['prop_failed']} failed")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="NQ=F")
    ap.add_argument("--cache", default="data/raw")
    ap.add_argument("--start", default=FROZEN_ON)
    ap.add_argument("--contracts", type=int, default=3)
    ap.add_argument("--no-refresh", action="store_true")
    ap.add_argument("--trades", action="store_true", help="list every trade")
    args = ap.parse_args(argv)
    if not args.no_refresh:
        refresh(args.symbol, "5m", args.cache)
    raw = load_bars(args.symbol, "5m", args.cache)
    # Today is left out until the session has finished, so a partial day is never scored.
    now = pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    cutoff = now.normalize() if now.hour < 17 else now.normalize() + pd.Timedelta(days=1)
    bars, report = clean_bars(raw[raw.index < cutoff], 5)
    skip = quarantine_days(report)
    print(f"Frozen rules from {args.start}: breakout + range fade, {args.contracts} MNQ, target/stop finalists {list(FINALISTS) + list(RUNNERS)}; plus {list(FIRST_CANDLE)}")
    versions = [(n, *v, False) for n, v in FINALISTS.items()] + [(n, *v, True) for n, v in RUNNERS.items()]
    for name, tp, sl, runner in versions:
        worst, r_worst, sessions = score(bars, skip, args.start, args.contracts, "stop_first", tp, sl, runner)
        if sessions == 0:
            print("No finished trading sessions in this period yet. Run this again after the next close.")
            return
        best, r_best, _ = score(bars, skip, args.start, args.contracts, "target_first", tp, sl, runner)
        print(f"\n=== Target {tp:g} / stop {sl:g}{', stop moves to target' if runner else ''} ({sessions} sessions) ===")
        report_case("Worst case", worst, r_worst)
        report_case("Best case", best, r_best)
        if len(worst) < NOT_SIGNIFICANT_BELOW:
            print(f"Only {len(worst)} trades so far. Aim for at least {NOT_SIGNIFICANT_BELOW} before trusting this.")
        if args.trades:
            for t, net in zip(worst, r_worst["net"] if len(r_worst) else []):
                print(f"  {t.entry_time:%Y-%m-%d %H:%M} {'LONG ' if t.side > 0 else 'SHORT'} {t.setup:<8} entry {t.entry:,.2f} -> {t.reason:<6} net ${net:,.0f}{' (bar hit both)' if t.ambiguous else ''}")

    for name, cfg in FIRST_CANDLE.items():
        worst, r_worst, n_days = score_first_candle(bars, skip, args.start, cfg["exits"], cfg["contracts"], "stop_first", cfg["runner"])
        best, r_best, _ = score_first_candle(bars, skip, args.start, cfg["exits"], cfg["contracts"], "target_first", cfg["runner"])
        print(f"\n=== {name} ({n_days} sessions) ===")
        report_case("Worst case", worst, r_worst)
        report_case("Best case", best, r_best)
        if len(worst) < NOT_SIGNIFICANT_BELOW:
            print(f"Only {len(worst)} trades so far. Aim for at least {NOT_SIGNIFICANT_BELOW} before trusting this.")
        if args.trades:
            for t, net in zip(worst, r_worst["net"] if len(r_worst) else []):
                print(f"  {t.entry_time:%Y-%m-%d %H:%M} {'LONG ' if t.side > 0 else 'SHORT'} entry {t.entry:,.2f} -> {t.reason:<6} net ${net:,.0f}{' (bar hit both)' if t.ambiguous else ''}")


if __name__ == "__main__":
    main()
