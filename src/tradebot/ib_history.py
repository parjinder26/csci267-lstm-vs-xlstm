"""Tests the Initial Balance idea on about two years of free QQQ hourly bars, converted to NQ points.

QQQ hourly bars start at 09:30, so the first bar is the true IB. Each day is scaled by that day's NQ/QQQ
close ratio. This differs from the 5-minute rules in one way that matters: signals use hourly closes, so
entries are later, and a 30-point target or 20-point stop can be touched many times inside one hour.
It therefore answers "does the direction hold up?" better than "what exactly would the 30/20 exits earn?".
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .ib_strategy import SESSION_END, SESSION_OPEN, Params, prop_sim, random_direction_pvalue, run_day, summarize, to_results
from .portfolio import block_bootstrap_ci

USED_TO_CHOOSE_RULES_FROM = pd.Timestamp("2026-08-27")
HOLD_TO_CLOSE = 1e9


def load(cache_end="2026-11-06") -> pd.DataFrame:
    import yfinance as yf

    q = yf.Ticker("QQQ").history(period="730d", interval="60m", auto_adjust=False)
    q.index = q.index.tz_convert("America/New_York").tz_localize(None)
    q.columns = [c.lower() for c in q.columns]
    q = q[["open", "high", "low", "close", "volume"]]
    q = q[q.index < pd.Timestamp(cache_end)]
    d_q = yf.Ticker("QQQ").history(period="5y", auto_adjust=False)["Close"]
    d_n = yf.Ticker("NQ=F").history(period="5y", auto_adjust=False)["Close"]
    d_q.index, d_n.index = d_q.index.tz_localize(None).normalize(), d_n.index.tz_localize(None).normalize()
    # Yesterday's ratio, so scaling a day never uses that day's close.
    ratio = (d_n / d_q).dropna().shift(1).reindex(q.index.normalize(), method="ffill").to_numpy()
    for c in ("open", "high", "low", "close"):
        q[c] = q[c] * ratio
    return q.dropna()


def run(bars: pd.DataFrame, p: Params, setups):
    trades, profiles = [], []
    for day, g in bars.groupby(bars.index.normalize()):
        t = np.array([x.time() for x in g.index])
        g = g[(t >= SESSION_OPEN) & (t < SESSION_END)]
        if len(g) < 6 or g.index[0].time() != SESSION_OPEN:
            continue
        tr, prof = run_day(g, [], setups, p, min_ib_bars=1)
        trades += tr
        if prof:
            profiles.append({"day": day, **prof})
    return trades, pd.DataFrame(profiles)


def report(name, bars, p, setups, days):
    tr, _ = run(bars, p, setups)
    s = summarize(tr, days, p)
    r = to_results(tr, p)
    day = r["net"].groupby(r.index.normalize()).sum().reindex(days, fill_value=0.0)
    lo, hi = block_bootstrap_ci(day.to_numpy(), block=5)
    rm, share = random_direction_pvalue(bars, tr, p)
    yr = day.groupby(day.index.year).sum().round(0).to_dict()
    print(f"{name:<42} trades {s['trades']:>4} win {s['win_rate']:.0%} net ${s['net_usd']:>8,.0f} $/day {s['usd_per_day']:>6.1f} "
          f"[{lo / 252:>6.1f},{hi / 252:>6.1f}] maxDD ${s['max_dd_usd']:>8,.0f} both-hit {s['ambiguous_share']:.0%} "
          f"random avg ${rm:>8,.0f} random>=actual {share:.0%} prop {s.get('prop_passed')}/{s.get('prop_failed')} by year {yr}")


def exit_study(bars, days, contracts, seeds=40, pairs=((30, 20), (30, 30), (60, 30), (60, 40), (100, 50), (100, 60), (150, 100))):
    """Stop and target applied to every setup. Bars that hit both use neutral odds, averaged over many runs."""
    from . import ib_strategy as st

    print(f"\nStop and target on every trade, {len(days)} sessions, {contracts} MNQ. Bars hitting both use neutral odds, {seeds} runs averaged.")
    print(f"{'setups':<15}{'target/stop':>12}{'trades':>8}{'win':>7}{'need':>7}{'net $':>10}{'$/day':>8}{'95% $/day':>18}{'maxDD $':>10}{'both-hit':>9}{'random $':>10}{'rand>=':>7}{'Top pass/fail':>14}")
    for setups, name in (({"breakout", "fade"}, "breakout+fade"), ({"breakout"}, "breakout"), ({"fade"}, "fade")):
        for tp, sl in pairs:
            nets, wins, counts, amb, dds, rnd, share, passed, failed, daily = [], [], [], [], [], [], [], [], [], []
            for seed in range(seeds):
                st.NEUTRAL_RNG = np.random.default_rng(seed)
                p = Params(tp=tp, sl=sl, contracts=contracts, mode="neutral")
                tr, _ = run(bars, p, setups)
                r = to_results(tr, p)
                d = r["net"].groupby(r.index.normalize()).sum().reindex(days, fill_value=0.0)
                eq = d.cumsum()
                nets.append(r["net"].sum())
                wins.append(np.mean([t.points > 0 for t in tr]))
                counts.append(len(tr))
                amb.append(np.mean([t.ambiguous for t in tr]))
                dds.append((eq - eq.cummax().clip(lower=0)).min())
                daily.append(d.to_numpy())
                ps = prop_sim(r, 3000, 2000, 1000)
                passed.append(ps["prop_passed"])
                failed.append(ps["prop_failed"])
                if seed < 10:
                    m, sh = random_direction_pvalue(bars, tr, p, sims=500, seed=seed)
                    rnd.append(m)
                    share.append(sh)
            lo, hi = block_bootstrap_ci(np.mean(daily, axis=0), block=5)
            need = (sl + 2 * Params().cost_points_per_side) / (tp + sl)
            print(f"{name:<15}{tp:>7}/{sl:<4}{np.mean(counts):>8.0f}{np.mean(wins):>7.0%}{need:>7.0%}{np.mean(nets):>10,.0f}{np.mean(nets) / len(days):>8.1f}"
                  f"{f'[{lo / 252:.1f}, {hi / 252:.1f}]':>18}{np.mean(dds):>10,.0f}{np.mean(amb):>9.0%}{np.mean(rnd):>10,.0f}{np.mean(share):>7.0%}{f'{np.mean(passed):.1f}/{np.mean(failed):.1f}':>14}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contracts", type=int, default=5)
    ap.add_argument("--exits", action="store_true", help="test stops and targets on every trade")
    ap.add_argument("--pairs", help="target/stop pairs in points, for example 30/60,40/60")
    args = ap.parse_args()
    all_bars = load()
    fresh = all_bars[all_bars.index < USED_TO_CHOOSE_RULES_FROM]
    if args.exits:
        _, prof = run(fresh, Params(), {"breakout"})
        kw = {"pairs": [tuple(float(x) for x in pair.split("/")) for pair in args.pairs.split(",")]} if args.pairs else {}
        exit_study(fresh, pd.DatetimeIndex(prof["day"]), args.contracts, **kw)
        return
    print(f"QQQ hourly as NQ points: {all_bars.index[0]} .. {all_bars.index[-1]}. Unused by rule selection: up to {USED_TO_CHOOSE_RULES_FROM.date()}")
    for label, bars in (("Days NOT used to choose the rules", fresh), ("All days", all_bars)):
        _, prof = run(bars, Params(), {"breakout"})
        days = pd.DatetimeIndex(prof["day"])
        share = prof["type"].value_counts(normalize=True).round(3).to_dict()
        print(f"\n{label}: {len(days)} sessions. IB range median {prof['ib_range'].median():.0f} pts. Day types: {share}")
        for setups, sname in (({"breakout", "fade"}, "breakout+fade"), ({"breakout"}, "breakout only"), ({"fade"}, "fade only")):
            hold = Params(tp=HOLD_TO_CLOSE, sl=HOLD_TO_CLOSE, contracts=args.contracts, daily_goal=1e12, max_trades=1)
            report(f"{sname}: first signal, hold to 4pm", bars, hold, setups, days)
        for mode in ("stop_first", "target_first"):
            report(f"breakout+fade 30/20 {mode}", bars, Params(tp=30, sl=20, contracts=args.contracts, mode=mode), {"breakout", "fade"}, days)


if __name__ == "__main__":
    main()
