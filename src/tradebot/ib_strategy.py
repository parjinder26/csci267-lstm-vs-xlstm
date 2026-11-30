"""Rule-based Initial Balance + supply/demand day-trading backtest. Backtest-only: places no orders.

Initial Balance (IB): high and low of 09:30-10:30 New York time.
Setups, checked on completed 5-minute bars from 10:30 to the last-entry time:
  * breakout: a bar closes outside the IB. Enter in that direction at the next bar's open.
  * fade: price has closed outside the IB and then a bar closes back inside. Enter toward the range.
  * zone: price makes the first touch of a fresh supply or demand zone. Enter at the zone edge.
Supply/demand zones come from 15-minute bars: a base of 1-3 small bars followed by a strong move away.
A zone exists only once that move has finished, so it can never use later prices.

A 5-minute bar can touch both the stop and the target and the order inside the bar is unknown, so every
result is computed twice: stop_first (worst case) and target_first (best case). The truth lies between.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import time as dtime
from pathlib import Path

import numpy as np
import pandas as pd

from .futures_bot import prop_sim
from .futures_data import clean_bars, load_bars, quarantine_days
from .portfolio import block_bootstrap_ci

SESSION_OPEN, IB_END, SESSION_END = dtime(9, 30), dtime(10, 30), dtime(16, 0)
NEUTRAL_RNG = np.random.default_rng(0)


@dataclass(frozen=True)
class Params:
    tp: float = 30.0
    sl: float = 20.0
    contracts: int = 5
    point_value: float = 2.0
    cost_points_per_side: float = 0.555
    last_entry: dtime = dtime(15, 30)
    max_trades: int = 3
    daily_goal: float = 300.0   # stop for the day once closed net profit reaches this
    daily_loss: float = 150.0   # stop for the day once closed net loss reaches this
    mode: str = "stop_first"
    runner: bool = False  # after the target is hit, move the stop to the target and keep the trade open


@dataclass
class Zone:
    kind: str          # "demand" or "supply"
    low: float
    high: float
    available: pd.Timestamp  # first moment the zone may be used
    touched: bool = False


@dataclass
class Trade:
    day: pd.Timestamp
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    setup: str
    side: int
    entry: float
    exit: float
    points: float
    reason: str
    ambiguous: bool


def find_zones(bars15: pd.DataFrame, atr_n=14, base_max_atr=0.6, impulse_atr=1.5, impulse_bars=3, max_base=3) -> list[Zone]:
    """Base-then-impulse zones. Rally away = demand, drop away = supply. Zone = the base's full range."""
    h, l, c, o = (bars15[k].to_numpy() for k in ("high", "low", "close", "open"))
    prev = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum.reduce([h - l, np.abs(h - prev), np.abs(l - prev)])
    atr = pd.Series(tr).rolling(atr_n).mean().to_numpy()
    idx = bars15.index
    zones: list[Zone] = []
    i = atr_n
    n = len(c)
    while i < n - 1:
        a = atr[i]
        if not np.isfinite(a) or h[i] - l[i] > base_max_atr * a:
            i += 1
            continue
        end = i
        while end + 1 < n and end - i + 1 < max_base and h[end + 1] - l[end + 1] <= base_max_atr * a:
            end += 1
        lo, hi = l[i : end + 1].min(), h[i : end + 1].max()
        found = False
        for k in range(end + 1, min(end + 1 + impulse_bars, n)):
            if c[k] - hi >= impulse_atr * a:
                kind = "demand"
            elif lo - c[k] >= impulse_atr * a:
                kind = "supply"
            else:
                continue
            # Available from the close of bar k, which is the open time of the next 15-minute bar.
            zones.append(Zone(kind, float(lo), float(hi), idx[k] + pd.Timedelta(minutes=15)))
            i, found = k + 1, True
            break
        if not found:
            i = end + 1
    return zones


def simulate_exit(o, h, l, c, start: int, entry: float, side: int, p: Params, same_bar_entry=False):
    """Walk bars from `start` to the end of the arrays. Returns (exit price, index, reason, ambiguous)."""
    stop = entry - side * p.sl
    target = entry + side * p.tp
    ambiguous = False
    armed = False  # runner only: the target was hit, so the stop now sits at the target
    for j in range(start, len(c)):
        if armed:
            if side * (o[j] - target) <= 0:
                return o[j], j, "target", ambiguous
            if (l[j] <= target) if side > 0 else (h[j] >= target):
                return target, j, "target", ambiguous
            continue
        if j > start or same_bar_entry is False:
            # A gap through the stop at the open fills at the open, which is worse than the stop.
            if side * (o[j] - stop) <= 0:
                return o[j], j, "stop", ambiguous
            if side * (o[j] - target) >= 0:
                if not p.runner:
                    return target, j, "target", ambiguous
                armed = True
                if (l[j] <= target) if side > 0 else (h[j] >= target):
                    return target, j, "target", ambiguous
                continue
        hit_stop = l[j] <= stop if side > 0 else h[j] >= stop
        hit_target = h[j] >= target if side > 0 else l[j] <= target
        if hit_stop and hit_target:
            ambiguous = True
            if p.mode == "neutral":
                # No drift assumed: price reaches the target first with probability sl / (tp + sl).
                won = NEUTRAL_RNG.random() < p.sl / (p.tp + p.sl)
                return (target, j, "target", True) if won else (stop, j, "stop", True)
            if p.mode == "stop_first":
                return stop, j, "stop", True
            return target, j, "target", True
        if hit_stop:
            return stop, j, "stop", ambiguous
        if hit_target:
            # A candle can't show whether price dipped back to the target after crossing it. stop_first assumes it did,
            # so the worst case takes the target only. The other modes keep the trade running if the candle closed beyond it.
            if p.runner and p.mode != "stop_first" and side * (c[j] - target) > 0:
                armed = True
                continue
            return target, j, "target", ambiguous
    return c[-1], len(c) - 1, "runner" if armed else "close", ambiguous


def blocked_by_zone(zones, now, entry, side, tp) -> bool:
    """A breakout is skipped when a fresh opposing zone sits between entry and its target."""
    for z in zones:
        if z.available > now or z.touched:
            continue
        if side > 0 and z.kind == "supply" and entry <= z.low <= entry + tp:
            return True
        if side < 0 and z.kind == "demand" and entry - tp <= z.high <= entry:
            return True
    return False


def zone_confirms_fade(zones, now, level, side, tolerance=20.0) -> bool:
    """A fade qualifies only if a fresh zone of the right type overlaps the IB level it is fading."""
    want = "supply" if side < 0 else "demand"
    return any(z.kind == want and z.available <= now and not z.touched
               and z.low - tolerance <= level <= z.high + tolerance for z in zones)


def run_day(day_bars: pd.DataFrame, zones: list[Zone], setups: set, p: Params, use_filter=False, confirm_fade=False, min_ib_bars=8):
    t = day_bars.index
    times = np.array([x.time() for x in t])
    ib = day_bars[(times >= SESSION_OPEN) & (times < IB_END)]
    if len(ib) < min_ib_bars:
        return [], None
    ibh, ibl = ib["high"].max(), ib["low"].min()
    rth = day_bars[(times >= SESSION_OPEN) & (times < SESSION_END)]
    o, h, l, c = (rth[k].to_numpy() for k in ("open", "high", "low", "close"))
    rt = rth.index
    start = int(np.searchsorted(rt, ib.index[-1])) + 1
    zones = [Zone(z.kind, z.low, z.high, z.available, z.touched) for z in zones]
    # Zones touched before the IB ended are no longer fresh.
    for z in zones:
        seen = rth.iloc[:start]
        seen = seen[seen.index >= z.available]
        if len(seen) and ((seen["low"] <= z.high) & (seen["high"] >= z.low)).any():
            z.touched = True
    trades: list[Trade] = []
    broke_up = broke_down = False
    used = set()
    k = start
    day_points = 0.0
    while k < len(c) - 1 and len(trades) < p.max_trades:
        now = rt[k] + (rt[k] - rt[k - 1])  # this bar's closing moment
        side, setup, entry, entry_i, same_bar = 0, "", None, None, False
        in_time = rt[k + 1].time() <= p.last_entry

        if in_time and "zone" in setups:
            for z in zones:
                if z.touched or z.available > rt[k]:
                    continue
                if l[k] <= z.high and h[k] >= z.low:
                    z.touched = True
                    if ("zone", id(z)) in used:
                        continue
                    used.add(("zone", id(z)))
                    side = 1 if z.kind == "demand" else -1
                    came_from_outside = o[k] > z.high if side > 0 else o[k] < z.low
                    if came_from_outside:
                        setup, entry, entry_i, same_bar = "zone", (z.high if side > 0 else z.low), k, True
                        break
                    side = 0
        else:
            for z in zones:
                if not z.touched and z.available <= rt[k] and l[k] <= z.high and h[k] >= z.low:
                    z.touched = True

        if side == 0 and in_time:
            if "breakout" in setups and c[k] > ibh and not broke_up and "b+" not in used:
                side, setup = 1, "breakout"
                used.add("b+")
            elif "breakout" in setups and c[k] < ibl and not broke_down and "b-" not in used:
                side, setup = -1, "breakout"
                used.add("b-")
            elif "fade" in setups and broke_up and c[k] < ibh and "f-" not in used:
                side, setup = -1, "fade"
                used.add("f-")
            elif "fade" in setups and broke_down and c[k] > ibl and "f+" not in used:
                side, setup = 1, "fade"
                used.add("f+")
            if setup in ("breakout", "fade"):
                entry, entry_i = o[k + 1], k + 1
                if setup == "breakout" and use_filter and blocked_by_zone(zones, now, entry, side, p.tp):
                    side, setup = 0, ""
                elif setup == "fade" and confirm_fade and not zone_confirms_fade(zones, now, ibh if side < 0 else ibl, side):
                    side, setup = 0, ""
        broke_up = broke_up or c[k] > ibh
        broke_down = broke_down or c[k] < ibl
        if side == 0:
            k += 1
            continue
        px, j, reason, amb = simulate_exit(o, h, l, c, entry_i, entry, side, p, same_bar)
        pts = side * (px - entry)
        trades.append(Trade(pd.Timestamp(rt[0].date()), rt[entry_i], rt[j], setup, side, float(entry), float(px), float(pts), reason, amb))
        day_points += pts - 2 * p.cost_points_per_side
        day_usd = day_points * p.point_value * p.contracts
        if day_usd >= p.daily_goal or day_usd <= -p.daily_loss:
            break
        for b in range(k + 1, j + 1):  # keep the break state current while the trade was open
            broke_up = broke_up or c[b] > ibh
            broke_down = broke_down or c[b] < ibl
        k = max(j, k) + 1
    profile = {"ibh": ibh, "ibl": ibl, "ib_range": ibh - ibl}
    after = rth.iloc[start:]
    up, down = (after["high"] > ibh).any(), (after["low"] < ibl).any()
    profile["type"] = "both_sides" if up and down else "one_side" if up or down else "inside"
    return trades, profile


# The finalists, frozen on 2026-11-05. Target and stop in points. Do not change these based on later results.
FINALISTS = {"60/30": (60.0, 30.0), "60/40": (60.0, 40.0), "30/20": (30.0, 20.0)}
# Added 2026-11-05, before any new-days session. 3:1. When the target is hit, the stop moves to the target and the trade keeps running.
RUNNERS = {"60/20 move stop": (60.0, 20.0), "120/40 move stop": (120.0, 40.0)}


VARIANTS = {
    "breakout": dict(setups={"breakout"}),
    "breakout+zone_filter": dict(setups={"breakout"}, use_filter=True),
    "range_fade": dict(setups={"fade"}),
    "range_fade+zone_confirm": dict(setups={"fade"}, confirm_fade=True),
    "breakout_and_fade": dict(setups={"breakout", "fade"}),
    "breakout_and_fade+zones": dict(setups={"breakout", "fade"}, use_filter=True, confirm_fade=True),
    "zone_retest": dict(setups={"zone"}),
    "all_three": dict(setups={"breakout", "fade", "zone"}, use_filter=True, confirm_fade=True),
}


def run_all(bars: pd.DataFrame, zones_all, skip, p: Params, **variant):
    trades, profiles = [], []
    for day, g in bars.groupby(bars.index.normalize()):
        if day.date() in skip or day.weekday() >= 5:
            continue
        zones = [z for z in zones_all if z.available.normalize() >= day - pd.Timedelta(days=10) and z.available <= day + pd.Timedelta(hours=16)]
        tr, prof = run_day(g, zones, p=p, **variant)
        trades += tr
        if prof:
            profiles.append({"day": day, **prof})
    return trades, pd.DataFrame(profiles)


def to_results(trades: list[Trade], p: Params) -> pd.DataFrame:
    """Per-trade dollars in the format prop_sim expects. worst = the stop, or more if a gap filled beyond it."""
    usd = p.point_value * p.contracts
    rows = [{"time": t.entry_time, "gross": t.points * usd, "cost": 2 * p.cost_points_per_side * usd,
             "worst": min(t.points, -p.sl if t.reason not in ("target", "runner") else 0.0) * usd, "sides": 2 * p.contracts, "position": t.side} for t in trades]
    if not rows:
        return pd.DataFrame(columns=["gross", "cost", "worst", "sides", "position", "net"], index=pd.DatetimeIndex([]))
    r = pd.DataFrame(rows).set_index("time")
    r["net"] = r["gross"] - r["cost"]
    return r


def summarize(trades, all_days, p: Params) -> dict:
    if not trades:
        return {"trades": 0, "net_usd": 0.0}
    r = to_results(trades, p)
    day = r["net"].groupby(r.index.normalize()).sum().reindex(all_days, fill_value=0.0)
    eq = day.cumsum()
    wins = sum(t.reason == "target" for t in trades)
    out = {"trades": len(trades), "win_rate": np.mean([t.points > 0 for t in trades]), "targets_hit": wins / len(trades),
           "net_usd": r["net"].sum(), "usd_per_trade": r["net"].mean(), "usd_per_day": day.mean(),
           "max_dd_usd": (eq - eq.cummax().clip(lower=0)).min(), "ambiguous_share": np.mean([t.ambiguous for t in trades])}
    out.update({k: v for k, v in prop_sim(r, 3000, 2000, 1000).items() if k != "prop_open_balance"})
    return out


def random_direction_pvalue(bars, trades, p: Params, sims=2000, seed=0) -> tuple[float, float]:
    """Same entry times and exits, random direction. Returns (mean net $, share of random runs at or above actual)."""
    if not trades:
        return float("nan"), float("nan")
    usd = p.point_value * p.contracts
    cost = 2 * p.cost_points_per_side * usd
    same, opp = [], []
    for t in trades:
        g = bars.loc[str(t.day.date())]
        g = g[(g.index >= t.entry_time) & (np.array([x.time() < SESSION_END for x in g.index]))]
        o, h, l, c = (g[k].to_numpy() for k in ("open", "high", "low", "close"))
        same.append(t.points * usd - cost)
        same_bar = t.setup == "zone"
        px, _, _, _ = simulate_exit(o, h, l, c, 0, t.entry, -t.side, p, same_bar)
        opp.append(-t.side * (px - t.entry) * usd - cost)
    same, opp = np.array(same), np.array(opp)
    rng = np.random.default_rng(seed)
    pick = rng.random((sims, len(same))) < 0.5
    totals = np.where(pick, same, opp).sum(axis=1)
    return float(totals.mean()), float((totals >= same.sum()).mean())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="NQ=F")
    ap.add_argument("--cache", default="data/raw")
    ap.add_argument("--end", default="2026-11-06")
    ap.add_argument("--out", default="reports/ib_strategy")
    ap.add_argument("--contracts", type=int, default=5)
    args = ap.parse_args(argv)
    raw = load_bars(args.symbol, "5m", args.cache, args.end)
    bars, report = clean_bars(raw, 5)
    skip = quarantine_days(report)
    bars15 = bars.resample("15min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    zones = find_zones(bars15)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{args.symbol} 5m: {bars.index[0]} .. {bars.index[-1]}, repairs {len(report['bad_prints'])}+{len(report['rolls'])}, "
          f"skipped days {sorted(map(str, skip))}, zones {len(zones)}")

    base = Params(contracts=args.contracts)
    _, profile = run_all(bars, zones, skip, base, setups={"breakout"})
    days = pd.DatetimeIndex(profile["day"])
    print(f"\nSessions {len(profile)}. IB range median {profile['ib_range'].median():.0f} pts (min {profile['ib_range'].min():.0f}, max {profile['ib_range'].max():.0f})")
    print("Day types after the IB:", profile["type"].value_counts().to_dict())
    rng5 = (bars["high"] - bars["low"])
    tt = np.array([x.time() for x in bars.index])
    print(f"Median 5-minute bar range after 10:30: {rng5[(tt >= IB_END) & (tt < SESSION_END)].median():.1f} pts")

    grid = [(30, 10), (30, 15), (30, 20), (30, 30), (30, 45), (60, 30)]
    rows = []
    for name, v in VARIANTS.items():
        for tp, sl in grid:
            for mode in ("stop_first", "target_first"):
                p = Params(tp=tp, sl=sl, contracts=args.contracts, mode=mode)
                tr, _ = run_all(bars, zones, skip, p, **v)
                s = summarize(tr, days, p)
                row = {"variant": name, "tp": tp, "sl": sl, "mode": mode, **s}
                if mode == "stop_first" and tr:
                    r = to_results(tr, p)
                    day = r["net"].groupby(r.index.normalize()).sum().reindex(days, fill_value=0.0)
                    mid = len(days) // 2
                    row["first_half"], row["second_half"] = day.iloc[:mid].sum(), day.iloc[mid:].sum()
                    row["rand_mean"], row["rand_share_ge"] = random_direction_pvalue(bars, tr, p)
                    lo, hi = block_bootstrap_ci(day.to_numpy(), block=3)
                    row["usd_per_day_lo95"], row["usd_per_day_hi95"] = lo / 252, hi / 252
                rows.append(row)
    tbl = pd.DataFrame(rows)
    tbl.to_csv(out / "grid.csv", index=False)
    profile.to_csv(out / "day_profile.csv", index=False)
    pd.set_option("display.width", 240, "display.max_columns", 40, "display.max_rows", 200)
    worst = tbl[tbl["mode"] == "stop_first"].set_index(["variant", "tp", "sl"])
    best = tbl[tbl["mode"] == "target_first"].set_index(["variant", "tp", "sl"])
    show = worst[["trades", "win_rate", "net_usd", "usd_per_day", "usd_per_day_lo95", "usd_per_day_hi95", "max_dd_usd", "ambiguous_share",
                  "first_half", "second_half", "rand_mean", "rand_share_ge", "prop_passed", "prop_failed"]].copy()
    show.insert(3, "net_if_target_first", best["net_usd"])
    print("\nNet results, stop assumed first when a bar hits both (worst case); net_if_target_first is the best case:")
    print(show.round(2).to_string())
    return tbl


if __name__ == "__main__":
    main()
