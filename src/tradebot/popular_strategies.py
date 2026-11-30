"""Popular day-trading strategies, tested with the same costs and size on the same data.

Every decision uses completed bars only and fills at the next bar's open. A zone touch never fills inside the
touching bar, because a single candle cannot show whether a price was reached before or after the touch.
Sources of the rules: Zarattini & Aziz (first-candle ORB, VWAP trend), Zarattini, Aziz & Barbon (noise-boundary
momentum). Order blocks and fair value gaps follow the common retail definitions. Position size here is a fixed
5 MNQ, not the papers' risk-based or leveraged sizing, so results are not comparable with their headline returns.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import ib_strategy as st
from .futures_data import clean_bars, load_bars, quarantine_days
from .ib_strategy import SESSION_END, SESSION_OPEN, Params
from .portfolio import block_bootstrap_ci


@dataclass
class T:
    entry_time: pd.Timestamp
    side: int
    entry: float
    exit: float
    ambiguous: bool = False
    reason: str = ""
    tp: float | None = None
    sl: float | None = None
    setup: str = ""

    @property
    def points(self) -> float:
        return self.side * (self.exit - self.entry)


def _arrays(g):
    return tuple(g[k].to_numpy() for k in ("open", "high", "low", "close"))


def _vwap(g):
    v = g["volume"].to_numpy(dtype=float)
    typ = ((g["high"] + g["low"] + g["close"]) / 3).to_numpy()
    if v.sum() <= 0:
        v = np.ones(len(g))
    return np.cumsum(typ * v) / np.maximum(np.cumsum(v), 1e-9)


def _exit(o, h, l, c, i, side, p):
    px, j, _, amb = st.simulate_exit(o, h, l, c, i, o[i], side, p, False)
    return px, j, amb


def first_candle_orb(g, bars_in_first=1, r_multiple=10.0, p=None, **_):
    """Trade the first candle's direction at the next open. Stop at its far end, target 10x the risk, else the close."""
    o, h, l, c = _arrays(g)
    i = bars_in_first
    if len(c) <= i:
        return []
    hi, lo, op, cl = h[:i].max(), l[:i].min(), o[0], c[i - 1]
    if cl == op:
        return []
    side = 1 if cl > op else -1
    entry = o[i]
    risk = entry - lo if side > 0 else hi - entry
    if risk <= 0:
        return []
    q = Params(tp=r_multiple * risk, sl=risk, contracts=p.contracts, mode=p.mode)
    px, _, amb = _exit(o, h, l, c, i, side, q)
    return [T(g.index[i], side, entry, px, amb)]


# Added to the new-days test on 2026-11-05, before any of those days existed. Do not change these based on later results.
# (target, stop) in points. runner = when the target is hit, the stop moves to the target and the trade keeps running.
FIRST_CANDLE = {
    "first candle, 60/20 move stop, 3 MNQ": dict(exits=(60.0, 20.0), contracts=3, runner=True),
    "first candle, 60/30, 3 MNQ": dict(exits=(60.0, 30.0), contracts=3, runner=False),
}


def first_candle_trade(g, exits=None, contracts=1, mode="stop_first", runner=False) -> T | None:
    """Trade the first candle's direction at the next open. One trade a day."""
    o, h, l, c = _arrays(g)
    if len(c) < 2 or c[0] == o[0]:
        return None
    side = 1 if c[0] > o[0] else -1
    entry = o[1]
    if exits:
        tp, sl = exits
    else:
        sl = entry - l[0] if side > 0 else h[0] - entry
        if sl <= 0:  # the second bar opened beyond the stop, so there is no valid trade
            return None
        tp = 10.0 * sl
    q = Params(tp=tp, sl=sl, contracts=contracts, mode=mode, runner=runner)
    px, _, reason, amb = st.simulate_exit(o, h, l, c, 1, entry, side, q, False)
    return T(g.index[1], side, entry, px, amb, reason, tp, sl, "first_candle")


def first_candle_results(trades: list[T], contracts: int) -> pd.DataFrame:
    """Per-trade dollars in the format prop_sim expects."""
    p = Params(contracts=contracts)
    usd = p.point_value * contracts
    rows = [{"time": t.entry_time, "gross": t.points * usd, "cost": 2 * p.cost_points_per_side * usd,
             "worst": min(t.points, -t.sl if t.reason not in ("target", "runner") else 0.0) * usd, "sides": 2 * contracts, "position": t.side} for t in trades]
    if not rows:
        return pd.DataFrame(columns=["gross", "cost", "worst", "sides", "position", "net"], index=pd.DatetimeIndex([]))
    r = pd.DataFrame(rows).set_index("time")
    r["net"] = r["gross"] - r["cost"]
    return r


def orb_breakout(g, range_bars=6, p=None, **_):
    """First close outside the first N bars' range, one trade, fixed target and stop."""
    o, h, l, c = _arrays(g)
    if len(c) <= range_bars + 1:
        return []
    hi, lo = h[:range_bars].max(), l[:range_bars].min()
    for k in range(range_bars, len(c) - 1):
        if g.index[k + 1].time() > p.last_entry:
            break
        side = 1 if c[k] > hi else -1 if c[k] < lo else 0
        if side:
            px, _, amb = _exit(o, h, l, c, k + 1, side, p)
            return [T(g.index[k + 1], side, o[k + 1], px, amb)]
    return []


def vwap_trend(g, p=None, **_):
    """Long above session VWAP, short below, flipping at the next open. No stop or target. Flat at the close."""
    o, _, _, c = _arrays(g)
    vw = _vwap(g)
    out, pos, start = [], 0, 0
    for k in range(len(c) - 1):
        want = 1 if c[k] > vw[k] else -1 if c[k] < vw[k] else pos
        if want != pos:
            if pos:
                out.append(T(g.index[start], pos, o[start], o[k + 1]))
            pos, start = want, k + 1
    if pos:
        out.append(T(g.index[start], pos, o[start], c[-1]))
    return out


def noise_momentum(g, sigma=None, prev_close=None, check_every=6, p=None, **_):
    """Enter when a check-time close leaves the noise band. Exit if it falls back past the band or VWAP, else at the close."""
    if sigma is None or prev_close is None or np.isnan(prev_close):
        return []
    o, _, _, c = _arrays(g)
    vw = _vwap(g)
    n = min(len(c), len(sigma))
    up = max(o[0], prev_close) * (1 + sigma[:n])
    dn = min(o[0], prev_close) * (1 - sigma[:n])
    out, pos, start = [], 0, 0
    for k in range(n - 1):
        if (k + 1) % check_every:
            continue
        if pos > 0 and c[k] < max(up[k], vw[k]) or pos < 0 and c[k] > min(dn[k], vw[k]):
            out.append(T(g.index[start], pos, o[start], o[k + 1]))
            pos = 0
        if pos == 0 and not np.isnan(up[k]):
            side = 1 if c[k] > up[k] else -1 if c[k] < dn[k] else 0
            if side and g.index[k + 1].time() <= p.last_entry:
                pos, start = side, k + 1
    if pos:
        out.append(T(g.index[start], pos, o[start], c[-1]))
    return out


def _zone_trades(g, zones_at, p, risk_reward=None):
    """zones_at[k] lists zones confirmed at bar k's close: (side, near_edge, far_edge). First touch enters at the next open."""
    o, h, l, c = _arrays(g)
    live, out, k, day_pts = [], [], 0, 0.0
    cost = 2 * p.cost_points_per_side
    goal = p.daily_goal / (p.point_value * p.contracts)
    while k < len(c) - 1 and len(out) < p.max_trades and day_pts < goal:
        side = 0
        keep = []
        for z in live:
            s, near, far = z
            touched = l[k] <= near if s > 0 else h[k] >= near
            if not touched:
                keep.append(z)
                continue
            broken = c[k] < far if s > 0 else c[k] > far
            if not broken and side == 0:
                side, stop_at = s, far
        live = keep
        live += zones_at.get(k, [])
        if side and g.index[k + 1].time() <= p.last_entry:
            q = p
            if risk_reward:
                risk = max(o[k + 1] - stop_at if side > 0 else stop_at - o[k + 1], 1.0)
                q = Params(tp=risk_reward * risk, sl=risk, contracts=p.contracts, mode=p.mode)
            px, j, amb = _exit(o, h, l, c, k + 1, side, q)
            tr = T(g.index[k + 1], side, o[k + 1], px, amb)
            out.append(tr)
            day_pts += tr.points - cost
            k = j + 1
            continue
        k += 1
    return out


def order_blocks(g, lookback=10, p=None, risk_reward=None, **_):
    """A close beyond the last `lookback` bars' extreme marks the last opposite candle as the block. Trade its first retest."""
    o, h, l, c = _arrays(g)
    zones = {}
    for k in range(lookback, len(c)):
        for side, broke in ((1, c[k] > h[k - lookback:k].max()), (-1, c[k] < l[k - lookback:k].min())):
            if not broke:
                continue
            for b in range(k - 1, max(k - lookback, -1), -1):
                if (side > 0 and c[b] < o[b]) or (side < 0 and c[b] > o[b]):
                    zones.setdefault(k, []).append((1, h[b], l[b]) if side > 0 else (-1, l[b], h[b]))
                    break
    return _zone_trades(g, zones, p, risk_reward)


def fair_value_gaps(g, min_gap=5.0, p=None, risk_reward=None, **_):
    """Three-candle gap. Trade the first return into it."""
    _, h, l, _c = _arrays(g)
    zones = {}
    for k in range(2, len(h)):
        if l[k] - h[k - 2] >= min_gap:
            zones.setdefault(k, []).append((1, l[k], h[k - 2]))
        elif l[k - 2] - h[k] >= min_gap:
            zones.setdefault(k, []).append((-1, h[k], l[k - 2]))
    return _zone_trades(g, zones, p, risk_reward)


def long_every_day(g, p=None, **_):
    """Baseline: buy the open, sell the close."""
    o, _, _, c = _arrays(g)
    return [T(g.index[0], 1, o[0], c[-1])]


def sessions(bars: pd.DataFrame, skip=frozenset(), min_bars=6) -> dict:
    out = {}
    for d, g in bars.groupby(bars.index.normalize()):
        t = np.array([x.time() for x in g.index])
        g = g[(t >= SESSION_OPEN) & (t < SESSION_END)]
        if d.date() in skip or d.weekday() >= 5 or len(g) < min_bars or g.index[0].time() != SESSION_OPEN:
            continue
        out[d] = g
    return out


def noise_inputs(days: dict, lookback=14) -> dict:
    """Each day's noise band comes from the previous 14 sessions only."""
    keys = sorted(days)
    moves = {d: np.abs(days[d]["close"].to_numpy() / days[d]["open"].iloc[0] - 1) for d in keys}
    full = max(len(v) for v in moves.values())
    out = {}
    for i, d in enumerate(keys):
        if i < lookback:
            continue
        past = np.full((lookback, full), np.nan)
        for r, x in enumerate(keys[i - lookback : i]):
            past[r, : len(moves[x])] = moves[x]
        out[d] = (np.nanmean(past, axis=0), days[keys[i - 1]]["close"].iloc[-1])
    return out


def evaluate(fn, days, p, seeds=1, needs_noise=False, **kw):
    """Fixed-size dollars per day, averaged over the random tie-breaks when mode is neutral."""
    usd = p.point_value * p.contracts
    cost = 2 * p.cost_points_per_side * usd
    idx = pd.DatetimeIndex(sorted(days))
    noise = noise_inputs(days) if needs_noise else {}
    if needs_noise:
        idx = idx[idx.isin(list(noise))]
    daily, counts, wins, amb = [], [], [], []
    for s in range(seeds):
        st.NEUTRAL_RNG = np.random.default_rng(s)
        d_net, n, w, a = [], 0, 0, 0
        for d in idx:
            extra = dict(zip(("sigma", "prev_close"), noise[d])) if needs_noise else {}
            tr = fn(days[d], p=p, **kw, **extra)
            d_net.append(sum(t.points * usd - cost for t in tr))
            n += len(tr)
            w += sum(t.points * usd - cost > 0 for t in tr)
            a += sum(t.ambiguous for t in tr)
        daily.append(d_net)
        counts.append(n)
        wins.append(w)
        amb.append(a)
    day = pd.Series(np.mean(daily, axis=0), index=idx)
    eq = day.cumsum()
    mid = len(day) // 2
    lo, hi = block_bootstrap_ci(day.to_numpy(), block=5)
    n = np.mean(counts)
    return {"sessions": len(idx), "trades": round(n), "win": np.mean(wins) / max(n, 1), "net": day.sum(), "per_day": day.mean(),
            "lo95": lo / 252, "hi95": hi / 252, "max_dd": (eq - eq.cummax().clip(lower=0)).min(), "first_half": day.iloc[:mid].sum(),
            "second_half": day.iloc[mid:].sum(), "without_best5": day.sum() - day.nlargest(5).sum(), "both_hit": np.mean(amb) / max(n, 1)}


def strategies(hourly: bool):
    fp = {"p60_30": dict(tp=60.0, sl=30.0)}
    range_bars = 1 if hourly else 6
    every = 1 if hourly else 6
    ob = {"lookback": 3 if hourly else 10}  # a session has only 7 hourly bars
    return [
        ("Long every day (baseline)", long_every_day, {}, {}, False),
        ("First-candle ORB (paper rules; first hour on hourly bars)", first_candle_orb, {}, {}, False),
        ("VWAP trend (paper rules)", vwap_trend, {}, {}, False),
        ("Noise-band momentum (paper rules)", noise_momentum, {"check_every": every}, {}, True),
        ("30-minute ORB 60/30" if not hourly else "1-hour ORB 60/30", orb_breakout, {"range_bars": range_bars}, fp["p60_30"], False),
        ("Order blocks 60/30", order_blocks, ob, fp["p60_30"], False),
        ("Order blocks 2:1 from block", order_blocks, {**ob, "risk_reward": 2.0}, {}, False),
        ("Fair value gaps 60/30", fair_value_gaps, {}, fp["p60_30"], False),
        ("Fair value gaps 2:1 from gap", fair_value_gaps, {"risk_reward": 2.0}, {}, False),
    ]


def table(days, hourly, contracts, modes, seeds):
    rows = []
    for name, fn, kw, exits, noise in strategies(hourly):
        for mode in modes:
            p = Params(contracts=contracts, mode=mode, **{"tp": 60.0, "sl": 30.0, **exits})
            rows.append({"strategy": name, "mode": mode, **evaluate(fn, days, p, seeds=seeds if mode == "neutral" else 1, needs_noise=noise, **kw)})
    return pd.DataFrame(rows)


def load_qqq_hourly(end="2026-08-27") -> pd.DataFrame:
    from .ib_history import load

    b = load()
    return b[b.index < pd.Timestamp(end)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--contracts", type=int, default=5)
    ap.add_argument("--out", default="reports/popular_strategies")
    a = ap.parse_args(argv)
    pd.set_option("display.width", 240, "display.max_columns", 30, "display.float_format", lambda x: f"{x:,.2f}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = load_bars("NQ=F", "5m", "data/raw", "2026-11-06")
    bars, rep = clean_bars(raw, 5)
    five = table(sessions(bars, quarantine_days(rep), min_bars=60), False, a.contracts, ("stop_first", "target_first"), 1)
    hour = table(sessions(load_qqq_hourly()), True, a.contracts, ("neutral",), 10)
    five.to_csv(out / "five_minute.csv", index=False)
    hour.to_csv(out / "hourly.csv", index=False)
    print("5-minute NQ\n", five.round(2).to_string(index=False))
    print("\nHourly QQQ as NQ points, earlier period\n", hour.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
