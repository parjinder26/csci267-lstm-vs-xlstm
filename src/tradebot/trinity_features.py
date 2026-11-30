"""Trinity (SPXW, SPY, QQQ Heatseeker) features for the move model, from the PRIVATE board store.

No look-ahead: the decision at a bar's close uses the board snapshot taken 20 s after that bar OPENED
(the latest one fully known before the close). The snapshot taken after the close is never used for that bar.
Distances are in index points (SPX) or percent of spot (SPY, QQQ), so the ES-SPX basis does not matter.
Private data: see skylit_store.py. Data: Skylit (https://skylit.ai).
"""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from .skylit_store import NY, load_day

MAJOR_PCT, NEAR_PCT, CAP = 0.30, 0.015, 60.0


def _nodes(sym: dict):
    st = np.array(sym["strikes"], dtype=float).reshape(-1, 2)
    return float(sym["spot"]), st[:, 0], st[:, 1]


def board_numbers(sym: dict, scale: float) -> dict:
    """Shape of one board. `scale` turns price distances into the unit used (1 for SPX points, 100/spot for %)."""
    spot, k, v = _nodes(sym)
    if len(k) == 0:
        return {}
    a = np.abs(v)
    i = int(a.argmax())
    near = np.abs(k - spot) <= NEAR_PCT * spot
    major = near & (a >= MAJOR_PCT * a[i])
    below, above = k[major & (k <= spot)], k[major & (k > spot)]
    floor = spot - below.max() if len(below) else CAP / scale
    ceil = above.min() - spot if len(above) else CAP / scale
    lean = 0
    if len(below) and len(above):
        where = (spot - below.max()) / (above.min() - below.max())
        lean = 1 if where < 0.45 else -1 if where > 0.55 else 0
    tot = a[near].sum() or 1.0
    top = np.sort(a[near])[::-1]
    close5 = major & (np.abs(k - spot) <= 0.005 * spot)
    rainbow = bool(close5.sum() >= 6 and (v[close5] > 0).any() and (v[close5] < 0).any()
                   and (np.sort(a[close5])[::-1][0] < 1.5 * np.sort(a[close5])[::-1][1]))
    return {
        "king_dist": np.clip((k[i] - spot) * scale, -CAP, CAP),
        "king_sign": float(np.sign(v[i])),
        "king_log": float(np.log10(a[i] + 1)),
        "king_share": float(a[i] / tot),
        "top2_ratio": float(top[1] / top[0]) if len(top) > 1 and top[0] else 0.0,
        "floor_dist": min(floor * scale, CAP),
        "ceil_dist": min(ceil * scale, CAP),
        "lean": float(lean),
        "skew": float((a[near & (k > spot)].sum() - a[near & (k <= spot)].sum()) / tot),
        "pos_share": float(a[near & (v > 0)].sum() / tot),
        "n_majors": float(major.sum()),
        "rainbow": float(rainbow),
        "_king": float(k[i]),
        "_king_abs": float(a[i]),
    }


def day_features(day, every: int = 5) -> pd.DataFrame:
    """One row per snapshot, indexed by the start of the 5-minute bar whose close it is used for.

    every=15 keeps only the 15-minute grid (09:35:20, 09:50:20, ...), so days pulled at 5 and at 15 minutes
    give the same features. Change features look back 15 minutes either way.
    """
    snaps = load_day(day)
    if not snaps:
        return pd.DataFrame()
    first = datetime.combine(day, datetime.strptime("09:35:20", "%H:%M:%S").time(), NY)
    rows, idx = [], []
    for s in snaps:
        if (datetime.fromisoformat(s["at"]) - first).total_seconds() % (every * 60):
            continue
        if not all(x in s for x in ("SPXW", "SPY", "QQQ")):
            continue
        at = datetime.fromisoformat(s["at"]).astimezone(NY)
        bar_start = (at - timedelta(seconds=20)).replace(tzinfo=None)   # taken 20 s after this bar opened
        r = {}
        for sym, scale in (("SPXW", 1.0), ("SPY", 100 / s["SPY"]["spot"]), ("QQQ", 100 / s["QQQ"]["spot"])):
            n = board_numbers(s[sym], scale)
            if not n:
                break
            tag = {"SPXW": "spx", "SPY": "spy", "QQQ": "qqq"}[sym]
            keep = n if sym == "SPXW" else {x: n[x] for x in ("king_dist", "lean", "skew", "king_share")}
            r.update({f"{tag}_{x}": y for x, y in keep.items()})
        else:
            rows.append(r)
            idx.append(bar_start)
    f = pd.DataFrame(rows, index=pd.DatetimeIndex(idx)).sort_index()
    if f.empty:
        return f
    f["trinity_up"] = (f[["spx_lean", "spy_lean", "qqq_lean"]] == 1).sum(axis=1)
    f["trinity_down"] = (f[["spx_lean", "spy_lean", "qqq_lean"]] == -1).sum(axis=1)
    # change over the last 15 minutes (same day only)
    back = 15 // every
    f["spx_king_moved"] = (f["spx__king"] != f["spx__king"].shift(back)).astype(float)
    f["spx_king_step"] = (f["spx__king"] - f["spx__king"].shift(back)).fillna(0.0).clip(-CAP, CAP)
    f["spx_king_growth"] = np.log(f["spx__king_abs"] / f["spx__king_abs"].shift(back)).fillna(0.0).clip(-3, 3)
    f["spx_moves_today"] = (f["spx__king"] != f["spx__king"].shift(1)).cumsum().astype(float) - 1
    return f.drop(columns=["spx__king", "spx__king_abs"])


def trinity_frame(days, every: int = 5) -> pd.DataFrame:
    """Board features on every 5-minute bar. With every=15 a board also serves the next two bars
    (it was already known when they closed), never a bar before it."""
    parts = []
    for d in days:
        p = day_features(d, every)
        if p.empty:
            continue
        if every > 5:
            bars = pd.date_range(p.index[0], p.index[0].normalize() + pd.Timedelta(hours=15, minutes=55), freq="5min")
            p = p.reindex(bars).ffill(limit=every // 5 - 1).dropna()
        parts.append(p)
    return pd.concat(parts).sort_index() if parts else pd.DataFrame()
