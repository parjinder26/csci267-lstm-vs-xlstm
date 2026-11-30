"""Leading 10-point move model, price only (free Yahoo ES futures bars). Backtest-only: nothing here places orders.

Question: at each 5-minute close during the session, can a model say BEFORE the move whether price will
travel +10 points first, -10 points first, or neither within the next 30 minutes?

Timing:
  * Row t holds features from bars up to and including bar t's close.
  * The alert goes out at that close. Entry is the next bar's open.
  * Label: +10 reached first (1), -10 reached first (2), or neither within 6 bars (0). A bar that touches
    both counts as neither for the label and as the stop for the trade, because the order inside a bar is unknown.
  * Only bars whose 30-minute look-ahead ends by 16:00 are used, so labels never cross days.
  * Folds split by trading day, so a label can never overlap the next block.

  python -m tradebot.move_model --config configs/move_5m.yaml
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from datetime import datetime, time as dtime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn

from .features import build_features, feature_columns
from .futures_data import clean_bars, load_bars, quarantine_days
from .train import build_model, set_seed

OPEN, CLOSE = dtime(9, 30), dtime(16, 0)
NEURAL = ("lstm", "transformer", "slstm")
CLASSES = ("none", "up", "down")


@dataclass
class MoveData:
    index: pd.DatetimeIndex      # decision bar start times (session bars only)
    day: np.ndarray              # trading date of each row
    x: np.ndarray                # [rows, features], unscaled
    columns: list[str]
    label: np.ndarray            # 0 none, 1 up first, 2 down first
    outcome_up: np.ndarray       # points made by a calls trade from the next open (+move, -move or time exit)
    outcome_down: np.ndarray     # same for a puts trade
    exit_row: np.ndarray         # row index of the bar where that trade would be closed (for no-overlap)
    usable: np.ndarray           # look-ahead fits inside the session and the day is not quarantined
    best_up: np.ndarray | None = None    # furthest the price went UP from the entry within the window (10+ moves show in full)
    best_down: np.ndarray | None = None  # furthest it went DOWN from the entry within the window


def best_moves(o, h, l, row_day, horizon: int):
    """Largest favourable move from the next bar's open within `horizon` bars, same day only. Reporting only:
    the trade result still uses the +move / -move exits."""
    n = len(o)
    up, down = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(n - horizon):
        if row_day[i + horizon] != row_day[i]:
            continue
        entry = o[i + 1]
        up[i] = h[i + 1:i + 1 + horizon].max() - entry
        down[i] = entry - l[i + 1:i + 1 + horizon].min()
    return up, down


def session_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Price-action context a trader watches. Each value at bar t uses only session bars up to t."""
    t = bars.index
    in_session = np.array([OPEN <= x.time() < CLOSE and x.weekday() < 5 for x in t])
    s = bars[in_session].copy()
    s["date"] = s.index.date
    g = s.groupby("date")
    day_open = g["open"].transform("first")
    hi_so_far, lo_so_far = g["high"].cummax(), g["low"].cummin()
    typical = (s["high"] + s["low"] + s["close"]) / 3
    vol = s["volume"].clip(lower=1)
    vwap = (typical * vol).groupby(s["date"]).cumsum() / vol.groupby(s["date"]).cumsum()
    minutes = (s.index.hour * 60 + s.index.minute) - (OPEN.hour * 60 + OPEN.minute)
    or_bars = minutes < 30   # opening range: first 30 minutes
    or_hi = s["high"].where(or_bars).groupby(s["date"]).cummax().groupby(s["date"]).ffill()
    or_lo = s["low"].where(or_bars).groupby(s["date"]).cummin().groupby(s["date"]).ffill()
    daily = g.agg(d_high=("high", "max"), d_low=("low", "min"), d_close=("close", "last"))
    prev = daily.shift(1)
    p = prev.reindex(s["date"].values)
    p.index = s.index
    c = s["close"]
    f = pd.DataFrame(index=s.index)
    f["from_open"] = c - day_open
    f["from_vwap"] = c - vwap
    f["to_day_high"] = hi_so_far - c
    f["to_day_low"] = c - lo_so_far
    f["from_or_high"] = c - or_hi
    f["from_or_low"] = c - or_lo
    f["from_prev_high"] = c - p["d_high"]
    f["from_prev_low"] = c - p["d_low"]
    f["from_prev_close"] = c - p["d_close"]
    f["gap"] = day_open - p["d_close"]
    f["minutes"] = minutes / 390.0
    f["trend_up_bars"] = (c.diff() > 0).astype(float).groupby(s["date"]).transform(lambda x: x.rolling(6, min_periods=1).mean())
    return f


def label_moves(o, h, l, c, row_day, move: float, horizon: int, cost: float):
    """First-hit label and trade outcome for every row, entering at the next bar's open."""
    n = len(c)
    label = np.zeros(n, dtype=np.int64)
    up, down = np.full(n, np.nan), np.full(n, np.nan)
    exit_row = np.full(n, -1)
    ok = np.zeros(n, dtype=bool)
    for i in range(n - horizon):
        if row_day[i + horizon] != row_day[i]:
            continue
        entry = o[i + 1]
        res_up = res_down = None
        lab = 0
        for k in range(i + 1, i + 1 + horizon):
            hit_u, hit_d = h[k] >= entry + move, l[k] <= entry - move
            if res_up is None and (hit_u or hit_d):
                res_up = (-move if hit_d else move, k)
            if res_down is None and (hit_u or hit_d):
                res_down = (-move if hit_u else move, k)
            if lab == 0 and (hit_u or hit_d):
                lab = 0 if (hit_u and hit_d) else (1 if hit_u else 2)
                break
        last = i + horizon
        res_up = res_up or (c[last] - entry, last)
        res_down = res_down or (entry - c[last], last)
        label[i], ok[i] = lab, True
        up[i], down[i] = res_up[0] - cost, res_down[0] - cost
        exit_row[i] = max(res_up[1], res_down[1])
    return label, up, down, exit_row, ok


def build_move_data(df: pd.DataFrame, groups, move: float, horizon: int, cost: float, skip: set,
                    extra: pd.DataFrame | None = None) -> MoveData:
    bars = df.copy()
    bars["volume"] = bars["volume"].replace(0, np.nan).ffill().bfill()
    f = build_features(bars, groups)
    base = f[feature_columns(f)]
    sess = session_features(bars)
    frame = sess.join(base, how="inner")
    if extra is not None:
        frame = frame.join(extra, how="inner")   # only rows that have a board known before the bar closed
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    frame["tod_sin"] = np.sin(2 * np.pi * frame["minutes"])
    frame["tod_cos"] = np.cos(2 * np.pi * frame["minutes"])
    b = bars.loc[frame.index]
    day = np.array(frame.index.date)
    label, up, down, exit_row, ok = label_moves(b["open"].to_numpy(), b["high"].to_numpy(), b["low"].to_numpy(),
                                                b["close"].to_numpy(), day, move, horizon, cost)
    ok &= np.array([d not in skip for d in day])
    bu, bd = best_moves(b["open"].to_numpy(), b["high"].to_numpy(), b["low"].to_numpy(), day, horizon)
    return MoveData(frame.index, day, frame.to_numpy(dtype=np.float32), list(frame.columns), label, up, down, exit_row, ok, bu, bd)


def keep_columns(data: MoveData, cols: list[str]) -> MoveData:
    """Same rows, fewer features: lets price-only and price+Trinity models be scored on identical rows."""
    j = [data.columns.index(c) for c in cols]
    return MoveData(data.index, data.day, data.x[:, j], cols, data.label, data.outcome_up, data.outcome_down,
                    data.exit_row, data.usable, data.best_up, data.best_down)


def day_folds(data: MoveData, train_days: int, val_days: int, test_days: int, window: int):
    """Expanding training window; validation block, then test block; roll forward one test block at a time."""
    days = sorted(set(data.day[data.usable]))
    rows = np.arange(len(data.day))
    pick = lambda ds: rows[np.isin(data.day, ds) & data.usable & (rows >= window - 1)]  # noqa: E731
    out, start = [], train_days
    while start + val_days + test_days <= len(days):
        tr, va, te = days[:start], days[start:start + val_days], days[start + val_days:start + val_days + test_days]
        out.append({"train": pick(tr), "val": pick(va), "test": pick(te), "label": f"{te[0]}..{te[-1]}"})
        start += test_days
    return out


def _windows(xs, rows, window):
    return torch.from_numpy(np.stack([xs[r - window + 1: r + 1] for r in rows]).astype(np.float32))


def fit_probs(name: str, data: MoveData, fold: dict, window: int, cfg: dict, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Class probabilities [rows, 3] for the validation and test rows. Scaler fit on training rows only."""
    tr, va, te = fold["train"], fold["val"], fold["test"]
    if name == "base_rate":
        p = np.bincount(data.label[tr], minlength=3) / len(tr)
        return np.tile(p, (len(va), 1)), np.tile(p, (len(te), 1))
    if name == "random":
        rng = np.random.default_rng(seed + int(te[0]))
        return rng.dirichlet([1, 1, 1], len(va)), rng.dirichlet([1, 1, 1], len(te))
    if name == "momentum":   # rule baseline: lean with the last 30 minutes
        c = data.columns.index("ret_5")
        def p(r):
            s = np.tanh(data.x[r, c] / (np.std(data.x[tr, c]) + 1e-9))
            return np.stack([1 - np.abs(s), s.clip(0, None), (-s).clip(0, None)], axis=1)
        return p(va), p(te)
    xs = np.clip(StandardScaler().fit(data.x[tr]).transform(data.x), -8, 8).astype(np.float32)
    y = data.label
    if name == "logistic":
        m = LogisticRegression(C=0.1, max_iter=2000).fit(xs[tr], y[tr])
        return _full(m, xs[va]), _full(m, xs[te])
    if name == "gbm":
        m = HistGradientBoostingClassifier(max_iter=cfg["gbm_trees"], learning_rate=0.03, max_depth=3,
                                           early_stopping=False, random_state=seed).fit(xs[tr], y[tr])
        return _full(m, xs[va]), _full(m, xs[te])
    if name in NEURAL:
        model = _fit_neural(name, xs, y, tr, va, window, cfg, seed)
        with torch.no_grad():
            return tuple(torch.softmax(model(_windows(xs, r, window)), -1).numpy() for r in (va, te))
    raise ValueError(f"unknown model: {name}")


def _full(m, x):
    p = np.zeros((len(x), 3))
    p[:, m.classes_] = m.predict_proba(x)
    return p


def _fit_neural(name, xs, y, tr, va, window, cfg, seed):
    set_seed(seed)
    model = build_model(name, xs.shape[1], window, {**cfg, "outputs": 3})
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    xtr, ytr = _windows(xs, tr, window), torch.tensor(y[tr])
    xva, yva = _windows(xs, va, window), torch.tensor(y[va])
    gen = torch.Generator().manual_seed(seed)
    best, state, bad = float("inf"), None, 0
    for _ in range(cfg["epochs"]):
        model.train()
        for b in torch.randperm(len(xtr), generator=gen).split(cfg["batch_size"]):
            opt.zero_grad()
            nn.functional.cross_entropy(model(xtr[b]), ytr[b]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            loss = nn.functional.cross_entropy(model(xva), yva).item()
        if loss < best - 1e-5:
            best, bad, state = loss, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(state)
    return model.eval()


def alerts(data: MoveData, rows: np.ndarray, probs: np.ndarray, threshold: float, max_per_day: int) -> pd.DataFrame:
    """CALLS when P(up) >= threshold and beats P(down); PUTS the other way. One trade at a time."""
    out, busy_until, count = [], -1, {}
    for r, p in zip(rows, probs):
        if r <= busy_until or count.get(data.day[r], 0) >= max_per_day:
            continue
        side = 1 if p[1] >= threshold and p[1] > p[2] else -1 if p[2] >= threshold and p[2] > p[1] else 0
        if not side:
            continue
        pts = data.outcome_up[r] if side > 0 else data.outcome_down[r]
        right = data.label[r] == (1 if side > 0 else 2)
        best = np.nan if data.best_up is None else float(data.best_up[r] if side > 0 else data.best_down[r])
        out.append((data.index[r], data.day[r], side, float(p[1] if side > 0 else p[2]), float(pts), bool(right), best))
        busy_until = data.exit_row[r]
        count[data.day[r]] = count.get(data.day[r], 0) + 1
    return pd.DataFrame(out, columns=["time", "day", "side", "prob", "points", "hit", "best_move"])


def pick_threshold(data, rows, probs, grid, max_per_day, min_alerts):
    """Highest validation points among thresholds with enough alerts. Test data is never looked at."""
    best_t, best = None, -np.inf
    for t in grid:
        a = alerts(data, rows, probs, t, max_per_day)
        if len(a) >= min_alerts and a["points"].sum() > best:
            best, best_t = a["points"].sum(), t
    return best_t


def log_loss(probs, y):
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-9, 1))))


def private_spx_bars(end: str | None = None) -> pd.DataFrame:
    """5-minute SPX session candles from the PRIVATE Atlas minutes (data/private_skylit). SPX has no volume,
    so volume is a constant (VWAP becomes a time-weighted average) and the volume feature group is not used."""
    from .skylit_store import load_spx_minutes
    m = load_spx_minutes()
    if m is None:
        raise SystemExit("No private SPX minutes: run python -m tradebot.skylit_store --prices --from ... --to ...")
    if end:
        m = m[m.index < pd.Timestamp(end)]
    # Atlas stamps a minute by its start (checked against board spots: 228 of 234 inside that candle);
    # the 09:30 minute is not in the feed, so the first 5-minute candle opens at 09:31.
    m = m[[OPEN <= x.time() < CLOSE for x in m.index]]
    b = m.resample("5min", label="left", closed="left").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    b["volume"] = 1.0
    return b


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/move_5m.yaml")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text())
    started = time.time()
    if cfg["data"].get("source") == "private_spx":
        bars, report = private_spx_bars(cfg["data"].get("end")), {"bad_prints": [], "rolls": []}
    else:
        raw = load_bars(cfg["data"]["symbol"], cfg["data"]["interval"], cfg["data"]["cache_dir"], cfg["data"].get("end"))
        bars, report = clean_bars(raw, cfg["data"]["minutes"])
    t = cfg["target"]
    extra = None
    if cfg.get("trinity"):
        from .trinity_features import trinity_frame
        extra = trinity_frame(sorted({x.date() for x in bars.index}), cfg.get("board_every", 5))
    data = build_move_data(bars, cfg["features"]["groups"], t["move_points"], t["horizon_bars"], t["cost_points"],
                           quarantine_days(report), extra)
    sets = {"": data}
    if extra is not None:   # price-only on the same rows, then with Trinity
        sets = {"": keep_columns(data, [c for c in data.columns if c not in extra.columns]), "+trinity": data}
    w = cfg["walk_forward"]
    folds = day_folds(data, w["train_days"], w["val_days"], w["test_days"], cfg["window"])
    out = Path("reports") / f"{cfg['run_name']}_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True)
    usable = data.label[data.usable]
    log = [f"rows {data.usable.sum()} on {len(set(data.day[data.usable]))} days; labels none/up/down = "
           f"{np.bincount(usable, minlength=3).tolist()}; folds {[f['label'] for f in folds]}"]
    rows, all_alerts = [], []
    for tag, data in sets.items():
        for name in cfg["models"]:
            if tag and name in ("base_rate", "random", "momentum"):
                continue
            seeds = cfg["seeds"] if name in NEURAL + ("random", "gbm") else [0]
            for seed in seeds:
                losses, test_alerts = [], []
                for f in folds:
                    pv, pt = fit_probs(name, data, f, cfg["window"], cfg["training"], seed)
                    th = pick_threshold(data, f["val"], pv, cfg["threshold_grid"], cfg["max_alerts_per_day"], cfg["min_val_alerts"])
                    losses.append(log_loss(pt, data.label[f["test"]]))
                    if th is not None:
                        al = alerts(data, f["test"], pt, th, cfg["max_alerts_per_day"])
                        al["fold"], al["threshold"] = f["label"], th
                        test_alerts.append(al)
                al = pd.concat(test_alerts) if test_alerts else pd.DataFrame(columns=["time", "day", "side", "prob", "points", "hit", "best_move"])
                al["model"], al["seed"] = name + tag, seed
                all_alerts.append(al)
                test_days = sum(len(set(data.day[f["test"]])) for f in folds)
                rows.append({"model": name + tag, "seed": seed, "test_log_loss": np.mean(losses), "alerts": len(al),
                             "alerts_per_day": len(al) / test_days, "hit_rate": al["hit"].mean() if len(al) else np.nan,
                             "points": al["points"].sum(), "points_per_alert": al["points"].mean() if len(al) else np.nan,
                             "usd_1_mes": al["points"].sum() * cfg["point_value"],
                             "avg_best_move": al["best_move"].mean() if len(al) else np.nan,
                             "moves_10plus": int((al["best_move"] >= 10).sum()), "moves_15plus": int((al["best_move"] >= 15).sum()),
                             "moves_20plus": int((al["best_move"] >= 20).sum())})
                log.append(f"{name}{tag} seed {seed}: {rows[-1]}")
    res = pd.DataFrame(rows)
    summary = res.groupby("model", sort=False).agg(seeds=("seed", "count"), test_log_loss=("test_log_loss", "mean"),
                                                    alerts_per_day=("alerts_per_day", "mean"), hit_rate=("hit_rate", "mean"),
                                                    points=("points", "mean"), points_std=("points", "std"),
                                                    points_per_alert=("points_per_alert", "mean"), usd_1_mes=("usd_1_mes", "mean"),
                                                    avg_best_move=("avg_best_move", "mean"), moves_10plus=("moves_10plus", "mean"),
                                                    moves_15plus=("moves_15plus", "mean"), moves_20plus=("moves_20plus", "mean"))
    summary.to_csv(out / "summary.csv")
    res.to_csv(out / "results_by_seed.csv", index=False)
    pd.concat(all_alerts).to_csv(out / "alerts.csv", index=False)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    (out / "log.txt").write_text("\n".join(log) + f"\nseconds {time.time() - started:.0f}\n")
    (out / "data.json").write_text(json.dumps({"first": str(data.index[0]), "last": str(data.index[-1]),
                                               "repairs": {k: len(v) for k, v in report.items()}}))
    print(log[0])
    print(summary.round(3).to_string())
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
