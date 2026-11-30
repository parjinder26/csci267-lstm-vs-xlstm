"""Intraday futures day-trading research bot. Backtest-only: nothing here can place an order.

Timing:
  * Row t holds features from bars up to and including bar t's close.
  * The decision is made at that close and the position is held through the next bar (the hold bar),
    from its open to its close. Measuring inside one bar keeps roll gaps out of trade results.
  * A hold bar counts only if it runs entirely within 09:30-16:00 New York time on a weekday,
    so every position is flat by the 16:00 close.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import time as dtime

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from torch import nn

from .features import build_features, feature_columns
from .train import build_model, set_seed

SESSION_OPEN, SESSION_CLOSE = dtime(9, 30), dtime(16, 0)
EMBARGO_ROWS = 2
NEURAL = ("lstm", "transformer")
FIXED = ("flat", "long_intraday", "random", "momentum", "reversal")


@dataclass
class Dataset:
    index: pd.DatetimeIndex   # time of bar t, the decision bar
    hold_time: pd.DatetimeIndex
    x: np.ndarray             # [rows, features], unscaled
    columns: list[str]
    open: np.ndarray          # hold bar prices
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    tradable: np.ndarray

    @property
    def y(self) -> np.ndarray:
        return self.close / self.open - 1


@dataclass(frozen=True)
class Fold:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    label: str


def is_session_bar(ts: pd.DatetimeIndex, minutes: int) -> np.ndarray:
    end = ts + pd.Timedelta(minutes=minutes)
    return np.array([t.weekday() < 5 and t.time() >= SESSION_OPEN and e.time() <= SESSION_CLOSE and e.date() == t.date()
                     for t, e in zip(ts, end)])


def build_dataset(df: pd.DataFrame, groups, minutes: int) -> Dataset:
    bars = df.copy()
    bars["volume"] = bars["volume"].replace(0, np.nan).ffill().bfill()
    use_time = "time" in groups
    f = build_features(bars, [g for g in groups if g != "time"])
    cols = feature_columns(f)
    frame = f[cols].copy()
    if use_time:
        day_minutes = frame.index.hour * 60 + frame.index.minute
        frame["tod_sin"] = np.sin(2 * np.pi * day_minutes / 1440)
        frame["tod_cos"] = np.cos(2 * np.pi * day_minutes / 1440)
    pos = bars.index.get_indexer(frame.index)
    keep = pos + 1 < len(bars)
    frame, pos = frame[keep], pos[keep]
    hold = bars.iloc[pos + 1]
    hold_time = pd.DatetimeIndex(hold.index)
    return Dataset(frame.index, hold_time, frame.to_numpy(dtype=np.float32), list(frame.columns),
                   hold["open"].to_numpy(), hold["high"].to_numpy(), hold["low"].to_numpy(), hold["close"].to_numpy(),
                   is_session_bar(hold_time, minutes))


def skip_days(ds: Dataset, days: set) -> Dataset:
    """Marks hold bars on the given dates as not tradable."""
    ds.tradable = ds.tradable & ~np.array([t.date() in days for t in ds.hold_time])
    return ds


def make_folds(ds: Dataset, min_train_days: int, val_days: int, test_days: int, window: int) -> list[Fold]:
    """Train on all earlier rows, stop on the following validation block, then test on the block after that."""
    idx = ds.index
    start = idx[0] + pd.Timedelta(days=min_train_days)
    rows = np.arange(len(idx))
    folds = []
    while start + pd.Timedelta(days=val_days) <= idx[-1]:
        val_start, test_start = start, start + pd.Timedelta(days=val_days)
        test_end = test_start + pd.Timedelta(days=test_days)
        train = rows[idx < val_start][:-EMBARGO_ROWS]
        val = rows[(idx >= val_start) & (idx < test_start)][:-EMBARGO_ROWS]
        test = rows[(idx >= test_start) & (idx < test_end)]
        keep = lambda r: r[ds.tradable[r] & (r >= window - 1)]  # noqa: E731
        train, val, test = keep(train), keep(val), keep(test)
        if len(test) and len(train) and len(val):
            folds.append(Fold(train, val, test, f"{test_start.date()}..{idx[test[-1]].date()}"))
        start += pd.Timedelta(days=test_days)
    return folds


def _windows(xs: np.ndarray, rows: np.ndarray, window: int) -> torch.Tensor:
    return torch.from_numpy(np.stack([xs[r - window + 1 : r + 1] for r in rows]).astype(np.float32))


def _fit_neural(name, xs, y, fold, window, cfg, seed):
    set_seed(seed)
    model = build_model(name, xs.shape[1], window, cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    xtr, ytr = _windows(xs, fold.train, window), torch.tensor(y[fold.train], dtype=torch.float32)
    xva, yva = _windows(xs, fold.val, window), torch.tensor(y[fold.val], dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)
    best, state, bad = float("inf"), None, 0
    for _ in range(cfg["epochs"]):
        model.train()
        for b in torch.randperm(len(xtr), generator=gen).split(cfg["batch_size"]):
            opt.zero_grad()
            nn.functional.mse_loss(model(xtr[b]), ytr[b]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            loss = nn.functional.mse_loss(model(xva), yva).item()
        if loss < best - 1e-5:
            best, bad, state = loss, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(state)
    return model.eval()


def score_fold(name: str, ds: Dataset, fold: Fold, window: int, cfg: dict, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Returns scores for the validation and test rows. Scalers are fit on training rows only."""
    if name == "flat":
        return np.zeros(len(fold.val)), np.zeros(len(fold.test))
    if name == "long_intraday":
        return np.ones(len(fold.val)), np.ones(len(fold.test))
    if name == "random":
        rng = np.random.default_rng(seed + int(fold.test[0]))
        return rng.standard_normal(len(fold.val)), rng.standard_normal(len(fold.test))
    if name in ("momentum", "reversal"):
        c = ds.columns.index("ret_1")
        sign = 1.0 if name == "momentum" else -1.0
        return sign * ds.x[fold.val, c], sign * ds.x[fold.test, c]

    scale = ds.y[fold.train].std()
    y = np.nan_to_num(ds.y / scale).clip(-5, 5)
    xs = np.clip(StandardScaler().fit(ds.x[fold.train]).transform(ds.x), -8, 8)
    if name in NEURAL:
        model = _fit_neural(name, xs, y, fold, window, cfg, seed)
        with torch.no_grad():
            return tuple(model(_windows(xs, r, window)).numpy() for r in (fold.val, fold.test))
    if name == "ridge":
        fit = Ridge(alpha=10.0).fit(xs[fold.train], y[fold.train])
    elif name == "gbm":
        fit = HistGradientBoostingRegressor(max_iter=cfg["gbm_trees"], learning_rate=0.03, max_depth=3,
                                            early_stopping=False, random_state=seed).fit(xs[fold.train], y[fold.train])
    else:
        raise ValueError(f"unknown model: {name}")
    return fit.predict(xs[fold.val]), fit.predict(xs[fold.test])


def positions(scores: np.ndarray, threshold: float = 0.0) -> np.ndarray:
    """+1 long, -1 short, 0 flat. No trade unless the signal is larger than the threshold."""
    return np.sign(scores) * (np.abs(scores) > threshold)


def backtest(ds: Dataset, rows: np.ndarray, pos: np.ndarray, cost_points: float, point_value: float, contracts: int) -> pd.DataFrame:
    """One row per hold bar, in dollars. cost_points is charged per contract on each entry and exit.

    A position is always closed at the last hold bar of each day, and that exit pays its cost too.
    `worst` is the lowest open profit during the bar, measured before costs, for risk-limit checks.
    """
    t = ds.hold_time[rows]
    dates = np.array([x.date() for x in t])
    last_of_day = np.concatenate([dates[1:] != dates[:-1], [True]])
    prev = 0.0
    out = []
    for i, r in enumerate(rows):
        p = float(pos[i])
        trades = abs(p - prev) + (abs(p) if last_of_day[i] else 0.0)
        gross = p * (ds.close[r] - ds.open[r])
        worst = (p * (ds.low[r] - ds.open[r]) if p > 0 else p * (ds.high[r] - ds.open[r])) if p != 0 else 0.0
        out.append((gross * point_value * contracts, trades * cost_points * point_value * contracts,
                    worst * point_value * contracts, trades * contracts, p))
        prev = 0.0 if last_of_day[i] else p
    res = pd.DataFrame(out, columns=["gross", "cost", "worst", "sides", "position"], index=t)
    res["net"] = res["gross"] - res["cost"]
    return res


def select_threshold(val_scores, ds, val_rows, cost_points, point_value, contracts, quantiles) -> float:
    """Pick the no-trade threshold that earned the most on validation data, never on test data."""
    best_q, best = 0.0, -np.inf
    mag = np.abs(val_scores)
    for q in quantiles:
        th = float(np.quantile(mag, q))
        net = backtest(ds, val_rows, positions(val_scores, th), cost_points, point_value, contracts)["net"].sum()
        if net > best:
            best, best_q = net, th
    return best_q


def daily_pnl(res: pd.DataFrame) -> pd.Series:
    return res["net"].groupby(res.index.normalize()).sum()


def metrics(res: pd.DataFrame, scores=None, y=None) -> dict:
    day = daily_pnl(res)
    eq = day.cumsum()
    active = res["position"] != 0
    won = (res.loc[active, "gross"] > 0).mean() if active.any() else float("nan")
    out = {
        "net_usd": res["net"].sum(), "gross_usd": res["gross"].sum(), "cost_usd": res["cost"].sum(),
        "usd_per_day": day.mean(),
        "sharpe": day.mean() / day.std(ddof=1) * np.sqrt(252) if day.std(ddof=1) > 0 else 0.0,
        "max_dd_usd": (eq - eq.cummax().clip(lower=0)).min(),
        "sides_per_day": res["sides"].sum() / len(day), "time_in_market": active.mean(), "bar_win_rate": won,
    }
    if scores is not None and np.ptp(scores) > 0:
        out["ic"] = float(np.corrcoef(scores, y)[0, 1])
        out["rank_ic"] = float(pd.Series(scores).corr(pd.Series(y), method="spearman"))
    return out


def prop_sim(res: pd.DataFrame, target: float, max_loss: float, daily_loss: float, consistency: float = 0.55) -> dict:
    """Replays results against Topstep-style Combine rules, read from its help center on 2026-11-05.

    * Maximum loss: the floor starts max_loss below the start, rises with each end-of-day balance, never
      falls, and locks at the starting balance. Touching it at any time, including open losses, fails.
    * Daily loss: reaching the limit stops trading for that day. It does not fail the attempt.
    * Consistency: if the best day exceeds 55% of the target, the target rises to best_day / 0.55.
    * Passing is checked at the end of the day. Each pass or fail starts a new attempt the next day.
    Simplified: moves inside a bar are seen only through its high and low, and the limit is hit at
    the bar's worst point before any recovery in that bar.
    """
    bal, floor, best_day = 0.0, -max_loss, 0.0
    passed = failed = 0
    stopped = False
    day_start = 0.0
    for day, bars_today in res.groupby(res.index.normalize(), sort=True):
        day_start, stopped, dead = bal, False, False
        for _, row in bars_today.iterrows():
            if stopped:
                break
            low = bal + row["worst"] - row["cost"]
            if low <= floor:
                dead = True
                break
            if low - day_start <= -daily_loss:
                bal, stopped = day_start - daily_loss, True
                break
            bal += row["net"]
        if dead:
            failed += 1
            bal, floor, best_day = 0.0, -max_loss, 0.0
            continue
        best_day = max(best_day, bal - day_start)
        if bal >= max(target, best_day / consistency):
            passed += 1
            bal, floor, best_day = 0.0, -max_loss, 0.0
            continue
        floor = min(0.0, max(floor, bal - max_loss))
    return {"prop_passed": passed, "prop_failed": failed, "prop_open_balance": bal}
