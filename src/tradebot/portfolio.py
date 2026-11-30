"""Turn daily stock scores into a portfolio, charge costs, and measure the result."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .backtest import TRADING_DAYS


def topk_weights(scores: np.ndarray, k: int, buffer: int = 0) -> np.ndarray:
    """Equal-weight long-only top-k. A holding is kept while it ranks within k + buffer, to limit turnover."""
    t_days, n = scores.shape
    w = np.zeros((t_days, n))
    held: list[int] = []
    for t in range(t_days):
        finite = np.flatnonzero(np.isfinite(scores[t]))
        if len(finite) == 0:
            continue
        order = finite[np.argsort(-scores[t, finite], kind="stable")]
        rank = {int(s): r for r, s in enumerate(order)}
        keep = [s for s in held if s in rank and rank[s] < k + buffer]
        keep = sorted(keep, key=rank.get)[:k]
        for s in order:
            if len(keep) >= k:
                break
            if int(s) not in keep:
                keep.append(int(s))
        held = keep
        w[t, held] = 1.0 / len(held)
    return w


def equal_weights(valid: np.ndarray) -> np.ndarray:
    counts = valid.sum(axis=1, keepdims=True)
    return np.divide(valid.astype(float), counts, out=np.zeros(valid.shape), where=counts > 0)


def backtest_weights(weights: np.ndarray, ret: np.ndarray, cost_bps: float) -> pd.DataFrame:
    """weights[t] are set at the open of t+1 and earn ret[t]. Holdings drift between rebalances.

    Turnover is the sum of |target - drifted| and counts buys and sells, so going from all cash
    to fully invested is 1.0 and replacing the whole book is 2.0. A missing return counts as 0.
    """
    r = np.nan_to_num(ret, nan=0.0)
    drifted = np.zeros(weights.shape[1])
    gross, net, turnover = [], [], []
    for t in range(len(weights)):
        trade = np.abs(weights[t] - drifted).sum()
        g = float(weights[t] @ r[t])
        gross.append(g)
        turnover.append(trade)
        net.append(g - trade * cost_bps / 1e4)
        drifted = weights[t] * (1 + r[t]) / (1 + g) if weights[t].sum() > 0 else np.zeros_like(drifted)
    return pd.DataFrame({"gross": gross, "net": net, "turnover": turnover})


def perf(net: np.ndarray, turnover: np.ndarray | None = None) -> dict:
    net = np.asarray(net)
    eq = np.concatenate([[1.0], np.cumprod(1 + net)])
    sd = net.std(ddof=1)
    out = {
        "annual_return": eq[-1] ** (TRADING_DAYS / len(net)) - 1,
        "sharpe": net.mean() / sd * np.sqrt(TRADING_DAYS) if sd > 0 else 0.0,
        "max_drawdown": (eq / np.maximum.accumulate(eq) - 1).min(),
    }
    if turnover is not None:
        out["annual_turnover"] = float(np.mean(turnover) * TRADING_DAYS)
    return out


def daily_ic(scores: np.ndarray, ret: np.ndarray) -> pd.DataFrame:
    """Per-day correlation between scores and realized returns, Pearson (ic) and Spearman (rank_ic)."""
    rows = []
    for t in range(len(scores)):
        m = np.isfinite(scores[t]) & np.isfinite(ret[t])
        if m.sum() < 5 or np.ptp(scores[t, m]) == 0 or np.ptp(ret[t, m]) == 0:
            rows.append((np.nan, np.nan))
            continue
        s, r = pd.Series(scores[t, m]), pd.Series(ret[t, m])
        rows.append((s.corr(r), s.rank().corr(r.rank())))
    return pd.DataFrame(rows, columns=["ic", "rank_ic"])


def block_bootstrap_ci(x: np.ndarray, block: int = 20, reps: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% interval for the annualized mean of a daily series. Blocks keep short-run dependence."""
    x = np.asarray(x)
    rng = np.random.default_rng(seed)
    n = len(x)
    n_blocks = int(np.ceil(n / block))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        starts = rng.integers(0, n - block + 1, size=(reps, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n]
    means = x[idx].mean(axis=1) * TRADING_DAYS
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)
