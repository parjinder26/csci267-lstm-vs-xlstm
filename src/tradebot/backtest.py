"""Cost-aware long/flat backtester and performance metrics.

positions[t] is decided at close t and earns next_ret[t] (close t -> close t+1).
Changing the position by |Δ| pays |Δ| * (cost_bps + slippage_bps) / 10_000 of equity.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def signals_to_positions(prob: np.ndarray, threshold: float) -> np.ndarray:
    """Long (1) when P(up) > threshold, else flat (0). No shorting in this version."""
    return (np.asarray(prob) > threshold).astype(float)


def run_backtest(dates: pd.DatetimeIndex, positions: np.ndarray, next_ret: np.ndarray,
                 close: np.ndarray, cost_bps: float, slippage_bps: float,
                 initial_cash: float = 10_000.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (daily frame with equity curve, trade ledger)."""
    pos = np.asarray(positions, dtype=float)
    prev = np.concatenate([[0.0], pos[:-1]])
    turnover = np.abs(pos - prev)
    cost = turnover * (cost_bps + slippage_bps) / 1e4
    strat_ret = pos * np.asarray(next_ret) - cost
    equity = initial_cash * np.cumprod(1 + strat_ret)
    # Equity before the decision at t, i.e. what is traded at close t.
    equity_before = np.concatenate([[initial_cash], equity[:-1]])

    daily = pd.DataFrame({
        "position": pos, "turnover": turnover, "cost": cost,
        "next_ret": next_ret, "strat_ret": strat_ret, "equity": equity,
    }, index=dates)

    t = np.flatnonzero(turnover > 0)
    ledger = pd.DataFrame({
        "date": dates[t],
        "action": np.where(pos[t] > prev[t], "BUY", "SELL"),
        "price": np.asarray(close)[t],
        "notional": turnover[t] * equity_before[t],
        "cost": cost[t] * equity_before[t],
    })
    return daily, ledger


def performance(daily: pd.DataFrame) -> dict:
    r = daily["strat_ret"].to_numpy()
    eq = np.concatenate([[1.0], np.cumprod(1 + r)])
    n = len(r)
    total = eq[-1] - 1
    ann = eq[-1] ** (TRADING_DAYS / n) - 1 if n else 0.0
    sd = r.std(ddof=1) if n > 1 else 0.0
    sharpe = r.mean() / sd * np.sqrt(TRADING_DAYS) if sd > 0 else 0.0
    drawdown = eq / np.maximum.accumulate(eq) - 1
    return {
        "total_return": total,
        "annual_return": ann,
        "sharpe": sharpe,
        "max_drawdown": drawdown.min(),
        "trades": int((daily["turnover"] > 0).sum()),
        "annual_turnover": daily["turnover"].sum() * TRADING_DAYS / n if n else 0.0,
        "exposure": daily["position"].mean(),
    }


def classification(prob: np.ndarray, label: np.ndarray, threshold: float) -> dict:
    pred = np.asarray(prob) > threshold
    label = np.asarray(label).astype(bool)
    tp = (pred & label).sum()
    return {
        "accuracy": (pred == label).mean(),
        "precision": tp / pred.sum() if pred.sum() else float("nan"),
        "recall": tp / label.sum() if label.sum() else float("nan"),
        "up_rate": label.mean(),  # accuracy of always predicting "up" — the bar to beat
    }
