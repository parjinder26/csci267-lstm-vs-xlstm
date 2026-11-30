"""Build the stocks x days panel for the ranking bot.

Timing convention (stricter than the SPY experiment):
  * Features at day t use bars up to and including day t's close.
  * The decision is made after close t and traded at the open of t+1.
  * Target: r[t] = open[t+2] / open[t+1] - 1, the return actually earned by that decision.
Features are z-scored across stocks within each day, so they use no other day's data.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import load_ohlcv, synthetic_ohlcv
from .features import build_features, feature_columns

TARGET_HORIZON_DAYS = 2  # the target at t reaches two days ahead, so splits must leave this gap


@dataclass
class Panel:
    dates: pd.DatetimeIndex
    tickers: list[str]
    features: list[str]
    x: np.ndarray    # [days, stocks, features], z-scored within each day, NaN if unavailable
    ret: np.ndarray  # [days, stocks], raw next-open to following-open return
    y: np.ndarray    # [days, stocks], ret z-scored within each day, the training target


def open_to_open_return(df: pd.DataFrame) -> pd.Series:
    return df["open"].shift(-2) / df["open"].shift(-1) - 1


def cross_section_z(a: np.ndarray, clip: float = 5.0) -> np.ndarray:
    """Z-score along axis 1 (stocks), per day. NaNs stay NaN; a constant column becomes 0."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(a, axis=1, keepdims=True)
        std = np.nanstd(a, axis=1, keepdims=True)
    safe = np.where(std > 0, std, np.nan)
    z = (a - mean) / safe
    z = np.where(np.isfinite(a) & ~np.isfinite(z), 0.0, z)
    return np.clip(z, -clip, clip)


def build_panel(ohlcv: dict[str, pd.DataFrame], groups) -> Panel:
    frames, rets = {}, {}
    for ticker, df in ohlcv.items():
        f = build_features(df, groups)
        frames[ticker] = f[feature_columns(f)]
        rets[ticker] = open_to_open_return(df)
    tickers = list(frames)
    dates = pd.DatetimeIndex(sorted(set().union(*(f.index for f in frames.values()))))
    cols = list(frames[tickers[0]].columns)
    x = np.full((len(dates), len(tickers), len(cols)), np.nan, dtype=np.float32)
    ret = np.full((len(dates), len(tickers)), np.nan)
    for n, ticker in enumerate(tickers):
        x[:, n, :] = frames[ticker].reindex(dates).to_numpy(dtype=np.float32)
        ret[:, n] = rets[ticker].reindex(dates).to_numpy()
    return Panel(dates, tickers, cols, cross_section_z(x), ret, cross_section_z(ret))


def load_universe(source: str, tickers, start: str, end: str, cache_dir: str, log=print):
    """Returns ({ticker: ohlcv}, [tickers that failed]). Synthetic data gives each ticker its own seed."""
    out, failed = {}, []
    for i, ticker in enumerate(tickers):
        try:
            if source == "synthetic":
                out[ticker] = synthetic_ohlcv(start, end, seed=i + 1)
            else:
                out[ticker] = load_ohlcv(source, ticker, start, end, cache_dir)
        except Exception as exc:  # one bad ticker should not stop the run; it is logged and reported
            failed.append(ticker)
            log(f"  could not load {ticker}: {exc}")
    return out, failed
