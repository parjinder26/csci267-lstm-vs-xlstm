"""Leakage-safe features and the prediction target.

Timing convention (used everywhere in this project):
  * Row t holds features computed from bars up to and including day t's close.
  * The model decides at day t's close; the position is held from close t to close t+1.
  * Target: next_ret = close[t+1] / close[t] - 1, label = next_ret > 0.
So a feature at row t may only use data with index <= t, and only the target looks ahead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .candles import candle_features

GROUPS = ("returns", "volatility", "trend", "volume", "candles")


def build_features(df: pd.DataFrame, groups=GROUPS) -> pd.DataFrame:
    """Return feature columns plus `next_ret` and `label`. Rows with incomplete history are dropped."""
    unknown = set(groups) - set(GROUPS)
    if unknown:
        raise ValueError(f"unknown feature groups: {unknown}")

    close, volume = df["close"], df["volume"]
    logret = np.log(close).diff()
    f = {}

    if "returns" in groups:
        f["ret_1"] = logret
        f["ret_5"] = logret.rolling(5).sum()
        f["ret_20"] = logret.rolling(20).sum()
    if "volatility" in groups:
        f["vol_5"] = logret.rolling(5).std()
        f["vol_20"] = logret.rolling(20).std()
        f["range_hl"] = np.log(df["high"] / df["low"])
    if "trend" in groups:
        f["px_sma10"] = close / close.rolling(10).mean() - 1
        f["px_sma50"] = close / close.rolling(50).mean() - 1
        f["rsi_14"] = _rsi(close, 14) / 100 - 0.5
    if "volume" in groups:
        logvol = np.log(volume.replace(0, np.nan))
        f["vol_chg_1"] = logvol.diff()
        f["vol_rel_20"] = logvol - logvol.rolling(20).mean()

    out = pd.DataFrame(f, index=df.index)
    if "candles" in groups:
        out = out.join(candle_features(df))
    out["next_ret"] = close.shift(-1) / close - 1
    out["label"] = (out["next_ret"] > 0).astype(float)
    out = out.replace([np.inf, -np.inf], np.nan).dropna()
    return out


def feature_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c not in ("next_ret", "label")]


def _rsi(close: pd.Series, n: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(n).mean()
    loss = (-delta.clip(upper=0)).rolling(n).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(100.0).where(loss.notna())
