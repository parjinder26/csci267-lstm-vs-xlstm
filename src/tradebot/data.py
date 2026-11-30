"""Load daily OHLCV bars, cached locally with source metadata."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["open", "high", "low", "close", "volume"]


def load_ohlcv(source: str, ticker: str, start: str, end: str, cache_dir: str | Path = "data/raw") -> pd.DataFrame:
    """Return a DataFrame indexed by date with columns open/high/low/close/volume.

    Yahoo prices are split- and dividend-adjusted (auto_adjust=True), so close-to-close
    returns include dividends. The first download is cached; later runs read the CSV so
    experiments use the exact same data.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{source}_{ticker}_{start}_{end}.csv"

    if path.exists():
        df = pd.read_csv(path, index_col="date", parse_dates=True)
    else:
        if source == "yahoo":
            df = _download_yahoo(ticker, start, end)
        elif source == "synthetic":
            df = synthetic_ohlcv(start, end)
        else:
            raise ValueError(f"unknown data source: {source}")
        df.to_csv(path, index_label="date")
        meta = {
            "source": source,
            "ticker": ticker,
            "start": start,
            "end": end,
            "adjusted": source == "yahoo",
            "rows": len(df),
            "downloaded_at": datetime.now(timezone.utc).isoformat(),
        }
        path.with_suffix(".json").write_text(json.dumps(meta, indent=2))

    return _clean(df)


def file_hash(source: str, ticker: str, start: str, end: str, cache_dir: str | Path = "data/raw") -> str:
    path = Path(cache_dir) / f"{source}_{ticker}_{start}_{end}.csv"
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _download_yahoo(ticker: str, start: str, end: str) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.Ticker(ticker).history(start=start, end=end, interval="1d", auto_adjust=True)
    if raw.empty:
        raise RuntimeError(f"no data returned for {ticker}")
    raw.index = raw.index.tz_localize(None).normalize()
    raw.columns = [c.lower() for c in raw.columns]
    return raw[COLUMNS]


def synthetic_ohlcv(start: str, end: str, seed: int = 0) -> pd.DataFrame:
    """Geometric random walk with mild volatility clustering. Has no real edge, by design."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n = len(dates)
    vol = np.empty(n)
    vol[0] = 0.01
    shocks = rng.standard_normal(n)
    for t in range(1, n):
        vol[t] = np.sqrt(0.00001 + 0.1 * (vol[t - 1] * shocks[t - 1]) ** 2 + 0.85 * vol[t - 1] ** 2)
    rets = 0.0003 + vol * shocks
    close = 100 * np.exp(np.cumsum(rets))
    open_ = close * np.exp(rng.normal(0, 0.002, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.003, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.003, n)))
    volume = rng.lognormal(17, 0.3, n) * (1 + 20 * vol)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume}, index=dates)


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df[COLUMNS].copy()
    df.index = pd.to_datetime(df.index)
    df.index.name = "date"
    df = df[~df.index.duplicated(keep="first")].sort_index()
    df = df.dropna()
    return df[(df["close"] > 0) & (df["volume"] >= 0)]
