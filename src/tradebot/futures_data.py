"""Free intraday futures bars from Yahoo Finance, kept in a growing local file.

Yahoo only serves about 59 days of 5m/15m/30m bars and about 730 days of 60m bars. Each refresh
merges new bars into data/raw/, so running it regularly builds a longer history over time.
Times are stored as New York local time, and each bar is labelled by its start time.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

MAX_PERIOD = {"5m": "60d", "15m": "60d", "30m": "60d", "60m": "730d"}
COLUMNS = ["open", "high", "low", "close", "volume"]
GAP_THRESHOLD = 0.0015  # next-bar open vs previous close, as a fraction of price


def cache_path(symbol: str, interval: str, cache_dir) -> Path:
    return Path(cache_dir) / f"futures_{symbol.replace('=', '_')}_{interval}.csv"


def refresh(symbol: str, interval: str, cache_dir="data/raw", now=None) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.Ticker(symbol).history(period=MAX_PERIOD[interval], interval=interval, auto_adjust=False)
    if raw.empty:
        raise RuntimeError(f"no data returned for {symbol} {interval}")
    raw = raw.iloc[:-1]  # the newest bar may still be forming, so never store it
    raw.index = raw.index.tz_convert("America/New_York").tz_localize(None)
    raw.columns = [c.lower() for c in raw.columns]
    new = raw[COLUMNS]
    path = cache_path(symbol, interval, cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = pd.read_csv(path, index_col="datetime", parse_dates=True)
        new = pd.concat([old, new])
    new = new[~new.index.duplicated(keep="last")].sort_index()
    new.to_csv(path, index_label="datetime")
    return new


def load_bars(symbol: str, interval: str, cache_dir="data/raw", end: str | None = None) -> pd.DataFrame:
    path = cache_path(symbol, interval, cache_dir)
    df = pd.read_csv(path, index_col="datetime", parse_dates=True) if path.exists() else refresh(symbol, interval, cache_dir)
    return df[df.index < pd.Timestamp(end)] if end else df


def clean_bars(df: pd.DataFrame, interval_minutes: int, threshold: float = GAP_THRESHOLD) -> tuple[pd.DataFrame, dict]:
    """Repair the two Yahoo problems that would otherwise look like trading profit.

    Between back-to-back bars the open almost always equals the previous close, so a large gap there
    is one of two things:
      * Bad print: the bar's close returns near the previous close. The bad open is replaced, and
        the high and low are clipped to the repaired bar, because the true extremes are unknown.
      * Contract roll: the close stays shifted. All earlier prices are moved by the gap, so the
        joined series has no artificial jump.
    Gaps at the weekly and daily reopen are real market moves and are left alone.
    """
    out = df.copy().astype(float)
    out = out[(out[["open", "high", "low", "close"]] > 0).all(axis=1)]
    out = out[~out.index.duplicated(keep="first")].sort_index()
    step = out.index.to_series().diff().dt.total_seconds().div(60).to_numpy()
    report = {"bad_prints": [], "rolls": []}
    prices = ["open", "high", "low", "close"]
    for i in range(1, len(out)):
        if step[i] > interval_minutes:
            continue
        prev = out["close"].iat[i - 1]
        gap = out["open"].iat[i] - prev
        if abs(gap) <= threshold * prev:
            continue
        ts = out.index[i]
        if abs(out["close"].iat[i] - prev) < 0.5 * abs(gap):
            o, c = prev, out["close"].iat[i]
            out.iloc[i, out.columns.get_loc("open")] = o
            out.iloc[i, out.columns.get_loc("high")] = max(o, c)
            out.iloc[i, out.columns.get_loc("low")] = min(o, c)
            report["bad_prints"].append((str(ts), round(float(gap), 2)))
        else:
            out.iloc[:i, [out.columns.get_loc(p) for p in prices]] += gap
            report["rolls"].append((str(ts), round(float(gap), 2)))
    return out, report


def quarantine_days(report: dict) -> set:
    """Dates to skip for trading: any repair during the session, or two or more repairs in one day.

    Near rolls Yahoo can mix two contracts in one series, so the surrounding bars cannot be trusted
    even after repair. Features still use these bars, but no trade is simulated on those days.
    """
    events = [pd.Timestamp(t) for t, _ in report["bad_prints"] + report["rolls"]]
    counts = pd.Series(1, index=[e.date() for e in events]).groupby(level=0).sum() if events else pd.Series(dtype=int)
    bad = {e.date() for e in events if 9 <= e.hour <= 16}
    return bad | set(counts[counts >= 2].index)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Download and merge the latest free futures bars")
    ap.add_argument("--symbol", default="ES=F")
    ap.add_argument("--cache", default="data/raw")
    args = ap.parse_args()
    for iv in MAX_PERIOD:
        bars = refresh(args.symbol, iv, args.cache)
        print(f"{args.symbol} {iv}: {len(bars)} bars, {bars.index[0]} .. {bars.index[-1]}")
