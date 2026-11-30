import numpy as np
import pandas as pd
import pytest

from tradebot.candles import PATTERNS, candle_features
from tradebot.data import synthetic_ohlcv


def bars(rows, trend):
    """12 context bars (steadily falling or rising) followed by the given (o, h, l, c) bars."""
    step = -1 if trend == "down" else 1
    ctx = [(100 + step * i, 100.6 + step * i, 99.4 + step * i, 100 + step * (i + 0.5)) for i in range(12)]
    data = ctx + rows
    idx = pd.bdate_range("2024-01-01", periods=len(data))
    return pd.DataFrame(data, columns=["open", "high", "low", "close"], index=idx).assign(volume=1e6)


def last(df):
    return candle_features(df).iloc[-1]


def test_hammer_after_decline_and_hanging_man_after_rally():
    shape = lambda b: (b, b + 0.05, b - 2.0, b + 0.5)  # long lower wick, small body near the top
    assert last(bars([shape(85)], "down"))["cdl_hammer"] == 1
    assert last(bars([shape(115)], "up"))["cdl_hammer"] == -1


def test_shooting_star_after_rally():
    assert last(bars([(115, 117.5, 114.95, 115.5)], "up"))["cdl_star"] == -1


def test_engulfing():
    bull = bars([(88, 88.2, 86.8, 87), (86.8, 89.2, 86.7, 89)], "down")
    bear = bars([(112, 113.2, 111.8, 113), (113.2, 113.3, 110.8, 111)], "up")
    assert last(bull)["cdl_engulfing"] == 1
    assert last(bear)["cdl_engulfing"] == -1


def test_morning_star():
    df = bars([(90, 90.1, 86.9, 87), (86, 86.4, 85.6, 86.1), (86.5, 89.6, 86.4, 89.5)], "down")
    assert last(df)["cdl_three_bar_star"] == 1


def test_three_black_crows():
    df = bars([(114, 114.1, 111.9, 112), (112.5, 112.6, 110.4, 110.5), (111, 111.1, 108.9, 109)], "up")
    assert last(df)["cdl_three_soldiers"] == -1


def test_doji():
    assert last(bars([(100, 101, 99, 100.02)], "up"))["cdl_doji"] == 1


def test_patterns_only_use_past_bars():
    df = synthetic_ohlcv("2018-01-01", "2019-01-01")
    base = candle_features(df)
    k = df.index[100]
    altered = df.copy()
    altered.loc[altered.index > k, ["open", "high", "low", "close"]] *= np.random.default_rng(0).uniform(
        0.5, 2, size=(int((altered.index > k).sum()), 1))
    pd.testing.assert_frame_equal(base.loc[:k], candle_features(altered).loc[:k])


def test_patterns_fire_on_random_data():
    f = candle_features(synthetic_ohlcv("2010-01-01", "2020-01-01")).dropna()
    rates = (f[PATTERNS] != 0).mean()
    assert (rates > 0).sum() >= 8, rates
