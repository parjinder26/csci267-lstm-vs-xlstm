"""Classic candlestick patterns as model features. Works on any bar size (daily, 1h, 5m...).

Every column at row t uses bars t, t-1, t-2 only (never later bars), so it is known at close t.
Signed columns: +1 = bullish version of the pattern, -1 = bearish version, 0 = not present.
Trend context ("after a decline" vs "after a rally") is the close vs its 10-bar average as of bar t-1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PATTERNS = [
    "cdl_doji",          # tiny body: indecision (unsigned)
    "cdl_spinning_top",  # small body, wicks on both sides (unsigned)
    "cdl_marubozu",      # full body, almost no wicks
    "cdl_hammer",        # +1 hammer (after decline), -1 hanging man (after rally)
    "cdl_star",          # +1 inverted hammer (after decline), -1 shooting star (after rally)
    "cdl_engulfing",     # +1 bullish engulfing, -1 bearish engulfing
    "cdl_harami",        # +1 bullish harami, -1 bearish harami
    "cdl_piercing",      # +1 piercing line, -1 dark cloud cover
    "cdl_three_bar_star",  # +1 morning star, -1 evening star
    "cdl_three_soldiers",  # +1 three white soldiers, -1 three black crows
    "cdl_tweezer",       # +1 tweezer bottom, -1 tweezer top
]
SHAPE = ["cdl_body", "cdl_upper_wick", "cdl_lower_wick"]  # candle anatomy as fractions of range


def candle_features(df: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c = (df[k].astype(float) for k in ("open", "high", "low", "close"))
    rng = (h - l).replace(0, np.nan)
    body = (c - o).abs()
    top, bot = np.maximum(o, c), np.minimum(o, c)
    upper, lower = h - top, bot - l
    green, red = c > o, c < o
    mid = (o + c) / 2

    def prev(s, k=1):
        return s.shift(k)

    sma10 = c.rolling(10).mean()
    downtrend = prev(c) < prev(sma10)
    uptrend = prev(c) > prev(sma10)
    long_body = body >= 0.6 * rng
    small_body = body <= 0.3 * rng

    f = pd.DataFrame(index=df.index)
    f["cdl_doji"] = body <= 0.1 * rng
    f["cdl_spinning_top"] = (body > 0.1 * rng) & small_body & (upper > body) & (lower > body)
    f["cdl_marubozu"] = _signed(body >= 0.9 * rng, green, red)

    hammer_shape = (lower >= 2 * body) & (upper <= 0.1 * rng) & (body > 0.05 * rng)
    f["cdl_hammer"] = _signed(hammer_shape, downtrend, uptrend)
    star_shape = (upper >= 2 * body) & (lower <= 0.1 * rng) & (body > 0.05 * rng)
    f["cdl_star"] = _signed(star_shape, downtrend, uptrend)

    p_body, p_top, p_bot = prev(body), prev(top), prev(bot)
    p_green, p_red = prev(green), prev(red)
    f["cdl_engulfing"] = _signed(
        (top >= p_top) & (bot <= p_bot) & (body > p_body),
        p_red & green, p_green & red)
    f["cdl_harami"] = _signed(
        prev(long_body) & (top < p_top) & (bot > p_bot),
        p_red & green, p_green & red)
    p_mid = prev(mid)
    f["cdl_piercing"] = _signed(
        prev(long_body),
        p_red & green & (o < prev(c)) & (c > p_mid) & (c < prev(o)),
        p_green & red & (o > prev(c)) & (c < p_mid) & (c > prev(o)))

    mid2 = prev(mid, 2)
    star_middle = prev(small_body) & prev(long_body, 2) & long_body
    f["cdl_three_bar_star"] = _signed(
        star_middle,
        prev(red, 2) & green & (prev(top) < prev(bot, 2)) & (c > mid2),
        prev(green, 2) & red & (prev(bot) > prev(top, 2)) & (c < mid2))

    rising = (c > prev(c)) & (prev(c) > prev(c, 2))
    falling = (c < prev(c)) & (prev(c) < prev(c, 2))
    opens_inside = (o >= p_bot) & (o <= p_top) & (prev(o) >= prev(bot, 2)) & (prev(o) <= prev(top, 2))
    f["cdl_three_soldiers"] = _signed(
        opens_inside & long_body & prev(long_body) & prev(long_body, 2),
        green & p_green & prev(green, 2) & rising,
        red & p_red & prev(red, 2) & falling)

    tol = 0.001 * c
    f["cdl_tweezer"] = _signed(
        pd.Series(True, index=df.index),
        downtrend & p_red & green & ((l - prev(l)).abs() <= tol),
        uptrend & p_green & red & ((h - prev(h)).abs() <= tol))

    f["cdl_body"] = (c - o) / rng
    f["cdl_upper_wick"] = upper / rng
    f["cdl_lower_wick"] = lower / rng
    f = f.astype(float)
    # Zero-range bars have no defined shape; a NaN only from missing history stays NaN.
    flat = (h - l) == 0
    f.loc[flat & prev(c).notna()] = f.loc[flat & prev(c).notna()].fillna(0.0)
    f[PATTERNS] = f[PATTERNS].where(sma10.shift(1).notna())
    return f


def _signed(shape, bull, bear) -> pd.Series:
    shape, bull, bear = (pd.Series(s).fillna(False).astype(bool) for s in (shape, bull, bear))
    return (shape & bull).astype(float) - (shape & bear).astype(float)
