"""Live CALLS/PUTS alerts from the Transformer move model. Reads free Yahoo ES bars; places no orders.

    .venv/bin/python -m tradebot.move_live --notify     # start before 9:30 ET (6:30 PT)

At start it trains the Transformer (5 seeds, averaged) on every earlier day except the last 5, picks the alert
threshold on those 5 days, then checks each new 5-minute close. The rules match the backtest in move_model.py:
alert when P(+10 first) or P(-10 first) reaches the threshold and beats the other side, at most 3 a day, one at a
time (30 minutes apart), no alerts whose 30-minute window would run past 16:00 ET. Unproven model, not advice.
"""
from __future__ import annotations

import argparse
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.preprocessing import StandardScaler

from .futures_data import clean_bars, load_bars, refresh
from .move_model import _fit_neural, _windows, alerts, build_move_data, pick_threshold

NY, PT = ZoneInfo("America/New_York"), ZoneInfo("America/Los_Angeles")
SEEDS = (0, 1, 2, 3, 4)
LAST_BAR_START = (15, 25)   # a 30-minute window from the next open must end by 16:00


ATLAS_DAYS = 60   # about what Yahoo keeps, so training size matches the Yahoo version


def atlas_minutes(session, since):
    """SPX minutes from Skylit Atlas since `since` (1 credit). PRIVATE: kept in memory only, never saved here."""
    from .skylit_store import pull_spx_minutes
    m = pull_spx_minutes(session, since, datetime.now(NY).date())
    done = pd.Timestamp(datetime.now(NY).replace(tzinfo=None)) - pd.Timedelta(minutes=1)
    return m[m.index <= done]          # a minute is stamped by its start; drop the one still forming


def load_atlas(cfg, minutes):
    from .move_model import CLOSE, OPEN
    m = minutes[[OPEN <= x.time() < CLOSE for x in minutes.index]]
    b = m.resample("5min", label="left", closed="left").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    now = pd.Timestamp(datetime.now(NY).replace(tzinfo=None))
    b = b[b.index + pd.Timedelta(minutes=5) <= now]   # only finished 5-minute bars
    if len(b) and b.index[-1] + pd.Timedelta(minutes=4) not in m.index:
        b = b.iloc[:-1]                                # its last minute is not published yet: wait for it
    b["volume"] = 1.0
    t = cfg["target"]
    groups = [g for g in cfg["features"]["groups"] if g != "volume"]   # SPX has no volume
    return build_move_data(_keep_newest(b), groups, t["move_points"], t["horizon_bars"], t["cost_points"], set())


def _keep_newest(bars):
    """build_features drops the last row (it has no next bar for its unused `next_ret` label), so live alerts
    were always one bar behind. A copy of the newest bar is added after it and then dropped instead.
    No feature looks ahead (only next_ret does), so the newest real bar's features are unchanged."""
    if not len(bars):
        return bars
    pad = bars.iloc[[-1]].copy()
    pad.index = pad.index + pd.Timedelta(minutes=5)
    return pd.concat([bars, pad])


def load(cfg):
    d = cfg["data"]
    refresh(d["symbol"], d["interval"], d["cache_dir"])
    bars, _ = clean_bars(load_bars(d["symbol"], d["interval"], d["cache_dir"]), d["minutes"])
    t = cfg["target"]
    return build_move_data(_keep_newest(bars), cfg["features"]["groups"], t["move_points"], t["horizon_bars"], t["cost_points"], set())


def train(cfg, data, today):
    """Models, scaler and threshold from days before today only."""
    w = cfg["window"]
    days = sorted({x for x in set(data.day[data.usable]) if x < today})
    rows = np.arange(len(data.day))
    pick = lambda ds: rows[np.isin(data.day, ds) & data.usable & (rows >= w - 1)]  # noqa: E731
    tr, va = pick(days[:-5]), pick(days[-5:])
    scaler = StandardScaler().fit(data.x[tr])
    xs = np.clip(scaler.transform(data.x), -8, 8).astype(np.float32)
    models = [_fit_neural("transformer", xs, data.label, tr, va, w, cfg["training"], s) for s in SEEDS]
    with torch.no_grad():
        pv = np.mean([torch.softmax(m(_windows(xs, va, w)), -1).numpy() for m in models], axis=0)
    th = pick_threshold(data, va, pv, cfg["threshold_grid"], cfg["max_alerts_per_day"], cfg["min_val_alerts"])
    check = alerts(data, va, pv, th, cfg["max_alerts_per_day"]) if th is not None else None
    return models, scaler, th, days, check


def probs_now(cfg, data, models, scaler):
    w = cfg["window"]
    xs = np.clip(scaler.transform(data.x), -8, 8).astype(np.float32)
    r = np.array([len(data.day) - 1])
    with torch.no_grad():
        return np.mean([torch.softmax(m(_windows(xs, r, w)), -1).numpy()[0] for m in models], axis=0)


def notify(text):
    # a banner vanishes in seconds; this alert box stays on screen until clicked (or 15 min), without pausing the bot
    subprocess.Popen(["osascript", "-e", f'display alert "Move model" message "{text}" giving up after 900'],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("\a", end="", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/move_5m.yaml")
    ap.add_argument("--notify", action="store_true")
    ap.add_argument("--atlas", action="store_true", help="live SPX minutes from Skylit Atlas (about 80-200 credits a day) instead of delayed Yahoo ES")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(a.config).read_text())
    today = datetime.now(NY).date()
    src = "live SPX minutes from Skylit Atlas, Data: Skylit (skylit.ai)" if a.atlas else "free Yahoo ES bars"
    print(f"Move model live alerts (Transformer, price only, {src}). Places no orders. Unproven, not advice.")
    if a.atlas:
        import requests
        from .skylit_store import load_key, load_spx_minutes
        session = requests.Session()
        session.headers["Authorization"] = "Bearer " + load_key()
        store = load_spx_minutes()
        start = today - timedelta(days=ATLAS_DAYS * 7 // 5 + 7)
        store = store[store.index.date >= start] if store is not None else None
        since = (store.index[-1].date() + timedelta(days=1)) if store is not None and len(store) else start
        minutes = pd.concat([x for x in (store, atlas_minutes(session, since)) if x is not None])
        minutes = minutes[~minutes.index.duplicated(keep="last")].sort_index()
        data = load_atlas(cfg, minutes)
    else:
        data = load(cfg)
    models, scaler, th, days, check = train(cfg, data, today)
    print(f"Trained on {len(days) - 5} days, threshold picked on {days[-5]}..{days[-1]}: {th}")
    if th is None:
        print("No threshold passed validation, so this model gives no alerts today.")
        return
    if check is not None and len(check):
        print(f"Validation days: {len(check)} alerts, {check['hit'].mean():.0%} reached 10 points first, {check['points'].sum():+.1f} points after costs.")
    print("Prices are SPX itself.\n" if a.atlas else "ES moves about point for point with SPX. Check the price on your platform.\n")
    sent, last_alert, seen = 0, None, None
    while True:
        now = datetime.now(NY)
        if now.weekday() >= 5 or now.hour >= 16:
            print("Session over.")
            return
        try:
            if now.time() >= datetime.strptime("09:35", "%H:%M").time():
                if a.atlas:
                    # Atlas can publish a bar's last minute a minute or more late: re-check every 15 s (1 credit each)
                    # until the bar that just closed is complete, for up to 3 minutes
                    want = pd.Timestamp(now.replace(tzinfo=None)).floor("5min") - pd.Timedelta(minutes=5)
                    for _ in range(12):
                        fresh = atlas_minutes(session, today)
                        minutes = pd.concat([minutes[minutes.index.date < today], fresh])
                        data = load_atlas(cfg, minutes)
                        if data.index[-1] >= want:
                            break
                        time.sleep(15)
                else:
                    data = load(cfg)
                bar = data.index[-1]
                if bar.date() == today and bar != seen:
                    seen = bar
                    p = probs_now(cfg, data, models, scaler)
                    end = (bar + timedelta(minutes=5)).tz_localize(NY)
                    lag = (datetime.now(NY) - end).total_seconds()
                    line = (f"{end.astimezone(PT):%H:%M} PT bar | up first {p[1]:.0%} | down first {p[2]:.0%} | "
                            f"neither {p[0]:.0%} | arrived {lag:.0f}s after close")
                    side = 1 if p[1] >= th and p[1] > p[2] else -1 if p[2] >= th and p[2] > p[1] else 0
                    open_ok = (bar.hour, bar.minute) <= LAST_BAR_START   # no daily cap (user's choice, 2026-11-12)
                    # no repeat of the SAME side within 30 minutes (it would be one move); the other side can alert any time
                    free = last_alert is None or side != last_alert[1] or bar - last_alert[0] >= timedelta(minutes=30)
                    print(line)
                    if side and open_ok and free:
                        sent, last_alert = sent + 1, (bar, side)
                        msg = (f"{'CALLS' if side > 0 else 'PUTS'}: model gives {max(p[1], p[2]):.0%} for "
                               f"{'+10' if side > 0 else '-10'} SPX points first in the next 30 min (alert {sent} today)")
                        print(">>> " + msg)
                        if a.notify:
                            notify(msg)
        except Exception as exc:
            print(f"{now:%H:%M:%S} ET | update failed: {type(exc).__name__}. No alert from this check.")
        now = datetime.now(NY)
        time.sleep(300 - (now.minute % 5 * 60 + now.second) + (30 if a.atlas else 25))


if __name__ == "__main__":
    main()
