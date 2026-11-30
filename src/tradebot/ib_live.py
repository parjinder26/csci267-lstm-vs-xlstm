"""Shows the frozen rules on current NQ prices: each Initial Balance finalist and each first-candle version. It reads prices only and cannot place orders.

    .venv/bin/python -m tradebot.ib_live                 # keep watching
    .venv/bin/python -m tradebot.ib_live --notify        # also show a Mac notification on each signal
    .venv/bin/python -m tradebot.ib_live --once          # one check, then quit
    .venv/bin/python -m tradebot.ib_live --replay 2026-10-20   # replay a saved day, bar by bar

Signals come from run_day, the same code the backtest uses, so the live rules cannot drift from the tested
rules. Output describes what the rules say. It is not advice, and every decision is yours. Yahoo prices can
lag, so always check the price on your trading platform before acting.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .futures_data import clean_bars, load_bars
from .ib_strategy import FINALISTS, IB_END, RUNNERS, SESSION_END, SESSION_OPEN, Params, Trade, run_day
from .popular_strategies import FIRST_CANDLE, T, first_candle_trade

NY = ZoneInfo("America/New_York")
BAR_MINUTES = 5
STALE_AFTER_SECONDS = 150  # beyond this past a bar's close, the bar counts as late


@dataclass
class Status:
    ibh: float | None
    ibl: float | None
    new_signal: Trade | None   # entry at the next bar's open, after the last completed bar
    open_trade: Trade | None   # still open under the rules
    closed: list[Trade]
    done_for_day: bool


def evaluate(bars_today: pd.DataFrame, p: Params) -> Status:
    """Replays today's completed bars through run_day, with an empty bar standing in for the next one."""
    t = np.array([x.time() for x in bars_today.index])
    ib = bars_today[(t >= SESSION_OPEN) & (t < IB_END)]
    ib_done = len(bars_today) and bars_today.index[-1].time() >= pd.Timestamp("2000-01-01 10:25").time()
    if not ib_done or len(ib) < 8:
        return Status(None, None, None, None, [], False)
    last = bars_today.iloc[-1]
    next_time = bars_today.index[-1] + pd.Timedelta(minutes=BAR_MINUTES)
    px = float(last["close"])
    probe = pd.DataFrame({"open": px, "high": px, "low": px, "close": px, "volume": 0.0}, index=[next_time])
    trades, _ = run_day(pd.concat([bars_today, probe]), [], {"breakout", "fade"}, p)
    new = next((x for x in trades if x.entry_time == next_time), None)
    finished = [x for x in trades if x.entry_time < next_time and x.reason not in ("close", "runner")]
    running = next((x for x in trades if x.entry_time < next_time and x.reason in ("close", "runner")), None)
    net = sum((x.points - 2 * p.cost_points_per_side) * p.point_value * p.contracts for x in finished)
    done = new is None and running is None and (net >= p.daily_goal or net <= -p.daily_loss or len(finished) >= p.max_trades)
    return Status(float(ib["high"].max()), float(ib["low"].min()), new, running, finished, done)


@dataclass
class FirstCandleStatus:
    new_signal: T | None = None   # entry at the second bar's open, known once the first bar has closed
    open_trade: T | None = None
    closed: T | None = None


MOVE_STOP = "    When the target is hit, move the stop to the target price. Stay in until that stop is hit or 4:00pm ET."


def evaluate_first_candle(bars_today: pd.DataFrame, exits, contracts: int, runner: bool = False) -> FirstCandleStatus:
    """Uses the same function as the backtest. Before the entry bar exists, the first bar's close stands in for its open."""
    if not len(bars_today) or bars_today.index[0].time() != SESSION_OPEN:
        return FirstCandleStatus()
    if len(bars_today) == 1:
        next_time = bars_today.index[0] + pd.Timedelta(minutes=BAR_MINUTES)
        px = float(bars_today["close"].iat[0])
        probe = pd.DataFrame({"open": px, "high": px, "low": px, "close": px, "volume": 0.0}, index=[next_time])
        return FirstCandleStatus(new_signal=first_candle_trade(pd.concat([bars_today, probe]), exits, contracts, runner=runner))
    t = first_candle_trade(bars_today, exits, contracts, runner=runner)
    if t is None:
        return FirstCandleStatus()
    session_over = bars_today.index[-1] + pd.Timedelta(minutes=BAR_MINUTES) >= pd.Timestamp.combine(bars_today.index[-1].date(), SESSION_END)
    return FirstCandleStatus(open_trade=t) if t.reason in ("close", "runner") and not session_over else FirstCandleStatus(closed=t)


def describe_first_candle(status: FirstCandleStatus, contracts: int, runner: bool = False) -> list[str]:
    if status.new_signal:
        s = status.new_signal
        return [f">>> RULE SIGNAL: {'LONG' if s.side > 0 else 'SHORT'} (first candle) at the next bar's open, {s.entry_time:%H:%M} ET",
                f"    reference price {s.entry:,.2f} | stop {s.entry - s.side * s.sl:,.2f} ({s.sl:,.1f} pts) | target {s.entry + s.side * s.tp:,.2f} ({s.tp:,.1f} pts)",
                f"    size in the rules: {contracts} MNQ. Check the live price on your platform and set levels from your actual fill."] + ([MOVE_STOP] if runner else [])
    if status.open_trade:
        o = status.open_trade
        return [f"Rules show an open {'LONG' if o.side > 0 else 'SHORT'} from {o.entry:,.2f} | stop {o.entry - o.side * o.sl:,.2f} | target {o.entry + o.side * o.tp:,.2f}"]
    if status.closed and runner and status.closed.reason == "target":
        return ["Target was hit. If you are still in, the stop belongs at the target price. No new trade today."]
    if status.closed:
        return [f"Today's trade is finished ({status.closed.reason}). One trade a day."]
    return []


def fetch_today(symbol: str, now: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    """Today's completed session bars, newest forming bar removed, in New York time."""
    import yfinance as yf

    raw = yf.Ticker(symbol).history(period="2d", interval="5m", auto_adjust=False)
    raw.index = raw.index.tz_convert("America/New_York").tz_localize(None)
    raw.columns = [c.lower() for c in raw.columns]
    raw = raw[["open", "high", "low", "close", "volume"]]
    return completed_session(raw, now)


def completed_session(raw: pd.DataFrame, now: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    done = raw[raw.index + pd.Timedelta(minutes=BAR_MINUTES) <= now]
    clean, report = clean_bars(done, BAR_MINUTES)
    today = clean[clean.index.normalize() == now.normalize()]
    t = np.array([x.time() for x in today.index])
    session = today[(t >= SESSION_OPEN) & (t < SESSION_END)] if len(today) else today
    return session, report


def profiles(contracts: int) -> dict[str, Params]:
    out = {name: Params(tp=tp, sl=sl, contracts=contracts) for name, (tp, sl) in FINALISTS.items()}
    out.update({name: Params(tp=tp, sl=sl, contracts=contracts, runner=True) for name, (tp, sl) in RUNNERS.items()})
    return out


def describe(status: Status, p: Params) -> list[str]:
    lines = []
    if status.new_signal:
        s = status.new_signal
        side = "LONG" if s.side > 0 else "SHORT"
        ref = s.entry
        lines += [f">>> RULE SIGNAL: {side} ({s.setup}) at the next bar's open, {s.entry_time:%H:%M} ET",
                  f"    reference price {ref:,.2f} | stop {ref - s.side * p.sl:,.2f} ({p.sl:g} pts) | target {ref + s.side * p.tp:,.2f} ({p.tp:g} pts)",
                  f"    size in the rules: {p.contracts} MNQ. Check the live price on your platform and set levels from your actual fill."]
        if p.runner:
            lines.append(MOVE_STOP)
    if status.open_trade:
        o = status.open_trade
        lines.append(f"Rules show an open {'LONG' if o.side > 0 else 'SHORT'} from {o.entry:,.2f} | stop {o.entry - o.side * p.sl:,.2f} | target {o.entry + o.side * p.tp:,.2f}")
    if status.done_for_day:
        lines.append("Daily limit reached under these rules. No more signals today.")
    return lines


def log_signal(s: Trade, path: Path, p: Params, name: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["logged_at", "target_stop", "entry_time", "setup", "side", "reference", "stop", "target"])
        w.writerow([datetime.now(NY).isoformat(timespec="seconds"), name, s.entry_time, s.setup, s.side, s.entry,
                    s.entry - s.side * p.sl, s.entry + s.side * p.tp])


def log_first_candle(s: T, path: Path, name: str) -> None:
    log_signal(Trade(s.entry_time.normalize(), s.entry_time, s.entry_time, "first_candle", s.side, s.entry, s.entry, 0.0, "", False),
               path, Params(tp=s.tp, sl=s.sl), name)


def notify(text: str) -> None:
    subprocess.run(["osascript", "-e", f'display notification "{text}" with title "MNQ rules"'], check=False)


def replay(day: str, symbol: str, cache: str, contracts: int) -> None:
    raw = load_bars(symbol, "5m", cache)
    bars, _ = clean_bars(raw, BAR_MINUTES)
    today = bars[bars.index.normalize() == pd.Timestamp(day)]
    t = np.array([x.time() for x in today.index])
    session = today[(t >= SESSION_OPEN) & (t < SESSION_END)]
    any_signal = False
    for name, cfg in FIRST_CANDLE.items():
        if len(session):
            status = evaluate_first_candle(session.iloc[:1], cfg["exits"], cfg["contracts"], cfg["runner"])
            if status.new_signal:
                any_signal = True
                print(f"[{session.index[0] + pd.Timedelta(minutes=BAR_MINUTES):%H:%M} close] {name}")
                print("\n".join(describe_first_candle(status, cfg["contracts"], cfg["runner"])))
    for n in range(1, len(session) + 1):
        for name, p in profiles(contracts).items():
            status = evaluate(session.iloc[:n], p)
            if status.new_signal:
                any_signal = True
                print(f"[{session.index[n - 1] + pd.Timedelta(minutes=BAR_MINUTES):%H:%M} close] target/stop {name}")
                print("\n".join(describe(status, p)))
    if not any_signal:
        print(f"No signals on {day}.")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="NQ=F")
    ap.add_argument("--contracts", type=int, default=3)
    ap.add_argument("--poll", type=int, default=20, help="seconds between price checks")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--notify", action="store_true")
    ap.add_argument("--replay")
    ap.add_argument("--cache", default="data/raw")
    ap.add_argument("--log", default="reports/ib_signals.csv")
    args = ap.parse_args(argv)
    finalists = profiles(args.contracts)
    print("MNQ Initial Balance rules monitor. Reads prices only and places no orders. Not advice.\n"
          "Prices may lag: confirm on your platform before acting. Flat by 4:00pm ET under these rules.\n")
    if args.replay:
        replay(args.replay, args.symbol, args.cache, args.contracts)
        return
    seen, last_line = set(), None
    while True:
        now = pd.Timestamp(datetime.now(NY)).tz_localize(None)
        try:
            bars, report = fetch_today(args.symbol, now)
            if len(bars):
                statuses = {name: evaluate(bars, p) for name, p in finalists.items()}
                close_at = bars.index[-1] + pd.Timedelta(minutes=BAR_MINUTES)
                age = (now - close_at).total_seconds()
                in_session = SESSION_OPEN <= now.time() < SESSION_END
                late = in_session and age > STALE_AFTER_SECONDS + BAR_MINUTES * 60
                head = f"{now:%H:%M:%S} ET | last bar closed {close_at:%H:%M} | price {bars['close'].iat[-1]:,.2f} | bar data age {age:,.0f}s" + (" | DATA LATE: DO NOT RELY ON THIS" if late else "")
                touched = [e for e in report["bad_prints"] + report["rolls"] if pd.Timestamp(e[0]).normalize() == now.normalize()]
                if touched:
                    head += " | DATA REPAIRED TODAY: CHECK YOUR CHART"
                first = next(iter(statuses.values()))
                body = []
                if first.ibh is None:
                    body.append("Building the Initial Balance (9:30-10:30 ET).")
                else:
                    body.append(f"IB high {first.ibh:,.2f} | IB low {first.ibl:,.2f} | range {first.ibh - first.ibl:,.2f}")
                    for name, st in statuses.items():
                        text = describe(st, finalists[name])
                        body.append(f"[{name}] " + (text[0] if text else "No signal."))
                        body += text[1:]
                fc = {name: evaluate_first_candle(bars, cfg["exits"], cfg["contracts"], cfg["runner"]) for name, cfg in FIRST_CANDLE.items()}
                for name, st in fc.items():
                    text = describe_first_candle(st, FIRST_CANDLE[name]["contracts"], FIRST_CANDLE[name]["runner"])
                    body.append(f"[{name}] " + (text[0] if text else "No trade today."))
                    body += text[1:]
                line = (close_at, tuple(body))
                if line != last_line or args.once:
                    print(head)
                    print("\n".join(body))
                    print()
                    last_line = line
                for name, st in statuses.items():
                    s = st.new_signal
                    if s and (name, s.entry_time, s.side) not in seen:
                        seen.add((name, s.entry_time, s.side))
                        log_signal(s, Path(args.log), finalists[name], name)
                        if args.notify:
                            notify(f"{name}: {'LONG' if s.side > 0 else 'SHORT'} {s.setup}. Check your chart.")
                for name, st in fc.items():
                    s = st.new_signal
                    if s and (name, s.entry_time, s.side) not in seen:
                        seen.add((name, s.entry_time, s.side))
                        log_first_candle(s, Path(args.log), name)
                        if args.notify:
                            notify(f"{name}: {'LONG' if s.side > 0 else 'SHORT'}. Check your chart.")
            elif args.once or last_line != "closed":
                print(f"{now:%H:%M:%S} ET | no session bars yet today. The session starts at 9:30 ET.\n")
                last_line = "closed"
        except Exception as exc:  # a brief data failure must be visible and must not stop the monitor
            print(f"{now:%H:%M:%S} ET | price check failed, no reading available: {exc}\n")
        if args.once:
            return
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
