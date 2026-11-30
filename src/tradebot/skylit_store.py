"""PRIVATE Skylit Heatseeker board history for the class model. Never share, upload, submit or publish these files.

Skylit API terms (https://www.skylit.ai/api-terms) allow building datasets and training models from API data
ONLY for models used privately for your own trading and research. So:
  * Files live in data/private_skylit/ (owner-only permissions) and must never leave this machine:
    not in a class submission, zip, repo, cloud drive, chat or slide.
  * Share only results, charts and the paper, with "Data: Skylit" and a link to skylit.ai, and never
    suggest Skylit made or endorses the work. Individual values only occasionally, never tables of them.
  * Code may be shared only if each user brings their own key; the key stays in ~/.skylit_env.
  * Pulls stay under the account rate limits (120/min, 2 historical requests in flight).

One snapshot per 5-minute session close (+20 s, as the live bot reads it) for SPXW, SPY and QQQ, nearest
expiration, gamma. 78 calls a day at 5 credits = about 390 credits a day.

    python -m tradebot.skylit_store --from 2026-08-27 --to 2026-11-09
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

NY = ZoneInfo("America/New_York")
SYMBOLS = ("SPXW", "SPY", "QQQ")
STORE = Path("data/private_skylit")
# NYSE closed (Skylit still returns snapshots on these days, so they must be skipped by date). Recheck yearly.
HOLIDAYS = {date(2025, 11, 27), date(2025, 12, 25), date(2026, 1, 1), date(2026, 1, 19), date(2026, 2, 16),
            date(2026, 4, 3), date(2026, 5, 25), date(2026, 6, 19), date(2026, 7, 3), date(2026, 9, 7),
            date(2026, 11, 26), date(2026, 12, 25), date(2027, 1, 1)}
STALE_SECONDS = 600   # a snapshot whose data is older than this (e.g. after a 1 pm half-day close) is dropped


def load_key() -> str:
    if os.environ.get("SKYLIT_API_KEY"):
        return os.environ["SKYLIT_API_KEY"]
    for line in (Path.home() / ".skylit_env").read_text().splitlines():
        if line.startswith("SKYLIT_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise SystemExit("No Skylit key found.")


def snapshot_times(day: date, every: int = 5) -> list[datetime]:
    """Session snapshots from 09:35:20 ET. every=15 gives a subset of the every=5 times (same grid)."""
    first = datetime.combine(day, datetime.strptime("09:35:20", "%H:%M:%S").time(), NY)
    return [first + timedelta(minutes=every * i) for i in range(390 // every)]


def _fresh(snap: dict) -> bool:
    as_of = snap.get("SPXW", {}).get("asOf")
    if not as_of:
        return False
    lag = datetime.fromisoformat(snap["at"]) - datetime.fromisoformat(as_of.replace("Z", "+00:00"))
    return lag.total_seconds() <= STALE_SECONDS


def day_path(day: date) -> Path:
    return STORE / f"boards_{day}.json.gz"


def load_day(day: date) -> list[dict] | None:
    p = day_path(day)
    return json.loads(gzip.decompress(p.read_bytes())) if p.exists() else None


def fetch(session, at: datetime) -> dict | None:
    params = {"symbols": ",".join(SYMBOLS), "at": at.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "metric": "gamma", "maxExpirations": 1}
    for attempt in range(5):
        r = session.get("https://api.skylit.ai/v1/historical", params=params, timeout=40)
        if r.status_code == 200:
            out = {"at": at.isoformat()}
            for s in r.json()["data"]["symbols"]:
                out[s["symbol"]] = {"spot": s["spot"], "asOf": s.get("asOf"),
                                    "strikes": [[x["strike"], x["value"]] for x in s.get("strikes", [])]}
            return out
        if r.status_code == 404:
            return None
        if r.status_code == 402:
            raise SystemExit("Out of Skylit credits.")
        time.sleep(float(r.headers.get("Retry-After", 2 + 3 * attempt)))
    r.raise_for_status()


def pull_day(session, day: date, every: int = 5) -> int:
    times = snapshot_times(day, every)
    first = fetch(session, times[0])
    as_of = (first or {}).get("SPXW", {}).get("asOf")
    if not as_of or datetime.fromisoformat(as_of.replace("Z", "+00:00")).astimezone(NY).date() != day:
        return 0   # market holiday: the replay would only repeat the previous session
    snaps = [x for x in [first] + [fetch(session, at) for at in times[1:]] if x and _fresh(x)]
    if snaps:
        STORE.mkdir(parents=True, exist_ok=True)
        os.chmod(STORE, 0o700)
        p = day_path(day)
        p.write_bytes(gzip.compress(json.dumps(snaps).encode()))
        os.chmod(p, 0o600)
    return len(snaps)


PRICES = STORE / "spx_1m.csv.gz"


def pull_spx_minutes(session, start: date, end: date) -> pd.DataFrame:
    """SPX 1-minute candles from Skylit Atlas (1 credit per call, about two weeks per call). PRIVATE."""
    parts, d = [], start
    while d <= end:
        stop = min(d + timedelta(days=13), end)
        a = int(datetime.combine(d, datetime.min.time(), NY).timestamp())
        b = int(datetime.combine(stop, datetime.max.time(), NY).timestamp())
        for attempt in range(8):
            r = session.get("https://atlas-api.skylit.ai/v1/history",
                            params={"symbol": "SPX", "resolution": 1, "from": a, "to": b}, timeout=60)
            if r.status_code != 429:
                break
            time.sleep(5 + 5 * attempt)   # shares the account rate limit with any board pull
        r.raise_for_status()
        j = r.json()
        if j.get("s") == "ok" and j.get("t"):
            parts.append(pd.DataFrame({"time": pd.to_datetime(j["t"], unit="s", utc=True).tz_convert(NY).tz_localize(None),
                                       "open": j["o"], "high": j["h"], "low": j["l"], "close": j["c"]}))
        d = stop + timedelta(days=1)
        time.sleep(3)
    df = pd.concat(parts).drop_duplicates("time").set_index("time").sort_index()
    return df[[t.date() not in HOLIDAYS for t in df.index]]


def save_spx_minutes(df: pd.DataFrame) -> None:
    STORE.mkdir(parents=True, exist_ok=True)
    os.chmod(STORE, 0o700)
    df.to_csv(PRICES, compression="gzip")
    os.chmod(PRICES, 0o600)


def load_spx_minutes() -> pd.DataFrame | None:
    return pd.read_csv(PRICES, index_col="time", parse_dates=["time"]) if PRICES.exists() else None


def main(argv=None):
    import requests

    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", required=True)
    ap.add_argument("--to", dest="end", required=True)
    ap.add_argument("--prices", action="store_true", help="pull SPX 1-minute candles (Atlas) instead of boards")
    ap.add_argument("--every", type=int, default=5, choices=(5, 15), help="minutes between snapshots")
    a = ap.parse_args(argv)
    s = requests.Session()
    s.headers["Authorization"] = "Bearer " + load_key()
    if a.prices:
        df = pull_spx_minutes(s, date.fromisoformat(a.start), date.fromisoformat(a.end))
        save_spx_minutes(df)
        print(f"SPX minutes: {len(df):,} rows, {df.index[0]} to {df.index[-1]}, saved privately.")
        return
    days = [d.date() for d in pd.bdate_range(a.start, a.end)]
    todo = [d for d in days if d not in HOLIDAYS and not day_path(d).exists()]
    print(f"{len(days)} weekdays, {len(todo)} to pull, about {len(todo) * 5 * (390 // a.every):,} credits. Private data: never share.")
    for i, d in enumerate(todo, 1):
        t0 = time.time()
        n = pull_day(s, d, a.every)
        print(f"{d}: {n} snapshots ({time.time() - t0:.0f}s) [{i}/{len(todo)}]", flush=True)


if __name__ == "__main__":
    main()
