# MNQ bot status (paused 2026-11-05)

Paused by choice. Rules are in `docs/STRATEGY_IB.md`. No version has proven an edge.

**Rules in place:** 3 MNQ by default, at most 3 trades a day, stop at +$300 or -$150 (checked when a trade closes).
**Versions in the new-days test, counted from 2026-11-06:** first-hour range 60/30, 60/40, 30/20, 60/20 move stop, 120/40 move stop; first candle 60/20 move stop, 60/30. Do not change them based on later results.

**Resume:**
    cd ~/Developer/"267 deep learning"
    .venv/bin/python -m tradebot.ib_live --notify     # monitor, start before 9:30 ET
    .venv/bin/python -m tradebot.ib_forward           # score new days after the close

**Do this at least every 6 weeks, even on break:** `.venv/bin/python -m tradebot.ib_forward`. It saves new 5-minute bars locally. Yahoo keeps about 60 days of them, so a longer gap loses test days for good.

**Still open:** Yahoo live lag has never been measured. Topstep questions: external data feed rule, AI reading the chart, free practice account. Free Alpaca minute data would allow a proper test of zones and exits. `run_all` still treats zones touched on earlier days as fresh (zones are not in the live rules). README not updated. Class deliverables not started.
