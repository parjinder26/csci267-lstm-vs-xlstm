# MNQ Initial Balance strategy (practice-test version)

Candidate rules frozen on 2026-11-05 for testing on later data. Not proven: based on 50 sessions, and chosen from 48 tested combinations.
Educational research, not financial advice.

- **Market:** MNQ, signals from NQ prices. Trades 3 contracts (chosen 2026-11-05).
- **Initial Balance:** high (IBH) and low (IBL) of 09:30-10:30 New York time.
- **Timeframe:** completed 5-minute bars. Entries from 10:30 to 15:30.
- **Breakout:** a bar closes above IBH, buy; closes below IBL, sell. Enter at the next bar's open.
- **Range fade:** after a close outside the IB, a bar closes back inside. Enter toward the range at the next bar's open. Each setup can trigger once per side per day.
- **Exit finalists, target/stop in points, frozen 2026-11-05:** 60/30 (your pick), 60/40 (strongest on the hourly history), 30/20 (the original rules). Anything still open closes by 16:00. Do not change these based on later results.
- **Daily limits (set 2026-11-05):** at most 3 trades. Stop for the day once closed net profit reaches $300 or closed net loss reaches $150. Limits are checked when a trade closes, so a losing trade can end the day past -$150. On 3 MNQ: one 60-point win (+$353) ends the day. A 40-point or 30-point stop loses more than $150, so one loss ends the day. A 20-point stop (-$127) allows a second trade, and two losses end the day at about -$253.
- **Money per trade (3 MNQ), including $0.61 fees and 1 tick of slippage per side per contract:** 60/30 is about +$353 / -$187; 60/40 is about +$353 / -$247; 30/20 is about +$173 / -$127; 60/20 is about +$353 / -$127.
- **Topstep 50K limits to respect:** $2,000 end-of-day trailing max loss, $1,000 daily loss, flat by 3:10pm CT. Recheck these before use.

Supply and demand zones are not in this version. In testing, the zone filter removed trades without a clear benefit, and zone retests produced only 12 trades. Zone retests stay on the watch list until more data is available.

## 3:1 with the stop moved to the target (added 2026-11-05)

The Initial Balance rules above also run as "60/20 move stop" (about +$353 / -$127 on 3 MNQ) and "120/40 move stop" (about +$713 / -$247 on 3 MNQ). When the target is hit, move the stop to the target price and stay in until that stop is hit or 16:00. In the test, the worst case takes only the target, and the best case keeps the trade running if the target candle closed beyond the target. A single candle can't show which happened.

## First-candle versions (added to the new-days test on 2026-11-05)

Also not proven. These were picked after looking at backtests, and new days are the fair test.

- **Signal:** the first 5-minute candle of the session (09:30-09:35 New York time). Green candle, buy. Red candle, sell. A candle that closes at its open means no trade. Enter at the 09:35 open. One trade a day.
- **Version 1, 3 MNQ, 3:1:** 60-point target, 20-point stop, about +$353 / -$127 with costs. When the target is hit, move the stop to the target price and stay in until that stop is hit or 16:00.
- **Version 2, 3 MNQ:** fixed 60-point target and 30-point stop, about +$353 / -$187 per trade with costs.
- **Exit:** anything still open closes by 16:00.
- These run separately from the Initial Balance rules and from each other. Their signals can disagree. Together, the test results do not show what would happen if every signal were taken at once.

Live monitor (reads prices only, places no orders): `.venv/bin/python -m tradebot.ib_live --notify`
Replay a saved day: `.venv/bin/python -m tradebot.ib_live --replay 2026-10-20`
Signals are logged to `reports/ib_signals.csv`.

No-account test on days after the freeze: `.venv/bin/python -m tradebot.ib_forward`

Backtest: `.venv/bin/python -m tradebot.ib_strategy`
Add new data every few weeks first: `.venv/bin/python -m tradebot.futures_data --symbol 'NQ=F'`
