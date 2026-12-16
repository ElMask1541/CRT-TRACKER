# CRT paper tracker

Replays the CRT 2pm deep-sweep rules every night on OANDA price data, tracks virtual trades
(nothing is ever traded) and sends a Telegram report.

- `config.yml` - what the messages include, pairs, and strategy settings
- `state/trades.csv` - every virtual trade (open and closed), times in UK time
- `state/daily_log.csv` - each pair, each session: setup or the reason there wasn't one
- `.github/workflows/daily.yml` - the nightly schedule

Setup steps are in the separate guide.
