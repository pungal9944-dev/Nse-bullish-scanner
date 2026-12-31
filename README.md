# NSE Bullish Swing Scanner (2–15 days)

A rules-based screener for education and research. It does not give sure-shot signals or investment advice.

## Contents
- `pine/nse_bullish_scanner.pine`: TradingView Pine v6 chart signals, dashboard, alerts
- `python/scanner.py`: scans a list of NSE stocks, writes CSV tables, backtests
- `.github/workflows/daily-scan.yml`: runs the scan each weekday at 18:00 IST

## TradingView
1. Open a **daily** NSE chart, paste the script into the Pine Editor, then **Add to chart**.
2. Set **Sector index** to match the stock (e.g. `NSE:CNXIT`, `NSE:BANKNIFTY`, `NSE:CNXPHARMA`).
3. Alerts: choose this indicator, then "Any alert() function call", once per bar close.
4. To scan a watchlist, add it to your favourites and use **Pine Screener** (availability depends on your plan); filter `Signal code` = 2.

Create the alerts again after changing inputs.

## Python
    pip install -r requirements.txt
    python python/scanner.py
    python python/scanner.py --backtest

`symbols.csv` is a small sample. For a wider scan, download the NIFTY 500 constituent CSV from the NSE Indices site
(it has `Symbol` and `Industry` columns) and pass it with `--symbols`.
For delivery strength, pass NSE's `sec_bhavdata_full` file with `--delivery`.

## Signal rules
**BUY** needs score ≥ 80 **and** every hard filter: pattern, RSI 50–80 rising, price above a rising stacked EMA set,
volume ≥ 1.5×, strong close, risk ≤ 8%, ≥ 1.5R room to resistance, turnover ≥ ₹10 cr, NIFTY above 50 EMA,
weekly uptrend, stock and sector beating NIFTY, ADX ≥ 20, not over-extended.
**WATCH**: score ≥ 65 without all filters. **AVOID**: the rest.

Entry is 0.1% above the signal candle's high, valid for 3 sessions, skipped on a gap above 3%.
Targets are 2R and 3R. The stop trails at 2.5 ATR and moves to breakeven after Target 1.

## Before you trade
- Run the backtest and judge by **average R** and **profit factor**, not win rate alone.
- Today's stock list applied to past years has survivorship bias, so results look better than reality.
- Check results dates, corporate actions, ASM/GSM surveillance lists and news yourself.
- Risk a fixed small share of capital per trade: quantity = money at risk ÷ (entry − stop).
- Gaps can fill your stop far below its level.

## Limitations
- Chart patterns are algorithmic approximations; confirm them by eye.
- Yahoo Finance data is unofficial and can be late or wrong.
- Pine and Python use the same rules but their data feeds differ, so results may not match exactly.
- Python takes sector strength from the industry median in your list; Pine uses the index you choose.
