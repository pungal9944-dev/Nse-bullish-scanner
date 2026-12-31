"""NSE bullish swing scanner and backtest. Mirrors the Pine script rules.

  python python/scanner.py                        # scan symbols.csv
  python python/scanner.py --symbols nifty500.csv # scan your own list
  python python/scanner.py --backtest             # measure past hit rate
"""
import argparse, sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

CFG = dict(rsi_max=80, adx_min=20, max_ext=10, vol_min=1.5, min_turnover_cr=10,
           pv=5, tol=0.03, atr_mult=1.5, trail_mult=2.5, max_risk=8, min_room=1.5,
           buy=80, watch=65, rs_len=63)


def rma(s, n):
    return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def indicators(df):
    d = df.copy()
    o, h, l, c, v = d.Open, d.High, d.Low, d.Close, d.Volume
    for n in (20, 50, 100, 200):
        d[f"e{n}"] = c.ewm(span=n, adjust=False).mean()
    delta = c.diff()
    d["rsi"] = 100 - 100 / (1 + rma(delta.clip(lower=0), 14) / rma((-delta).clip(lower=0), 14))
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    d["atr"] = rma(tr, 14)
    up, dn = h.diff(), -l.diff()
    dip = 100 * rma(up.where((up > dn) & (up > 0), 0.0), 14) / d.atr
    dim = 100 * rma(dn.where((dn > up) & (dn > 0), 0.0), 14) / d.atr
    d["dip"], d["dim"] = dip, dim
    d["adx"] = rma(100 * (dip - dim).abs() / (dip + dim), 14)
    d["avgvol"] = v.rolling(20).mean().shift()
    d["volratio"] = v / d.avgvol
    d["turnover"] = (c * v).rolling(20).mean() / 1e7
    obv = (np.sign(delta).fillna(0) * v).cumsum()
    d["accum"] = obv > obv.ewm(span=20, adjust=False).mean()
    d["dryup"] = v.rolling(5).mean().shift() < d.avgvol
    # completed higher-timeframe bars only
    wk = c.resample("W-FRI").last().dropna()
    wk_ok = (wk > wk.ewm(span=20, adjust=False).mean()).shift()
    d["weekly_ok"] = wk_ok.reindex(d.index, method="bfill").fillna(False).astype(bool)
    for freq, key in (("W-FRI", "pw"), ("M", "pm")):
        per = d.index.to_period(freq)
        g = d.groupby(per).agg(H=("High", "max"), L=("Low", "min")).shift()
        d[key + "h"], d[key + "l"] = g.H.reindex(per).values, g.L.reindex(per).values
    return d


def candle_patterns(d):
    o, h, l, c = d.Open, d.High, d.Low, d.Close
    body = (c - o).abs()
    upw = h - np.maximum(o, c)
    dnw = np.minimum(o, c) - l
    avg = body.rolling(14).mean()
    bull, bear = c > o, c < o
    d1, d2, d3 = (c.shift(k) < c.shift(k + 5) for k in (1, 2, 3))
    o1, c1, o2, c2 = o.shift(), c.shift(), o.shift(2), c.shift(2)
    bull1, bear1 = c1 > o1, c1 < o1
    big = body > avg * 0.8
    # listed in priority order
    return {
        "Morning Star": d3 & (c2 < o2) & (body.shift(2) > avg.shift(2)) & (body.shift() < body.shift(2) * .4) & bull & (c > (o2 + c2) / 2),
        "Three White Soldiers": bull & bull1 & (c2 > o2) & (c > c1) & (c1 > c2) & big & big.shift(1, fill_value=False) & big.shift(2, fill_value=False) & (upw < body * .4),
        "Three Outside Up": d2 & (c2 < o2) & bull1 & (o1 <= c2) & (c1 >= o2) & bull & (c > c1),
        "Three Inside Up": d2 & (c2 < o2) & bull1 & (o1 > c2) & (c1 < o2) & bull & (c > o2),
        "Bullish Engulfing": d1 & bear1 & bull & (o <= c1) & (c >= o1) & (body > body.shift()),
        "Piercing Line": d1 & bear1 & (o < c1) & (c > (o1 + c1) / 2) & (c < o1),
        "Hammer": d1 & (body > 0) & (dnw >= 2 * body) & (upw <= body),
        "Inverted Hammer": d1 & (body > 0) & (upw >= 2 * body) & (dnw <= body),
        "Bullish Harami": d1 & bear1 & bull & (o > c1) & (c < o1),
        "Tweezer Bottom": d1 & bear1 & bull & ((l - l.shift()).abs() <= d.atr * .1),
    }


def evaluate(df, bench, start=260):
    """One row per bar from `start`. Uses only data available at that bar."""
    cfg, tol, pv = CFG, CFG["tol"], CFG["pv"]
    d = indicators(df)
    candles = candle_patterns(d)
    b = bench.reindex(d.index).ffill()
    mkt_ok = (b > b.ewm(span=50, adjust=False).mean()).values
    rs = ((d.Close / d.Close.shift(cfg["rs_len"]) - 1) - (b / b.shift(cfg["rs_len"]) - 1)) * 100
    O, H, L, C = (d[k].values for k in ("Open", "High", "Low", "Close"))
    R = d.rsi.values
    cols = {k: d[k].values for k in d.columns}
    hi20 = d.High.rolling(20).max().shift().values
    hi50 = d.High.rolling(50).max().shift().values
    lo20 = d.Low.rolling(20).min().shift().values
    lo10 = d.Low.rolling(10).min().values
    sma20 = d.Close.rolling(20).mean().values
    phs, pls, out = [], [], []  # pivots newest first: (price, bar, rsi)
    brk_level, brk_bar, last_div = None, None, -999

    for i in range(len(d)):
        j = i - pv
        if j >= pv:
            if H[j] == H[j - pv:i + 1].max():
                phs = [(H[j], j, R[j])] + phs[:5]
            if L[j] == L[j - pv:i + 1].min():
                if pls and L[j] < pls[0][0] and R[j] > pls[0][2]:
                    last_div = i
                pls = [(L[j], j, R[j])] + pls[:5]
        if i > 0 and C[i] > hi20[i] and cols["volratio"][i] >= cfg["vol_min"]:
            brk_level, brk_bar = hi20[i], i
        if i < start:
            continue

        c, p = C[i], C[i - 1]
        crossed = lambda level: c > level >= p
        chart, pat_low, hhhl = {}, None, False
        if len(pls) >= 2 and len(phs) >= 2:
            (l1, b1, _), (l2, b2, _) = pls[:2]
            (h1, hb1, _), (h2, hb2, _) = phs[:2]
            hhhl = h1 > h2 and l1 > l2
            if abs(l1 / l2 - 1) <= tol and b1 - b2 >= 10 and i - b2 <= 150:
                if crossed(H[b2:b1 + 1].max()):
                    chart["Double Bottom"], pat_low = True, min(l1, l2)
            sh, sl = (h1 - h2) / max(hb1 - hb2, 1), (l1 - l2) / max(b1 - b2, 1)
            upper, upper_prev = h1 + sh * (i - hb1), h1 + sh * (i - 1 - hb1)
            lower = l1 + sl * (i - b1)
            recent = i - min(b2, hb2) <= 120
            if recent and h1 < h2 and l1 < l2 and sh < sl and c > upper and p <= upper_prev:
                chart["Falling Wedge"], pat_low = True, l1
            flat, top = abs(h1 / h2 - 1) <= tol / 2, max(h1, h2)
            if recent and flat and l1 > l2 * (1 + tol / 2) and crossed(top):
                chart["Ascending Triangle"], pat_low = True, l1
            if recent and flat and abs(l1 / l2 - 1) <= tol / 2 and crossed(top):
                chart["Bullish Rectangle"], pat_low = True, min(l1, l2)
            if (recent and hhhl and sl > 0 and abs(sh - sl) <= .35 * abs(sl) and upper > lower
                    and c > O[i] and lower < c < lower + (upper - lower) / 3):
                chart["Rising Channel"] = True
        if len(pls) >= 3:
            a1, a2, a3 = (x[0] for x in pls[:3])
            c1, c3 = pls[0][1], pls[2][1]
            if i - c3 <= 200 and crossed(H[c3:c1 + 1].max()):
                lo3 = min(a1, a2, a3)
                if max(a1, a2, a3) / lo3 - 1 <= tol:
                    chart["Triple Bottom"], pat_low = True, lo3
                if a2 < a1 * (1 - tol) and a2 < a3 * (1 - tol) and abs(a1 / a3 - 1) <= 2 * tol:
                    chart["Inverse H&S"], pat_low = True, lo3

        # flag / pennant
        fh, fl = H[i - 7:i].max(), L[i - 7:i].min()
        ph_, pl_ = H[i - 18:i - 6].max(), L[i - 18:i - 6].min()
        if (C[i - 8] / C[i - 18] - 1 >= .08 and ph_ > pl_ and fh - fl < .5 * (ph_ - pl_)
                and fl > pl_ + .5 * (ph_ - pl_) and c > fh):
            r1 = H[i - 6:i - 3].max() - L[i - 6:i - 3].min()
            r2 = H[i - 3:i].max() - L[i - 3:i].min()
            chart["Bullish Pennant" if r2 < r1 * .7 else "Bullish Flag"] = True
        # rounding bottom
        rim = max(H[i - 79:i - 59].max(), H[i - 20:i].max())
        left, mid, right = sma20[i - 60], sma20[i - 30], sma20[i - 1]
        if mid < left * .95 and mid < right * .95 and L[i - 59:i - 19].min() < rim * .88 and crossed(rim):
            chart["Rounding Bottom"] = True
        # cup and handle
        cl, clow, cr = H[i - 89:i - 64].max(), L[i - 64:i - 9].min(), H[i - 29:i - 9].max()
        hlow, hhigh = L[i - 10:i].min(), H[i - 10:i].max()
        if (clow < cl * .88 and abs(cr / cl - 1) <= .05 and hlow > cr - (cr - clow) * .5
                and hhigh <= cr * 1.01 and crossed(hhigh)):
            chart["Cup and Handle"] = True

        breakout = c > hi20[i]
        order = ["Inverse H&S", "Cup and Handle", "Triple Bottom", "Double Bottom", "Ascending Triangle",
                 "Falling Wedge", "Bullish Pennant", "Bullish Flag", "Bullish Rectangle",
                 "Rounding Bottom", "Rising Channel"]
        chart_name = next((n for n in order if n in chart), "20D Breakout" if breakout else "")
        candle_name = next((n for n, s in candles.items() if s.iat[i]), "")

        x = {k: cols[k][i] for k in cols}
        above = all(c > x[f"e{n}"] for n in (20, 50, 100, 200))
        stacked = x["e20"] > x["e50"] > x["e100"] > x["e200"]
        sloping = all(cols[f"e{n}"][i] > cols[f"e{n}"][i - 5] for n in (20, 50, 100, 200))
        rsi, vr = x["rsi"], x["volratio"]
        rising = rsi > R[i - 3]
        x60 = rsi > 60 >= R[i - 1]
        div = i - last_div <= 10
        rng = max(H[i] - L[i], .01)
        strong = (c - L[i]) / rng >= .7 and (H[i] - max(O[i], c)) / rng <= .3
        retest = brk_bar is not None and 2 <= i - brk_bar <= 10 and L[i] <= brk_level * 1.01 and c > brk_level and c > O[i]

        res_lv = [H[i - 1], x["pwh"], x["pmh"], hi20[i], hi50[i]] + [q[0] for q in phs + pls]
        sup_lv = [L[i - 1], x["pwl"], x["pml"], lo20[i]] + [q[0] for q in phs + pls]
        resistance = min((v for v in res_lv if v > c), default=np.nan)
        support = max((v for v in sup_lv if v < c), default=np.nan)

        entry = H[i] * 1.001
        invalid = lo10[i] if pat_low is None or pat_low < entry * (1 - cfg["max_risk"] / 100) else min(pat_low, lo10[i])
        stop = min(invalid - .25 * x["atr"], entry - cfg["atr_mult"] * x["atr"])
        risk = entry - stop
        risk_pct = risk / entry * 100
        overhead = min((v for v in res_lv if v > entry), default=None)
        room = 99 if overhead is None else (overhead - entry) / risk

        s_pat = 20 if chart_name else 14 if candle_name else 8 if hhhl else 0
        s_rsi = 0 if rsi > cfg["rsi_max"] else 5 * (rsi > 50) + 3 * rising + 5 * (55 <= rsi <= 70) + 2 * (x60 or div)
        s_ma = 8 * above + 8 * stacked + 4 * sloping
        s_vol = (11 if vr >= 2 else 9 if vr >= cfg["vol_min"] else 4 if vr >= 1.2 else 0) + 2 * bool(x["accum"]) + 2 * bool(x["dryup"])
        s_sr = 8 * bool(breakout or retest) + 4 * bool(strong) + 3 * bool(c / support - 1 <= .08)
        s_rr = 0 if risk_pct > cfg["max_risk"] else 15 if room >= 3 else 12 if room >= 2 else 8 if room >= cfg["min_room"] else 0
        score = int(s_pat + s_rsi + s_ma + s_vol + s_sr + s_rr)

        gates = {
            "pattern": bool(chart_name or candle_name),
            "RSI": 50 < rsi <= cfg["rsi_max"] and rising,
            "EMA": above and stacked and sloping,
            "volume": vr >= cfg["vol_min"],
            "weak candle": strong,
            "risk": risk_pct <= cfg["max_risk"],
            "resistance near": room >= cfg["min_room"],
            "liquidity": x["turnover"] >= cfg["min_turnover_cr"],
            "market": mkt_ok[i],
            "weekly": x["weekly_ok"],
            "rel strength": rs.iat[i] > 0,
            "ADX": x["adx"] >= cfg["adx_min"] and x["dip"] > x["dim"],
            "extended": (c / x["e20"] - 1) * 100 <= cfg["max_ext"],
        }
        failed = [k for k, ok in gates.items() if not ok]
        signal = "BUY" if score >= cfg["buy"] and not failed else "WATCH" if score >= cfg["watch"] else "AVOID"
        out.append({
            "Date": d.index[i], "Signal": signal, "Price": c,
            "Chart Pattern": chart_name or candle_name or ("HH-HL" if hhhl else "None"),
            "RSI": rsi, "EMA20": x["e20"], "EMA50": x["e50"], "EMA100": x["e100"], "EMA200": x["e200"],
            "Volume Ratio": vr, "Support": support, "Resistance": resistance,
            "Entry": entry, "Stop Loss": stop, "Target 1": entry + 2 * risk, "Target 2": entry + 3 * risk,
            "Risk Reward": "1:2 / 1:3", "Risk %": risk_pct,
            "T1 Upside %": 200 * risk / entry, "T2 Upside %": 300 * risk / entry,
            "Trail SL Start": stop, "Trail ATR Gap": cfg["trail_mult"] * x["atr"],
            "RS vs Nifty %": rs.iat[i], "Score": score, "Failed Filters": ", ".join(failed), "ATR": x["atr"],
        })
    return pd.DataFrame(out)


def backtest_symbol(df, rows, max_hold=15, cost_pct=0.3):
    """Half booked at T1, rest trailed to T2; stop assumed first if both hit in one bar."""
    pos = {d: i for i, d in enumerate(df.index)}
    trades, busy_until = [], -1
    for _, s in rows[rows.Signal == "BUY"].iterrows():
        i = pos[s.Date]
        if i <= busy_until:
            continue
        for k in range(i + 1, min(i + 4, len(df))):
            bar = df.iloc[k]
            if bar.Open > s.Entry * 1.03 or (bar.High < s.Entry and bar.Close < s["Stop Loss"]):
                break
            if bar.High >= s.Entry:
                fill = max(bar.Open, s.Entry)
                risk = fill - s["Stop Loss"]
                t1, t2, trail = fill + 2 * risk, fill + 3 * risk, s["Stop Loss"]
                end = k + max_hold - 1
                if end >= len(df):
                    break  # not enough future data: leave out
                booked, qty, hit1 = 0.0, 1.0, False
                for m in range(k, end + 1):
                    x = df.iloc[m]
                    if x.Low <= trail:
                        booked += qty * (min(x.Open, trail) if m > k else trail) - qty * fill
                        qty = 0
                        break
                    if x.High >= t1 and not hit1:
                        booked, qty, hit1 = booked + 0.5 * (t1 - fill), 0.5, True
                    if x.High >= t2:
                        booked, qty = booked + qty * (t2 - fill), 0
                        break
                    trail = max(trail, x.High - CFG["trail_mult"] * s.ATR, fill if hit1 else trail)
                if qty:
                    booked += qty * (df.Close.iat[m] - fill)
                trades.append({"Date": s.Date, "Hit T1": hit1, "R": (booked - fill * cost_pct / 100) / risk})
                busy_until = m
                break
    return trades


def download(tickers, period):
    import yfinance as yf
    raw = yf.download(tickers, period=period, auto_adjust=True, group_by="ticker", progress=False, threads=True)
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    out = {}
    for t in tickers:
        try:
            d = raw[t][["Open", "High", "Low", "Close", "Volume"]].dropna()
        except KeyError:
            continue
        d.index = pd.DatetimeIndex(d.index).tz_localize(None)
        # drop today's candle until the market has closed
        if len(d) and d.index[-1].date() == now.date() and (now.hour, now.minute) < (15, 45):
            d = d.iloc[:-1]
        if len(d):
            out[t] = d
    return out


def load_delivery(path):
    d = pd.read_csv(path, skipinitialspace=True)
    d.columns = d.columns.str.strip()
    d = d[d.SERIES.astype(str).str.strip() == "EQ"]
    return dict(zip(d.SYMBOL.str.strip(), pd.to_numeric(d.DELIV_PER, errors="coerce")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default="symbols.csv", help="CSV with Symbol and optional Industry columns")
    ap.add_argument("--delivery", help="NSE sec_bhavdata_full CSV for the latest session")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--period", help="history, default 3y (scan) or 8y (backtest)")
    ap.add_argument("--out", default="output")
    a = ap.parse_args()

    lst = pd.read_csv(a.symbols)
    lst.columns = lst.columns.str.strip()
    names = [s.strip() for s in lst.Symbol]
    industry = dict(zip(names, lst.Industry)) if "Industry" in lst else {}
    data = download([s + ".NS" for s in names] + ["^NSEI"], a.period or ("8y" if a.backtest else "3y"))
    if "^NSEI" not in data:
        sys.exit("Could not download NIFTY 50 data; try again later.")
    bench = data.pop("^NSEI").Close
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    latest, trades, ret, skipped = [], [], {}, []
    for name in names:
        df = data.get(name + ".NS")
        if df is None or len(df) < 300:
            skipped.append(name)
            continue
        if a.backtest:
            trades += [{"Symbol": name, **t} for t in backtest_symbol(df, evaluate(df, bench))]
        else:
            if df.index[-1] < bench.index[-1]:
                skipped.append(name)  # stale data
                continue
            latest.append({"Symbol": name, **evaluate(df, bench, start=len(df) - 1).iloc[-1].to_dict()})
            ret[name] = df.Close.iat[-1] / df.Close.iat[-64] - 1
    if skipped:
        print(f"Skipped {len(skipped)} (missing, short or stale): {', '.join(skipped[:20])}")

    if a.backtest:
        t = pd.DataFrame(trades)
        if t.empty:
            sys.exit("No BUY signals in this period.")
        t.to_csv(out / "backtest_trades.csv", index=False)
        wins, losses = t.R[t.R > 0].sum(), -t.R[t.R <= 0].sum()
        print(f"Trades {len(t)} | Profitable {100 * (t.R > 0).mean():.1f}% | Hit T1 {100 * t['Hit T1'].mean():.1f}%"
              f" | Avg R {t.R.mean():.2f} | Profit factor {wins / losses if losses else float('inf'):.2f}")
        print(t.groupby(t.Date.dt.year).R.agg(["count", "mean"]).round(2))
        return

    if not latest:
        sys.exit("No usable data.")
    res = pd.DataFrame(latest)
    # sector strength: median 3-month return of the industry vs NIFTY (needs 3+ names)
    nret = bench.iat[-1] / bench.iat[-64] - 1
    res["Sector"] = res.Symbol.map(industry)
    rs_sec = {}
    for sec, grp in res.groupby("Sector"):
        if len(grp) >= 3:
            rs_sec[sec] = (np.median([ret[s] for s in grp.Symbol]) - nret) * 100
    res["Sector RS %"] = res.Sector.map(rs_sec)
    weak = (res.Signal == "BUY") & (res["Sector RS %"] <= 0)
    res.loc[weak, "Signal"] = "WATCH"
    res.loc[weak, "Failed Filters"] = "sector"
    if a.delivery:
        res["Delivery %"] = res.Symbol.map(load_delivery(a.delivery))
    res = res.drop(columns=["ATR", "Date"]).sort_values("Score", ascending=False).round(2)
    res.to_csv(out / "scan_all.csv", index=False)
    short = res[res.Signal != "AVOID"]
    short.to_csv(out / "shortlist.csv", index=False)
    print(f"Data as of {bench.index[-1]:%d %b %Y}")
    cols = ["Symbol", "Signal", "Score", "Price", "Chart Pattern", "Entry", "Stop Loss", "Target 1", "Target 2"]
    print(short[cols].to_string(index=False) if len(short) else "No BUY or WATCH candidates today.")


if __name__ == "__main__":
    main()
