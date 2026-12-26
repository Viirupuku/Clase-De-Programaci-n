import numpy as np
import pandas as pd
import yfinance as yf
from datetime import time

ASSETS = [
    ("NAS100", "^NDX", 2.0, [10, 15, 20, 25, 30, 40]),
    ("US30",   "^DJI", 3.0, [18, 25, 30, 36, 45, 55]),
]
PERIOD, INTERVAL = "60d", "5m"
INITIAL_USC, RISK_PCT = 5000.0, 0.015
MAX_TRADES, MAX_LOSSES = 3, 2
NY_START, NY_END = time(9, 30), time(12, 30)

def load_data(symbol):
    df = yf.download(symbol, period=PERIOD, interval=INTERVAL, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].copy().dropna()
    df.index = (
        df.index.tz_localize("UTC").tz_convert("America/New_York")
        if df.index.tz is None
        else df.index.tz_convert("America/New_York")
    )
    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
    df["EMA200"] = df["Close"].ewm(span=200, adjust=False).mean()
    d = df["Close"].diff()
    ag = d.clip(lower=0).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    al = (-d.clip(upper=0)).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    df["RSI14"] = 100 - (100 / (1 + ag / al.replace(0, np.nan)))
    htf = df["Close"].resample("15min").last().dropna()
    df["HTF_EMA200"] = htf.ewm(span=200, adjust=False).mean().shift(1).reindex(df.index, method="ffill")
    return df.dropna()

def bt(df, spread, min_sl, rr):
    bal = peak = INITIAL_USC
    mdd = 0.0
    trades = []
    in_t = be = False
    dr = entry = sl = tp = dist = risk = cur = None
    dt = dl = 0
    for i in range(5, len(df)):
        row, prev, ts = df.iloc[i], df.iloc[i - 1], df.index[i]
        if ts.date() != cur:
            cur, dt, dl = ts.date(), 0, 0
        if in_t:
            ep = res = None
            if dr == "L":
                if not be and row["High"] >= entry + dist:
                    sl, be = entry + spread, True
                if row["Low"] <= sl:
                    ep, res = sl, ("BE" if be else "L")
                elif row["High"] >= tp:
                    ep, res = tp, "W"
                if ep is not None:
                    g = ((ep - entry) / dist) * risk
            else:
                if not be and row["Low"] <= entry - dist:
                    sl, be = entry - spread, True
                if row["High"] >= sl:
                    ep, res = sl, ("BE" if be else "L")
                elif row["Low"] <= tp:
                    ep, res = tp, "W"
                if ep is not None:
                    g = ((entry - ep) / dist) * risk
            if ep is not None:
                net = g - (spread / dist) * risk
                bal += net
                peak = max(peak, bal)
                mdd = max(mdd, (peak - bal) / peak * 100)
                if res == "L":
                    dl += 1
                trades.append((res, net))
                in_t = be = False
            continue
        if not (NY_START <= ts.time() <= NY_END) or dt >= MAX_TRADES or dl >= MAX_LOSSES or bal <= 100:
            continue
        rec = df.iloc[i - 3:i]
        up = (
            row["Close"] > row["HTF_EMA200"]
            and row["Close"] > row["EMA200"]
            and row["EMA20"] > row["EMA50"]
            and row["EMA20"] > prev["EMA20"]
            and (rec["Low"] <= rec["EMA20"]).any()
            and (rec["Close"] >= rec["EMA50"]).all()
            and rec["RSI14"].min() > 45
            and row["Close"] > row["Open"]
            and row["Close"] > row["EMA20"]
        )
        dn = (
            row["Close"] < row["HTF_EMA200"]
            and row["Close"] < row["EMA200"]
            and row["EMA20"] < row["EMA50"]
            and row["EMA20"] < prev["EMA20"]
            and (rec["High"] >= rec["EMA20"]).any()
            and (rec["Close"] <= rec["EMA50"]).all()
            and rec["RSI14"].max() < 55
            and row["Close"] < row["Open"]
            and row["Close"] < row["EMA20"]
        )
        if up:
            d = row["Close"] - (rec["Low"].min() - spread)
            if d >= min_sl:
                dr, entry, dist = "L", row["Close"], d
                sl, tp, risk, in_t, dt = entry - d, entry + d * rr, bal * RISK_PCT, True, dt + 1
        elif dn:
            d = (rec["High"].max() + spread) - row["Close"]
            if d >= min_sl:
                dr, entry, dist = "S", row["Close"], d
                sl, tp, risk, in_t, dt = entry + d, entry - d * rr, bal * RISK_PCT, True, dt + 1

    if not trades:
        return None
    tdf = pd.DataFrame(trades, columns=["r", "n"])
    gp = tdf.loc[tdf["n"] > 0, "n"].sum()
    gl = abs(tdf.loc[tdf["n"] < 0, "n"].sum())
    return bal, (tdf["r"] == "W").sum(), (tdf["r"] == "BE").sum(), (tdf["r"] == "L").sum(), (gp / gl if gl > 0 else 99), mdd

print("\n=== BARRIDA SL MÍNIMO (spread fijo | 5m + BE+1R) ===")
for name, sym, sp, min_sls in ASSETS:
    df = load_data(sym)
    print(f"\n-- {name} (spread fijo: {sp}) --")
    for rr in [2.0, 3.0]:
        print(f"  [RR {rr}]")
        for msl in min_sls:
            out = bt(df, sp, msl, rr)
            if out:
                bal, w, b, l, pf, dd = out
                print(f"  minSL {msl:2d} | ${bal/100:5.2f} | W:{w:2d} BE:{b:2d} L:{l:2d} | PF:{pf:.2f} | DD:{dd:4.1f}%")
