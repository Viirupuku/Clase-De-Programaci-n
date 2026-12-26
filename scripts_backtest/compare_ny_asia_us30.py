import numpy as np
import pandas as pd
import yfinance as yf
from datetime import time

SYMBOL = "YM=F"      # Futuros Dow Jones (sí tiene sesión asiática en yfinance)
PERIOD = "60d"
INTERVAL = "5m"
SPREAD = 3.0
MIN_SL = 55
RR = 2.0

INITIAL_USD = 50.0
RISK_PCT = 0.015
MAX_TRADES_PER_DAY = 3
MAX_LOSSES_PER_DAY = 2

# Horarios en hora de Nueva York (America/New_York)
NY_START, NY_END = time(9, 30), time(12, 30)
ASIA_START, ASIA_END = time(19, 0), time(2, 0)  # Cruza medianoche (19:00 a 02:00 NY)

def in_window(t, start, end):
    if start <= end:
        return start <= t <= end
    return t >= start or t <= end

def load_data(symbol):
    df = yf.download(symbol, period=PERIOD, interval=INTERVAL, progress=False)
    if df.empty:
        raise ValueError(f"No se pudieron descargar datos para {symbol}.")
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

def run_bt(df, allow_ny=True, allow_asia=False):
    bal = peak = INITIAL_USD
    mdd = 0.0
    trades = []
    in_t = be = False
    dr = entry = sl = tp = dist = risk = cur_day = None
    dt = dl = 0

    for i in range(5, len(df)):
        row, prev, ts = df.iloc[i], df.iloc[i - 1], df.index[i]
        if ts.date() != cur_day:
            cur_day, dt, dl = ts.date(), 0, 0

        if in_t:
            ep = res = None
            if dr == "L":
                if not be and row["High"] >= entry + dist:
                    sl, be = entry + SPREAD, True
                if row["Low"] <= sl:
                    ep, res = sl, ("BE" if be else "L")
                elif row["High"] >= tp:
                    ep, res = tp, "W"
                if ep is not None:
                    g = ((ep - entry) / dist) * risk
            else:
                if not be and row["Low"] <= entry - dist:
                    sl, be = entry - SPREAD, True
                if row["High"] >= sl:
                    ep, res = sl, ("BE" if be else "L")
                elif row["Low"] <= tp:
                    ep, res = tp, "W"
                if ep is not None:
                    g = ((entry - ep) / dist) * risk

            if ep is not None:
                net = g - (SPREAD / dist) * risk
                bal += net
                peak = max(peak, bal)
                mdd = max(mdd, (peak - bal) / peak * 100)
                if res == "L":
                    dl += 1
                trades.append((res, net))
                in_t = be = False
            continue

        t = ts.time()
        ok_ny = allow_ny and in_window(t, NY_START, NY_END)
        ok_asia = allow_asia and in_window(t, ASIA_START, ASIA_END)
        if not (ok_ny or ok_asia):
            continue
        if dt >= MAX_TRADES_PER_DAY or dl >= MAX_LOSSES_PER_DAY or bal <= 1.0:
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
            d = row["Close"] - (rec["Low"].min() - SPREAD)
            if d >= MIN_SL:
                dr, entry, dist = "L", row["Close"], d
                sl, tp, risk, in_t, dt = entry - d, entry + d * RR, bal * RISK_PCT, True, dt + 1
        elif dn:
            d = (rec["High"].max() + SPREAD) - row["Close"]
            if d >= MIN_SL:
                dr, entry, dist = "S", row["Close"], d
                sl, tp, risk, in_t, dt = entry + d, entry - d * RR, bal * RISK_PCT, True, dt + 1

    if not trades:
        return None
    tdf = pd.DataFrame(trades, columns=["r", "n"])
    gp = tdf.loc[tdf["n"] > 0, "n"].sum()
    gl = abs(tdf.loc[tdf["n"] < 0, "n"].sum())
    return (
        bal,
        (tdf["r"] == "W").sum(),
        (tdf["r"] == "BE").sum(),
        (tdf["r"] == "L").sum(),
        (gp / gl if gl > 0 else float("inf")),
        mdd,
    )

df = load_data(SYMBOL)
print(f"\n=== COMPARATIVA SESIONES | {SYMBOL} (5m) | minSL {MIN_SL} | RR {RR} | Spread {SPREAD} ===")
modes = [
    ("Solo NY (09:30-12:30)",    True,  False),
    ("Solo Asia (19:00-02:00)",  False, True),
    ("NY + Asia juntas",         True,  True),
]
for label, a_ny, a_as in modes:
    out = run_bt(df, allow_ny=a_ny, allow_asia=a_as)
    if out is None:
        print(f"{label:<26} | Sin trades")
    else:
        bal, w, b, l, pf, dd = out
        print(f"{label:<26} | ${bal:5.2f} ({bal-INITIAL_USD:+5.2f}) | W:{w:2d} BE:{b:2d} L:{l:2d} | PF:{pf:.2f} | DD:{dd:4.1f}%")
