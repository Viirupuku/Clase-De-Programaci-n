import numpy as np
import pandas as pd
import yfinance as yf
from datetime import time

SYMBOL = "^DJI"
PERIOD = "60d"
INTERVAL = "5m"
SPREAD = 3.0
MIN_SL = 55          # Cambia a 45 si quieres comparar
RR = 2.0

INITIAL_USD = 50.0
RISK_PCT = 0.015
MAX_TRADES = 3
MAX_LOSSES = 2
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

def run_detail(df):
    bal = peak = INITIAL_USD
    mdd = 0.0
    trades = []
    in_t = be = False
    dr = entry = sl = tp = sl_init = dist = risk = entry_ts = cur = None
    dt = dl = 0

    for i in range(5, len(df)):
        row, prev, ts = df.iloc[i], df.iloc[i - 1], df.index[i]
        if ts.date() != cur:
            cur, dt, dl = ts.date(), 0, 0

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
                trades.append({
                    "fecha": entry_ts.strftime("%m-%d %H:%M"),
                    "semana": entry_ts.strftime("%Y-S%W"),
                    "dir": dr,
                    "entry": round(entry, 1),
                    "sl": round(sl_init, 1),
                    "tp": round(tp, 1),
                    "res": res,
                    "pnl": round(net, 2),
                    "bal": round(bal, 2),
                })
                in_t = be = False
            continue

        if not (NY_START <= ts.time() <= NY_END) or dt >= MAX_TRADES or dl >= MAX_LOSSES or bal <= 1.0:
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
                sl = sl_init = entry - d
                tp, risk, entry_ts = entry + d * RR, bal * RISK_PCT, ts
                in_t, dt = True, dt + 1
        elif dn:
            d = (rec["High"].max() + SPREAD) - row["Close"]
            if d >= MIN_SL:
                dr, entry, dist = "S", row["Close"], d
                sl = sl_init = entry + d
                tp, risk, entry_ts = entry - d * RR, bal * RISK_PCT, ts
                in_t, dt = True, dt + 1

    return pd.DataFrame(trades), bal, mdd

def max_streak(results, target):
    best = cur = 0
    for r in results:
        if r == target:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best

df = load_data(SYMBOL)
tdf, final_bal, mdd = run_detail(df)

print(f"\n=== HISTORIAL US30 | 5m | RR {RR} | minSL {MIN_SL} | Spread {SPREAD} ===")
if tdf.empty:
    print("Sin operaciones.")
else:
    print(f"{'Fecha(NY)':<12} {'D':<2} {'Entry':>8} {'SL':>8} {'TP':>8} {'R':>2} {'PnL':>6} {'Bal':>6}")
    print("-" * 60)
    for _, r in tdf.iterrows():
        print(f"{r['fecha']:<12} {r['dir']:<2} {r['entry']:>8.1f} {r['sl']:>8.1f} {r['tp']:>8.1f} {r['res']:>2} {r['pnl']:>+6.2f} {r['bal']:>6.2f}")

    w = (tdf["res"] == "W").sum()
    b = (tdf["res"] == "BE").sum()
    l = (tdf["res"] == "L").sum()
    gp = tdf.loc[tdf["pnl"] > 0, "pnl"].sum()
    gl = abs(tdf.loc[tdf["pnl"] < 0, "pnl"].sum())
    pf = gp / gl if gl > 0 else float("inf")

    print("\n--- RESUMEN ---")
    print(f"Bal: ${INITIAL_USD:.2f} -> ${final_bal:.2f} ({final_bal - INITIAL_USD:+.2f}) | PF: {pf:.2f} | DD: {mdd:.1f}%")
    print(f"W:{w} BE:{b} L:{l} | Racha máx. W: {max_streak(tdf['res'], 'W')} | Racha máx. L: {max_streak(tdf['res'], 'L')}")

    print("\n--- PnL POR SEMANA ---")
    wk = tdf.groupby("semana").agg(trades=("res", "count"), W=("res", lambda s: (s == "W").sum()), L=("res", lambda s: (s == "L").sum()), pnl=("pnl", "sum"))
    for sem, r in wk.iterrows():
        print(f"{sem}: {int(r['trades']):2d} trades (W:{int(r['W'])} L:{int(r['L'])}) | PnL: {r['pnl']:+.2f}")
