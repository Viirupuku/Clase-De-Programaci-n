import glob
import os
from datetime import time
import numpy as np
import pandas as pd

BASE_DIR = os.path.expanduser("~/proyectos")
INITIAL_USD = 25000.0
RISK_PCT = 0.005          # 0.5% ($125)
COMM_PER_LOT_RT = 7.0     # $3.50 x 2 (Raw Spread)
MAX_SPREAD = 5.0

files = sorted(glob.glob(os.path.join(BASE_DIR, "US30_*_5m.csv")))
print("Cargando velas 5m:", [os.path.basename(f) for f in files])
df5 = pd.concat([pd.read_csv(f, index_col="Timestamp", parse_dates=True) for f in files]).sort_index()
df5 = df5[~df5.index.duplicated(keep="first")]
df5.index = pd.to_datetime(df5.index, utc=True).tz_convert("America/New_York")

# Velas 15m para lectura limpia del barrido
df = df5.resample("15min").agg({
    "Open": "first",
    "High": "max",
    "Low": "min",
    "Close": "last",
    "Spread": "mean",
}).dropna()

# PDH / PDL del día anterior (sin fuga de futuro)
daily = df.resample("D").agg({"High": "max", "Low": "min"}).dropna()
daily["PDH"] = daily["High"].shift(1)
daily["PDL"] = daily["Low"].shift(1)

df["Date"] = df.index.normalize()
df = df.merge(daily[["PDH", "PDL"]], left_on="Date", right_index=True, how="left").dropna()
df["Time"] = df.index.time
df["Year"] = df.index.year

day_groups = [(d, g) for d, g in df.groupby("Date")]


def run_sweep(ws, we, rr, min_sl, use_close_eod=True):
    bal = peak = INITIAL_USD
    mdd = 0.0
    trades = []

    for day, g in day_groups:
        pdh = float(g["PDH"].iloc[0])
        pdl = float(g["PDL"].iloc[0])
        year = int(g["Year"].iloc[0])

        in_t = False
        dr = entry = sl = tp = lot = None

        for i in range(len(g)):
            row = g.iloc[i]
            t = row["Time"]

            if in_t:
                ep = res = None
                if dr == "L":
                    if row["Low"] <= sl:
                        ep, res = sl, "L"
                    elif row["High"] >= tp:
                        ep, res = tp, "W"
                    elif use_close_eod and t >= time(16, 0):
                        ep, res = row["Close"], ("W" if row["Close"] > entry else "L")
                    if ep is not None:
                        gross = (ep - entry) * lot
                else:
                    if row["High"] >= sl:
                        ep, res = sl, "L"
                    elif row["Low"] <= tp:
                        ep, res = tp, "W"
                    elif use_close_eod and t >= time(16, 0):
                        ep, res = row["Close"], ("W" if row["Close"] < entry else "L")
                    if ep is not None:
                        gross = (entry - ep) * lot

                if ep is not None:
                    comm = lot * COMM_PER_LOT_RT
                    net = gross - comm
                    bal += net
                    peak = max(peak, bal)
                    mdd = max(mdd, (peak - bal) / peak * 100.0)
                    trades.append((year, res, net, comm))
                    break
                continue

            if not (ws <= t <= we):
                continue
            sp = float(row["Spread"])
            if sp > MAX_SPREAD or bal <= 1000.0:
                continue

            # Barrido de PDL (compra): mecha perfora PDL y cierra por encima
            if row["Low"] < pdl and row["Close"] > pdl and row["Close"] > row["Open"]:
                entry = row["Close"] + sp
                sl = row["Low"] - sp
                dist = entry - sl
                if dist >= min_sl:
                    lot = round((bal * RISK_PCT) / dist, 2)
                    tp = entry + dist * rr
                    dr, in_t = "L", True
            # Barrido de PDH (venta): mecha perfora PDH y cierra por debajo
            elif row["High"] > pdh and row["Close"] < pdh and row["Close"] < row["Open"]:
                entry = row["Close"]
                sl = row["High"] + sp
                dist = sl - entry
                if dist >= min_sl:
                    lot = round((bal * RISK_PCT) / dist, 2)
                    tp = entry - dist * rr
                    dr, in_t = "S", True

    tdf = pd.DataFrame(trades, columns=["year", "r", "net", "comm"])
    if len(tdf) == 0:
        return None
    gp = tdf.loc[tdf["net"] > 0, "net"].sum()
    gl = abs(tdf.loc[tdf["net"] < 0, "net"].sum())
    pf = gp / gl if gl > 0 else 0.0
    yp = (tdf.groupby("year")["net"].sum() > 0).sum()
    return {
        "N": len(tdf),
        "PF": round(pf, 2),
        "DD%": round(mdd, 1),
        "Neto$": round(bal - INITIAL_USD, 0),
        "Comm$": round(tdf["comm"].sum(), 0),
        "Años+": f"{yp}/{tdf['year'].nunique()}",
        "tdf": tdf,
    }


CONFIGS = [
    ("NY 08:30-13:00 | RR 2.0 | SL>=60 | EOD",  time(8, 30), time(13, 0), 2.0, 60.0,  True),
    ("NY 08:30-13:00 | RR 2.5 | SL>=60 | EOD",  time(8, 30), time(13, 0), 2.5, 60.0,  True),
    ("NY 08:30-13:00 | RR 2.0 | SL>=90 | EOD",  time(8, 30), time(13, 0), 2.0, 90.0,  True),
    ("NY 08:30-13:00 | RR 2.5 | SL>=90 | Swing",time(8, 30), time(13, 0), 2.5, 90.0,  False),
    ("Lon+NY 03:00-13:00 | RR 2.0 | SL>=60",    time(3, 0),  time(13, 0), 2.0, 60.0,  True),
    ("Lon+NY 03:00-13:00 | RR 2.5 | SL>=90",    time(3, 0),  time(13, 0), 2.5, 90.0,  True),
    ("Lon+NY 03:00-13:00 | RR 3.0 | SL>=90",    time(3, 0),  time(13, 0), 3.0, 90.0,  False),
]

rows = []
best = None
for name, ws, we, rr, msl, eod in CONFIGS:
    out = run_sweep(ws, we, rr, msl, eod)
    if not out:
        continue
    rows.append({
        "Config": name,
        "N": out["N"],
        "PF": out["PF"],
        "DD%": out["DD%"],
        "Neto$": out["Neto$"],
        "Comm$": out["Comm$"],
        "Años+": out["Años+"],
    })
    if best is None or out["PF"] > best[1]["PF"]:
        best = (name, out)

print("\n=== BARRIDO PDH/PDL (15m) | US30 2020-2026 ===")
print(pd.DataFrame(rows).sort_values(["PF", "Neto$"], ascending=False).to_string(index=False))

if best:
    print(f"\n-- Desglose anual #1: {best[0]} --")
    tdf = best[1]["tdf"]
    for y, g in tdf.groupby("year"):
        gp_y = g.loc[g["net"] > 0, "net"].sum()
        gl_y = abs(g.loc[g["net"] < 0, "net"].sum())
        pf_y = gp_y / gl_y if gl_y > 0 else 0.0
        print(f"  {y}: N={len(g)} | PF={pf_y:.2f} | ${g['net'].sum():+,.2f}")
