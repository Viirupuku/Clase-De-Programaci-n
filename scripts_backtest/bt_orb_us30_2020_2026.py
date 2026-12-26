import glob
import os
from datetime import time
import numpy as np
import pandas as pd

BASE_DIR = os.path.expanduser("~/proyectos")
INITIAL_USD = 25000.0
RISK_PCT = 0.005          # 0.5% ($125)
COMM_PER_LOT_RT = 7.0     # $3.50 x 2 (Raw Spread)
MAX_SPREAD = 4.0

files = sorted(glob.glob(os.path.join(BASE_DIR, "US30_*_5m.csv")))
print("Cargando archivos 5m:", [os.path.basename(f) for f in files])
df = pd.concat([pd.read_csv(f, index_col="Timestamp", parse_dates=True) for f in files]).sort_index()
df = df[~df.index.duplicated(keep="first")]
df.index = pd.to_datetime(df.index, utc=True).tz_convert("America/New_York")

htf = df["Close"].resample("1h").last().dropna()
df["H1_EMA200"] = htf.ewm(span=200, adjust=False).mean().shift(1).reindex(df.index, method="ffill")
df = df.dropna()
df["Date"] = df.index.date
df["Time"] = df.index.time
df["Year"] = df.index.year

# Pre-agrupar por día para máxima velocidad
day_groups = [(d, g) for d, g in df.groupby("Date")]


def run_orb(orb_end_t, trade_end_t, rr, use_h1_filter, min_rng=40.0, max_rng=350.0, sl_mode="opp"):
    bal = peak = INITIAL_USD
    mdd = 0.0
    trades = []

    for day, g in day_groups:
        orb = g[(g["Time"] >= time(9, 30)) & (g["Time"] < orb_end_t)]
        if len(orb) < 2:
            continue
        hi = orb["High"].max()
        lo = orb["Low"].min()
        rng = hi - lo
        if rng < min_rng or rng > max_rng:
            continue

        session = g[(g["Time"] >= orb_end_t) & (g["Time"] <= time(15, 55))]
        if len(session) == 0:
            continue

        mid = (hi + lo) / 2.0
        in_t = False
        dr = entry = sl = tp = lot = None
        year = int(session["Year"].iloc[0])

        for i in range(len(session)):
            row = session.iloc[i]
            t = row["Time"]

            if in_t:
                ep = res = None
                if dr == "L":
                    if row["Low"] <= sl:
                        ep, res = sl, "L"
                    elif row["High"] >= tp:
                        ep, res = tp, "W"
                    elif t >= time(15, 50):
                        ep, res = row["Close"], ("W" if row["Close"] > entry else "L")
                    if ep is not None:
                        gross = (ep - entry) * lot
                else:
                    if row["High"] >= sl:
                        ep, res = sl, "L"
                    elif row["Low"] <= tp:
                        ep, res = tp, "W"
                    elif t >= time(15, 50):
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

            if t > trade_end_t:
                break
            sp = float(row["Spread"])
            if sp > MAX_SPREAD or bal <= 1000.0:
                continue

            c = row["Close"]
            h1e = row["H1_EMA200"]
            if c > hi and (not use_h1_filter or c > h1e):
                entry = c + sp
                sl = (lo - sp) if sl_mode == "opp" else (mid - sp)
                dist = entry - sl
                if dist >= 30.0:
                    lot = round((bal * RISK_PCT) / dist, 2)
                    tp = entry + dist * rr
                    dr, in_t = "L", True
            elif c < lo and (not use_h1_filter or c < h1e):
                entry = c
                sl = (hi + sp) if sl_mode == "opp" else (mid + sp)
                dist = sl - entry
                if dist >= 30.0:
                    lot = round((bal * RISK_PCT) / dist, 2)
                    tp = entry - dist * rr
                    dr, in_t = "S", True

    tdf = pd.DataFrame(trades, columns=["year", "r", "net", "comm"])
    if len(tdf) == 0:
        return None
    gp = tdf.loc[tdf["net"] > 0, "net"].sum()
    gl = abs(tdf.loc[tdf["net"] < 0, "net"].sum())
    pf = gp / gl if gl > 0 else 0.0
    yrs_pos = (tdf.groupby("year")["net"].sum() > 0).sum()
    return {
        "N": len(tdf),
        "PF": round(pf, 2),
        "DD%": round(mdd, 1),
        "Neto$": round(bal - INITIAL_USD, 0),
        "Comm$": round(tdf["comm"].sum(), 0),
        "Años+": f"{yrs_pos}/{tdf['year'].nunique()}",
        "tdf": tdf,
    }


CONFIGS = [
    ("ORB 15m | SinFiltro | RR 1.5 | SL opp", time(9, 45), time(12, 0), 1.5, False, "opp"),
    ("ORB 15m | SinFiltro | RR 2.0 | SL opp", time(9, 45), time(12, 0), 2.0, False, "opp"),
    ("ORB 15m | H1 EMA200 | RR 2.0 | SL opp", time(9, 45), time(12, 0), 2.0, True,  "opp"),
    ("ORB 30m | SinFiltro | RR 1.5 | SL opp", time(10, 0), time(12, 30), 1.5, False, "opp"),
    ("ORB 30m | SinFiltro | RR 2.0 | SL opp", time(10, 0), time(12, 30), 2.0, False, "opp"),
    ("ORB 30m | H1 EMA200 | RR 2.0 | SL opp", time(10, 0), time(12, 30), 2.0, True,  "opp"),
    ("ORB 30m | H1 EMA200 | RR 2.5 | SL mid", time(10, 0), time(12, 30), 2.5, True,  "mid"),
    ("ORB 45m | SinFiltro | RR 2.0 | SL mid", time(10, 15), time(13, 0), 2.0, False, "mid"),
    ("ORB 45m | H1 EMA200 | RR 2.0 | SL mid", time(10, 15), time(13, 0), 2.0, True,  "mid"),
]

summary = []
best = None
for name, o_end, t_end, rr, h1f, slm in CONFIGS:
    out = run_orb(o_end, t_end, rr, h1f, sl_mode=slm)
    if not out:
        continue
    summary.append({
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

print("\n=== ORB APERTURA NY | US30 2020-2026 ===")
print(pd.DataFrame(summary).sort_values(["PF", "Neto$"], ascending=False).to_string(index=False))

if best:
    print(f"\n-- Desglose anual de la mejor: {best[0]} --")
    tdf = best[1]["tdf"]
    rows = []
    for y, g in tdf.groupby("year"):
        gp_y = g.loc[g["net"] > 0, "net"].sum()
        gl_y = abs(g.loc[g["net"] < 0, "net"].sum())
        pf_y = gp_y / gl_y if gl_y > 0 else 0.0
        rows.append({
            "Año": y,
            "N": len(g),
            "W/L": f"{(g['r']=='W').sum()}/{(g['r']=='L').sum()}",
            "PF": round(pf_y, 2),
            "Neto$": round(g["net"].sum(), 2),
        })
    print(pd.DataFrame(rows).to_string(index=False))
