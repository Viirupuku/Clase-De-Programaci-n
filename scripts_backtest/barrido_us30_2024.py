import os
from datetime import time
from itertools import product

import numpy as np
import pandas as pd

IN_CSV = os.path.expanduser("~/proyectos/US30_2024_5m.csv")
INITIAL_USD = 25000.0
RISK_PCT = 0.005          # 0.5% ($125)
COMM_PER_LOT_RT = 7.0     # $3.50 x 2 (Raw Spread)
MAX_SPREAD_NY = 4.0
MAX_TRADES_PER_DAY = 3
MAX_LOSSES_PER_DAY = 2
MIN_TRADES_FILTER = 80

# Grilla de parámetros a probar
BE_MODES = [None, 1.0, 1.5]          # None = sin BE, 1.0 = BE en +1R, 1.5 = BE en +1.5R
RRS = [1.5, 2.0, 2.5, 3.0]
MIN_SLS = [40.0, 55.0, 75.0, 100.0]
WINDOWS = [
    ("09:30-12:30", time(9, 30), time(12, 30)),
    ("09:45-12:00", time(9, 45), time(12, 0)),
    ("09:45-12:30", time(9, 45), time(12, 30)),
    ("10:00-13:00", time(10, 0), time(13, 0)),
]

print("Cargando US30_2024_5m.csv...")
df = pd.read_csv(IN_CSV, index_col="Timestamp", parse_dates=True)
df.index = pd.to_datetime(df.index, utc=True).tz_convert("America/New_York")

df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
df["EMA200"] = df["Close"].ewm(span=200, adjust=False).mean()

d = df["Close"].diff()
ag = d.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
al = (-d.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
df["RSI14"] = 100 - (100 / (1 + ag / al.replace(0, np.nan)))

htf = df["Close"].resample("15min").last().dropna()
df["HTF_EMA200"] = htf.ewm(span=200, adjust=False).mean().shift(1).reindex(df.index, method="ffill")
df = df.dropna()

# Pre-extraer arreglos NumPy para máxima velocidad
n = len(df)
opn = df["Open"].to_numpy()
hig = df["High"].to_numpy()
low = df["Low"].to_numpy()
cls = df["Close"].to_numpy()
spr = df["Spread"].to_numpy()
e20 = df["EMA20"].to_numpy()
e50 = df["EMA50"].to_numpy()
e200 = df["EMA200"].to_numpy()
h200 = df["HTF_EMA200"].to_numpy()
rsi = df["RSI14"].to_numpy()
days = df.index.date
times = df.index.time

# Precalcular señales de entrada (independientes de SL/RR/BE)
up_sig = np.zeros(n, dtype=bool)
dn_sig = np.zeros(n, dtype=bool)
rec_low_min = np.zeros(n)
rec_high_max = np.zeros(n)

for i in range(5, n):
    lo_s, hi_s = i - 3, i
    r_low = low[lo_s:hi_s]
    r_high = hig[lo_s:hi_s]
    r_cls = cls[lo_s:hi_s]
    r_e20 = e20[lo_s:hi_s]
    r_e50 = e50[lo_s:hi_s]
    r_rsi = rsi[lo_s:hi_s]

    rec_low_min[i] = r_low.min()
    rec_high_max[i] = r_high.max()

    if (
        cls[i] > h200[i]
        and cls[i] > e200[i]
        and e20[i] > e50[i]
        and e20[i] > e20[i - 1]
        and np.any(r_low <= r_e20)
        and np.all(r_cls >= r_e50)
        and r_rsi.min() > 45.0
        and cls[i] > opn[i]
        and cls[i] > e20[i]
    ):
        up_sig[i] = True
    elif (
        cls[i] < h200[i]
        and cls[i] < e200[i]
        and e20[i] < e50[i]
        and e20[i] < e20[i - 1]
        and np.any(r_high >= r_e20)
        and np.all(r_cls <= r_e50)
        and r_rsi.max() < 55.0
        and cls[i] < opn[i]
        and cls[i] < e20[i]
    ):
        dn_sig[i] = True

# Precalcular máscaras de ventana horaria
win_masks = {}
for name, ws, we in WINDOWS:
    win_masks[name] = np.array([ws <= t <= we for t in times], dtype=bool)


def simulate(be_r, rr, min_sl, mask):
    bal = peak = INITIAL_USD
    mdd = 0.0
    gp = gl = gross_total = 0.0
    w = be_c = l = 0
    in_t = be = False
    dr = 0
    entry = sl = tp = dist = lot = active_sp = 0.0
    cur_day = None
    dt = dl = 0

    for i in range(5, n):
        d_i = days[i]
        if d_i != cur_day:
            cur_day, dt, dl = d_i, 0, 0

        if in_t:
            ep = -1.0
            res = 0  # 1=W, 0=BE, -1=L
            if dr == 1:
                if be_r is not None and not be and hig[i] >= entry + dist * be_r:
                    sl, be = entry + active_sp, True
                if low[i] <= sl:
                    ep, res = sl, (0 if be else -1)
                elif hig[i] >= tp:
                    ep, res = tp, 1
                if ep >= 0:
                    gross = (ep - entry) * lot
            else:
                if be_r is not None and not be and low[i] <= entry - dist * be_r:
                    sl, be = entry - active_sp, True
                if hig[i] >= sl:
                    ep, res = sl, (0 if be else -1)
                elif low[i] <= tp:
                    ep, res = tp, 1
                if ep >= 0:
                    gross = (entry - ep) * lot

            if ep >= 0:
                comm = lot * COMM_PER_LOT_RT
                net = gross - comm
                gross_total += gross
                bal += net
                if bal > peak:
                    peak = bal
                dd = (peak - bal) / peak * 100.0
                if dd > mdd:
                    mdd = dd
                if net > 0:
                    gp += net
                elif net < 0:
                    gl += -net
                if res == 1:
                    w += 1
                elif res == 0:
                    be_c += 1
                else:
                    l += 1
                    dl += 1
                in_t = be = False
            continue

        if not mask[i] or dt >= MAX_TRADES_PER_DAY or dl >= MAX_LOSSES_PER_DAY or bal <= 1000.0:
            continue
        sp = spr[i]
        if sp > MAX_SPREAD_NY:
            continue

        if up_sig[i]:
            d_sl = cls[i] - (rec_low_min[i] - sp)
            if d_sl >= min_sl:
                lot = round((bal * RISK_PCT) / d_sl, 2)
                dr, entry, dist, active_sp = 1, cls[i] + sp, d_sl, sp
                sl, tp, in_t, dt = entry - d_sl, entry + d_sl * rr, True, dt + 1
        elif dn_sig[i]:
            d_sl = (rec_high_max[i] + sp) - cls[i]
            if d_sl >= min_sl:
                lot = round((bal * RISK_PCT) / d_sl, 2)
                dr, entry, dist, active_sp = -1, cls[i], d_sl, sp
                sl, tp, in_t, dt = entry + d_sl, entry - d_sl * rr, True, dt + 1

    total = w + be_c + l
    pf = gp / gl if gl > 0 else 0.0
    return total, w, be_c, l, pf, mdd, bal - INITIAL_USD, gross_total


results = []
print("Probando 192 combinaciones...")
for be_r, rr, min_sl, (wname, _, _) in product(BE_MODES, RRS, MIN_SLS, WINDOWS):
    total, w, be_c, l, pf, mdd, net_pnl, gross_pnl = simulate(be_r, rr, min_sl, win_masks[wname])
    if total >= MIN_TRADES_FILTER:
        results.append({
            "Ventana": wname,
            "BE": "SinBE" if be_r is None else f"+{be_r}R",
            "RR": rr,
            "MinSL": int(min_sl),
            "N": total,
            "W/BE/L": f"{w}/{be_c}/{l}",
            "PF": round(pf, 2),
            "DD%": round(mdd, 1),
            "Neto$": round(net_pnl, 0),
            "Bruto$": round(gross_pnl, 0),
        })

res_df = pd.DataFrame(results).sort_values(["PF", "Neto$"], ascending=False)
print(f"\n=== TOP 15 COMBINACIONES (US30 2024 | N >= {MIN_TRADES_FILTER}) ===")
print(res_df.head(15).to_string(index=False))

print("\n=== COMBINACIONES CON PF >= 1.20 ===")
good = res_df[res_df["PF"] >= 1.20]
print(f"Total encontradas: {len(good)} de {len(res_df)}")
if len(good) == 0:
    print("Ninguna alcanzó PF 1.20 en 2024 con esta lógica de entrada.")
