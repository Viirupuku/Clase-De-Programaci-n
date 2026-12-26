import glob
import os
from datetime import time
from itertools import product

import numpy as np
import pandas as pd

BASE_DIR = os.path.expanduser("~/proyectos")
INITIAL_USD = 25000.0
RISK_PCT = 0.005          # 0.5% ($125)
COMM_PER_LOT_RT = 7.0     # $3.50 x 2 (Raw Spread)
MAX_SPREAD = 5.0
MAX_TRADES_PER_DAY = 2
MAX_LOSSES_PER_DAY = 2
MIN_TRADES = 180          # Mínimo ~25 trades/año para evitar sobreajuste

# Grilla de parámetros
WINDOWS = [
    ("24h",        []),
    ("NY+Asia",    [(time(9, 0), time(16, 0)), (time(19, 0), time(2, 0))]),
    ("NY+Londres", [(time(3, 0), time(16, 0))]),
    ("Solo_NY",    [(time(9, 0), time(16, 0))]),
]
RRS = [2.0, 2.5, 3.0]
MIN_SLS = [120.0, 150.0, 180.0, 220.0]
BE_MODES = [None, 1.5]    # None = SinBE, 1.5 = BE en +1.5R
ATR_MULTS = [0.0, 0.8]    # 0.0 = sin filtro ATR, 0.8 = rango de vela >= 0.8 * ATR14

files = sorted(glob.glob(os.path.join(BASE_DIR, "US30_*_5m.csv")))
if not files:
    raise FileNotFoundError("No hay archivos US30_*_5m.csv en ~/proyectos")

print("Cargando velas 5m:", [os.path.basename(f) for f in files])
df5 = pd.concat([pd.read_csv(f, index_col="Timestamp", parse_dates=True) for f in files]).sort_index()
df5 = df5[~df5.index.duplicated(keep="first")]
df5.index = pd.to_datetime(df5.index, utc=True).tz_convert("America/New_York")

df = df5.resample("1h").agg({
    "Open": "first",
    "High": "max",
    "Low": "min",
    "Close": "last",
    "Spread": "mean",
}).dropna()

df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
df["EMA200"] = df["Close"].ewm(span=200, adjust=False).mean()

d = df["Close"].diff()
ag = d.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
al = (-d.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
df["RSI14"] = 100 - (100 / (1 + ag / al.replace(0, np.nan)))

# ATR 14 en 1H
prev_close = df["Close"].shift(1)
tr = pd.concat([
    df["High"] - df["Low"],
    (df["High"] - prev_close).abs(),
    (df["Low"] - prev_close).abs(),
], axis=1).max(axis=1)
df["ATR14"] = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()

htf = df5["Close"].resample("4h").last().dropna()
df["HTF_EMA200"] = htf.ewm(span=200, adjust=False).mean().shift(1).reindex(df.index, method="ffill")
df = df.dropna()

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
atr = df["ATR14"].to_numpy()
bar_rng = hig - low
days = df.index.date
times = df.index.time
years = df.index.year

# Precalcular señales de entrada (independientes de sesión/SL/RR/BE/ATR)
up_sig = np.zeros(n, dtype=bool)
dn_sig = np.zeros(n, dtype=bool)
rec_low_min = np.zeros(n)
rec_high_max = np.zeros(n)

for i in range(5, n):
    r_low = low[i - 3:i]
    r_high = hig[i - 3:i]
    r_cls = cls[i - 3:i]
    r_e20 = e20[i - 3:i]
    r_e50 = e50[i - 3:i]
    r_rsi = rsi[i - 3:i]
    rec_low_min[i] = r_low.min()
    rec_high_max[i] = r_high.max()

    if (
        cls[i] > h200[i] and cls[i] > e200[i] and e20[i] > e50[i]
        and e20[i] > e20[i - 1] and np.any(r_low <= r_e20)
        and np.all(r_cls >= r_e50) and r_rsi.min() > 45.0
        and cls[i] > opn[i] and cls[i] > e20[i]
    ):
        up_sig[i] = True
    elif (
        cls[i] < h200[i] and cls[i] < e200[i] and e20[i] < e50[i]
        and e20[i] < e20[i - 1] and np.any(r_high >= r_e20)
        and np.all(r_cls <= r_e50) and r_rsi.max() < 55.0
        and cls[i] < opn[i] and cls[i] < e20[i]
    ):
        dn_sig[i] = True


def in_ranges(t, ranges):
    if not ranges:
        return True
    for s, e in ranges:
        if s <= e:
            if s <= t <= e:
                return True
        else:
            if t >= s or t <= e:
                return True
    return False


win_masks = {name: np.array([in_ranges(t, rngs) for t in times], dtype=bool) for name, rngs in WINDOWS}


def simulate(mask, be_r, rr, min_sl, atr_mult):
    bal = peak = INITIAL_USD
    mdd = 0.0
    gp = gl = comm_tot = 0.0
    in_t = be = False
    dr = 0
    entry = sl = tp = dist = lot = active_sp = 0.0
    cur_day = None
    dt = dl = 0
    yr_pnl = {}
    trades = 0

    for i in range(5, n):
        if days[i] != cur_day:
            cur_day, dt, dl = days[i], 0, 0

        if in_t:
            ep = -1.0
            res = 0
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
                comm_tot += comm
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
                if res == -1:
                    dl += 1
                y = years[i]
                yr_pnl[y] = yr_pnl.get(y, 0.0) + net
                trades += 1
                in_t = be = False
            continue

        if not mask[i] or dt >= MAX_TRADES_PER_DAY or dl >= MAX_LOSSES_PER_DAY or bal <= 1000.0:
            continue
        sp = spr[i]
        if sp > MAX_SPREAD:
            continue
        if atr_mult > 0 and bar_rng[i] < atr[i] * atr_mult:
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

    pf = gp / gl if gl > 0 else 0.0
    yrs_pos = sum(1 for v in yr_pnl.values() if v > 0)
    return trades, pf, mdd, bal - INITIAL_USD, comm_tot, yrs_pos, len(yr_pnl), yr_pnl


results = []
best = None
print("Probando 192 combinaciones en 1H (2020-2026)...")
for (wname, _), be_r, rr, min_sl, atr_m in product(WINDOWS, BE_MODES, RRS, MIN_SLS, ATR_MULTS):
    trades, pf, mdd, net_pnl, comm_tot, yp, yt, yr_pnl = simulate(win_masks[wname], be_r, rr, min_sl, atr_m)
    if trades >= MIN_TRADES:
        row = {
            "Sesion": wname,
            "BE": "SinBE" if be_r is None else f"+{be_r}R",
            "RR": rr,
            "SL": int(min_sl),
            "ATR": atr_m,
            "N": trades,
            "PF": round(pf, 2),
            "DD%": round(mdd, 1),
            "Neto$": round(net_pnl, 0),
            "Comm$": round(comm_tot, 0),
            "Años+": f"{yp}/{yt}",
        }
        results.append(row)
        if best is None or (pf > best[0]) or (pf == best[0] and net_pnl > best[1]):
            best = (pf, net_pnl, row, yr_pnl)

res_df = pd.DataFrame(results).sort_values(["PF", "Neto$"], ascending=False)
print(f"\n=== TOP 15 PULLBACK 1H (2020-2026 | N >= {MIN_TRADES}) ===")
print(res_df.head(15).to_string(index=False))

if best:
    _, _, brow, byr = best
    print(f"\n-- Desglose anual #1: {brow['Sesion']} | {brow['BE']} | RR {brow['RR']} | SL>={brow['SL']} | ATR {brow['ATR']} --")
    for y in sorted(byr):
        print(f"  {y}: ${byr[y]:+,.2f}")
