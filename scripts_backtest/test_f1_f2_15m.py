import glob
import os
from datetime import time
import numpy as np
import pandas as pd

BASE_DIR = os.path.expanduser("~/proyectos")
INITIAL_USD = 25000.0
COMM_PER_LOT_RT = 7.0
F1_TARGET_PCT = 0.08
F2_TARGET_PCT = 0.05
MAX_DD_PCT = 0.08
MAX_DAILY_DD_PCT = 0.04
ATR_M = 1.2
RR = 2.5


def load_15m(sym):
    files = sorted(glob.glob(os.path.join(BASE_DIR, f"{sym}_*_5m.csv")))
    df5 = pd.concat([pd.read_csv(f, index_col="Timestamp", parse_dates=True) for f in files]).sort_index()
    df5 = df5[~df5.index.duplicated(keep="first")]
    df5.index = pd.to_datetime(df5.index, utc=True).tz_convert("America/New_York")

    df = df5.resample("15min").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last", "Spread": "mean"
    }).dropna()

    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()

    d = df["Close"].diff()
    ag = d.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    al = (-d.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    df["RSI14"] = 100 - (100 / (1 + ag / al.replace(0, np.nan)))

    pc = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - pc).abs(),
        (df["Low"] - pc).abs(),
    ], axis=1).max(axis=1)
    df["ATR14"] = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()

    htf = df5["Close"].resample("1h").last().dropna()
    df["HTF_EMA200"] = htf.ewm(span=200, adjust=False).mean().shift(1).reindex(df.index, method="ffill")
    return df.dropna()


def get_trades(sym, df, mult, max_sp, min_sl, max_sl):
    opn = df["Open"].to_numpy()
    hig = df["High"].to_numpy()
    low = df["Low"].to_numpy()
    cls = df["Close"].to_numpy()
    spr = df["Spread"].to_numpy()
    e20 = df["EMA20"].to_numpy()
    e50 = df["EMA50"].to_numpy()
    h200 = df["HTF_EMA200"].to_numpy()
    rsi = df["RSI14"].to_numpy()
    atr = df["ATR14"].to_numpy()
    bar_rng = hig - low
    days = df.index.date
    times = df.index.time
    idx = df.index

    trades = []
    in_t = False
    dr = entry = sl = tp = dist = cur_day = None
    dt = dl = 0

    for i in range(5, len(df)):
        if days[i] != cur_day:
            cur_day, dt, dl = days[i], 0, 0

        if in_t:
            r_mult = None
            if dr == "L":
                if low[i] <= sl:
                    r_mult = -1.0
                elif hig[i] >= tp:
                    r_mult = RR
            else:
                if hig[i] >= sl:
                    r_mult = -1.0
                elif low[i] <= tp:
                    r_mult = RR

            if r_mult is not None:
                if r_mult < 0:
                    dl += 1
                comm_r = COMM_PER_LOT_RT / (dist * mult)
                trades.append((idx[i], days[i], sym, r_mult - comm_r))
                in_t = False
            continue

        if not (time(8, 0) <= times[i] <= time(13, 0)):
            continue
        if dt >= 2 or dl >= 1:
            continue
        sp = spr[i]
        if sp > max_sp or bar_rng[i] < atr[i] * ATR_M:
            continue

        r_low, r_high = low[i - 3:i], hig[i - 3:i]
        r_cls, r_e20, r_e50, r_rsi = cls[i - 3:i], e20[i - 3:i], e50[i - 3:i], rsi[i - 3:i]

        up = (
            cls[i] > h200[i] and e20[i] > e50[i] and e20[i] > e20[i - 1]
            and np.any(r_low <= r_e20) and np.all(r_cls >= r_e50)
            and r_rsi.min() > 45.0 and cls[i] > opn[i] and cls[i] > e20[i]
        )
        dn = (
            cls[i] < h200[i] and e20[i] < e50[i] and e20[i] < e20[i - 1]
            and np.any(r_high >= r_e20) and np.all(r_cls <= r_e50)
            and r_rsi.max() < 55.0 and cls[i] < opn[i] and cls[i] < e20[i]
        )

        if up:
            d_sl = cls[i] - (r_low.min() - sp)
            if min_sl <= d_sl <= max_sl:
                dr, entry, dist = "L", cls[i] + sp, d_sl
                sl, tp, in_t, dt = entry - d_sl, entry + d_sl * RR, True, dt + 1
        elif dn:
            d_sl = (r_high.max() + sp) - cls[i]
            if min_sl <= d_sl <= max_sl:
                dr, entry, dist = "S", cls[i], d_sl
                sl, tp, in_t, dt = entry + d_sl, entry - d_sl * RR, True, dt + 1

    return pd.DataFrame(trades, columns=["ts", "day", "sym", "r_net"])


def sim_full_challenge(tdf, rx, ru):
    passed_f1 = passed_f2 = failed_f1 = failed_f2 = 0
    days_f1 = []
    days_f2 = []
    days_tot = []
    i = 0
    n = len(tdf)

    while i < n - 5:
        # --- FASE 1 (+8%) ---
        bal = INITIAL_USD
        start_f1 = tdf.loc[i, "day"]
        cur_day = start_f1
        day_pnl = 0.0
        f1_out = None
        next_i = i

        for j in range(i, n):
            d = tdf.loc[j, "day"]
            if d != cur_day:
                cur_day, day_pnl = d, 0.0
            rk = rx if tdf.loc[j, "sym"] == "XAUUSD" else ru
            pnl = INITIAL_USD * rk * tdf.loc[j, "r_net"]
            bal += pnl
            day_pnl += pnl

            if bal >= INITIAL_USD * (1 + F1_TARGET_PCT):
                passed_f1 += 1
                df1 = (d - start_f1).days + 1
                f1_out = "P"
                next_i = j + 1
                break
            if bal <= INITIAL_USD * (1 - MAX_DD_PCT) or day_pnl <= -INITIAL_USD * MAX_DAILY_DD_PCT:
                failed_f1 += 1
                f1_out = "F"
                next_i = j + 1
                break

        if f1_out is None:
            break
        if f1_out == "F":
            i = next_i
            continue

        # --- FASE 2 (+5%) ---
        if next_i >= n - 2:
            break
        bal = INITIAL_USD
        start_f2 = tdf.loc[next_i, "day"]
        cur_day = start_f2
        day_pnl = 0.0
        f2_out = None

        for j in range(next_i, n):
            d = tdf.loc[j, "day"]
            if d != cur_day:
                cur_day, day_pnl = d, 0.0
            rk = rx if tdf.loc[j, "sym"] == "XAUUSD" else ru
            pnl = INITIAL_USD * rk * tdf.loc[j, "r_net"]
            bal += pnl
            day_pnl += pnl

            if bal >= INITIAL_USD * (1 + F2_TARGET_PCT):
                passed_f2 += 1
                df2 = (d - start_f2).days + 1
                days_f1.append(df1)
                days_f2.append(df2)
                days_tot.append((d - start_f1).days + 1)
                f2_out = "P"
                i = j + 1
                break
            if bal <= INITIAL_USD * (1 - MAX_DD_PCT) or day_pnl <= -INITIAL_USD * MAX_DAILY_DD_PCT:
                failed_f2 += 1
                f2_out = "F"
                i = j + 1
                break

        if f2_out is None:
            break

    tot = passed_f2 + failed_f1 + failed_f2
    if tot == 0:
        return {}
    return {
        "Retos": tot,
        "Fondeadas": passed_f2,
        "CaeF1": failed_f1,
        "CaeF2": failed_f2,
        "Tasa%": round(passed_f2 / tot * 100, 1),
        "DiasF1": round(np.mean(days_f1), 1) if days_f1 else 0.0,
        "DiasF2": round(np.mean(days_f2), 1) if days_f2 else 0.0,
        "DiasTot": round(np.mean(days_tot), 1) if days_tot else 0.0,
        "Cuentas/Fnd": round(tot / passed_f2, 1) if passed_f2 else 0.0,
    }


print("Cargando US30 y XAUUSD en 15m...")
t_u = get_trades("US30", load_15m("US30"), 1.0, 5.0, 80.0, 300.0)
t_x = get_trades("XAUUSD", load_15m("XAUUSD"), 100.0, 0.40, 5.0, 25.0)
t_all = pd.concat([t_u, t_x]).sort_values("ts").reset_index(drop=True)
t_x_only = t_x.sort_values("ts").reset_index(drop=True)

cases = [
    ("2:1 (2.0% / 1.0%)",  t_all,    0.020, 0.010),
    ("2:1 (2.5% / 1.25%)", t_all,    0.025, 0.0125),
    ("2:1 (3.0% / 1.5%)",  t_all,    0.030, 0.015),
    ("XAU solo 2.5%",      t_x_only, 0.025, 0.000),
    ("XAU solo 3.0%",      t_x_only, 0.030, 0.000),
    ("1:1 (2.5% / 2.5%)",  t_all,    0.025, 0.025),
    ("1:1 (3.0% / 3.0%)",  t_all,    0.030, 0.030),
]

rows = []
for label, df_c, rx, ru in cases:
    res = sim_full_challenge(df_c, rx, ru)
    res["Config"] = label
    rows.append(res)

cols = ["Config", "Retos", "Fondeadas", "CaeF1", "CaeF2", "Tasa%", "DiasF1", "DiasF2", "DiasTot", "Cuentas/Fnd"]
print("\n=== SIMULACION COMPLETA FASE 1 (+8%) + FASE 2 (+5%) ===")
print(pd.DataFrame(rows)[cols].to_string(index=False))
