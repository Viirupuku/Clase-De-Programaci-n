import glob
import os
from datetime import time
import numpy as np
import pandas as pd

BASE_DIR = os.path.expanduser("~/proyectos")
INITIAL_USD = 25000.0
TARGET_PCT = 0.08       # Fase 1: +8% ($2,000)
MAX_DD_PCT = 0.08       # Límite DD total: -8% ($2,000)
MAX_DAILY_DD_PCT = 0.04 # Límite DD diario: -4% ($1,000)
COMM_PER_LOT_RT = 7.0
RR = 2.0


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


def get_signals_15m(sym, df, mult, max_sp, min_sl, max_sl):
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
                # Costo aproximado de comisión en unidades R
                comm_r = COMM_PER_LOT_RT / (dist * mult)
                trades.append((idx[i], days[i], sym, r_mult - comm_r))
                in_t = False
            continue

        # Solo sesión NY líquida (08:00 a 13:00 NY) y máx 2 trades / 1 pérdida diaria
        if not (time(8, 0) <= times[i] <= time(13, 0)):
            continue
        if dt >= 2 or dl >= 1:
            continue
        sp = spr[i]
        if sp > max_sp or bar_rng[i] < atr[i] * 0.8:
            continue

        r_low, r_high = low[i - 3:i], hig[i - 3:i]
        r_cls, r_e20, r_e50, r_rsi = cls[i - 3:i], e20[i - 3:i], e50[i - 3:i], rsi[i - 3:i]

        up = (
            cls[i] > h200[i] and e20[i] > e50[i] and e20[i] > e20[i - 1]
            and np.any(r_low <= r_e20) and np.all(r_cls >= r_e50)
            and r_rsi.min() > 45.0 and cls[i] > opn[i] and cls[i] > e20[i]
        )
        dn = (
            cls[i] < h200[i] and e20[i] < e50[i] and e20[i] < e50[i]
            and e20[i] < e20[i - 1] and np.any(r_high >= r_e20)
            and np.all(r_cls <= r_e50) and r_rsi.max() < 55.0
            and cls[i] < opn[i] and cls[i] < e20[i]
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


print("Cargando US30 y XAUUSD en 15m...")
t1 = get_signals_15m("US30", load_15m("US30"), 1.0, 5.0, 45.0, 250.0)
t2 = get_signals_15m("XAUUSD", load_15m("XAUUSD"), 100.0, 0.40, 3.0, 20.0)
tdf = pd.concat([t1, t2]).sort_values("ts").reset_index(drop=True)

wr = (tdf["r_net"] > 0).mean() * 100
exp_r = tdf["r_net"].mean()
print(f"Total trades 15m NY (2020-2026): {len(tdf)} (~{len(tdf)/84:.1f}/mes) | WR: {wr:.1f}% | Exp: {exp_r:+.3f}R/trade\n")

# Simular retos secuenciales en distintos niveles de riesgo
rows = []
for risk in [0.015, 0.02, 0.025, 0.03, 0.04]:
    passed = failed = 0
    days_to_pass = []
    i = 0
    while i < len(tdf) - 5:
        bal = INITIAL_USD
        start_day = tdf.loc[i, "day"]
        cur_day = start_day
        day_pnl = 0.0
        outcome = None
        for j in range(i, len(tdf)):
            d = tdf.loc[j, "day"]
            if d != cur_day:
                cur_day = d
                day_pnl = 0.0
            pnl = INITIAL_USD * risk * tdf.loc[j, "r_net"]
            bal += pnl
            day_pnl += pnl

            if bal >= INITIAL_USD * (1 + TARGET_PCT):
                passed += 1
                days_to_pass.append((d - start_day).days + 1)
                i = j + 1
                outcome = "P"
                break
            if bal <= INITIAL_USD * (1 - MAX_DD_PCT) or day_pnl <= -INITIAL_USD * MAX_DAILY_DD_PCT:
                failed += 1
                i = j + 1
                outcome = "F"
                break
        if outcome is None:
            break

    tot = passed + failed
    pass_rate = (passed / tot * 100) if tot > 0 else 0
    avg_days = np.mean(days_to_pass) if days_to_pass else 0
    cuentas_por_pase = (tot / passed) if passed > 0 else 0
    rows.append({
        "Riesgo": f"{risk*100:.1f}%",
        "Retos": tot,
        "Pasan": passed,
        "Fallan": failed,
        "Tasa%": round(pass_rate, 1),
        "DiasProm": round(avg_days, 1),
        "Cuentas/Pase": round(cuentas_por_pase, 1),
    })

print("=== SIMULACION CHALLENGE FASE 1 (+8% / -8% DD / -4% Diario) ===")
print(pd.DataFrame(rows).to_string(index=False))
