import glob
import os
from datetime import time
import numpy as np
import pandas as pd

BASE_DIR = os.path.expanduser("~/proyectos")
COMM_PER_LOT_RT = 7.0
RR = 2.5


def load_5m(sym):
    files = sorted(glob.glob(os.path.join(BASE_DIR, f"{sym}_*_5m.csv")))
    df5 = pd.concat([pd.read_csv(f, index_col="Timestamp", parse_dates=True) for f in files]).sort_index()
    df5 = df5[~df5.index.duplicated(keep="first")]
    df5.index = pd.to_datetime(df5.index, utc=True).tz_convert("America/New_York")

    # Indicadores 5m
    df5["EMA20"] = df5["Close"].ewm(span=20, adjust=False).mean()
    df5["EMA50"] = df5["Close"].ewm(span=50, adjust=False).mean()
    d5 = df5["Close"].diff()
    ag5 = d5.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    al5 = (-d5.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    df5["RSI14"] = 100 - (100 / (1 + ag5 / al5.replace(0, np.nan)))
    pc5 = df5["Close"].shift(1)
    tr5 = pd.concat([df5["High"] - df5["Low"], (df5["High"] - pc5).abs(), (df5["Low"] - pc5).abs()], axis=1).max(axis=1)
    df5["ATR14"] = tr5.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()

    # Contexto 15m (cerrado, sin look-ahead)
    df15 = df5.resample("15min").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    df15["E20_15"] = df15["Close"].ewm(span=20, adjust=False).mean()
    df15["E50_15"] = df15["Close"].ewm(span=50, adjust=False).mean()
    df15["E20_15_prev"] = df15["E20_15"].shift(1)
    df15["E20_15_touch_up"] = (df15["Low"] <= df15["E20_15"]).rolling(3).max()
    df15["E50_15_hold_up"] = (df15["Close"] >= df15["E50_15"]).rolling(3).min()
    df15["E20_15_touch_dn"] = (df15["High"] >= df15["E20_15"]).rolling(3).max()
    df15["E50_15_hold_dn"] = (df15["Close"] <= df15["E50_15"]).rolling(3).min()

    # Tendencia 1H EMA 200
    htf = df5["Close"].resample("1h").last().dropna()
    h200 = htf.ewm(span=200, adjust=False).mean().shift(1)

    df5["HTF_EMA200"] = h200.reindex(df5.index, method="ffill")
    for col in ["E20_15", "E50_15", "E20_15_prev", "E20_15_touch_up", "E50_15_hold_up", "E20_15_touch_dn", "E50_15_hold_dn"]:
        df5[col] = df15[col].shift(1).reindex(df5.index, method="ffill")

    return df5.dropna()


def run_pure_5m(sym, df, mult, max_sp, min_sl, max_sl, atr_m):
    opn, hig, low, cls = df["Open"].to_numpy(), df["High"].to_numpy(), df["Low"].to_numpy(), df["Close"].to_numpy()
    spr, e20, e50, h200 = df["Spread"].to_numpy(), df["EMA20"].to_numpy(), df["EMA50"].to_numpy(), df["HTF_EMA200"].to_numpy()
    rsi, atr = df["RSI14"].to_numpy(), df["ATR14"].to_numpy()
    rng = hig - low
    days, times, idx = df.index.date, df.index.time, df.index

    trades, in_t = [], False
    dr = entry = sl = tp = dist = cur_day = None
    dt = dl = 0

    for i in range(6, len(df)):
        if days[i] != cur_day:
            cur_day, dt, dl = days[i], 0, 0
        if in_t:
            r_mult = None
            if dr == "L":
                if low[i] <= sl: r_mult = -1.0
                elif hig[i] >= tp: r_mult = RR
            else:
                if hig[i] >= sl: r_mult = -1.0
                elif low[i] <= tp: r_mult = RR
            if r_mult is not None:
                if r_mult < 0: dl += 1
                trades.append((idx[i], sym, r_mult - COMM_PER_LOT_RT / (dist * mult)))
                in_t = False
            continue

        if not (time(8, 0) <= times[i] <= time(13, 0)) or dt >= 2 or dl >= 1:
            continue
        sp = spr[i]
        if sp > max_sp or rng[i] < atr[i] * atr_m:
            continue

        rl, rh = low[i - 3:i], hig[i - 3:i]
        rc, r20, r50, rrs = cls[i - 3:i], e20[i - 3:i], e50[i - 3:i], rsi[i - 3:i]
        up = (cls[i] > h200[i] and e20[i] > e50[i] and e20[i] > e20[i - 1]
              and np.any(rl <= r20) and np.all(rc >= r50) and rrs.min() > 45.0
              and cls[i] > opn[i] and cls[i] > e20[i])
        dn = (cls[i] < h200[i] and e20[i] < e50[i] and e20[i] < e20[i - 1]
              and np.any(rh >= r20) and np.all(rc <= r50) and rrs.max() < 55.0
              and cls[i] < opn[i] and cls[i] < e20[i])

        if up:
            d_sl = cls[i] - (rl.min() - sp)
            if min_sl <= d_sl <= max_sl:
                dr, entry, dist, sl, tp, in_t, dt = "L", cls[i] + sp, d_sl, cls[i] + sp - d_sl, cls[i] + sp + d_sl * RR, True, dt + 1
        elif dn:
            d_sl = (rh.max() + sp) - cls[i]
            if min_sl <= d_sl <= max_sl:
                dr, entry, dist, sl, tp, in_t, dt = "S", cls[i], d_sl, cls[i] + d_sl, cls[i] - d_sl * RR, True, dt + 1

    return pd.DataFrame(trades, columns=["ts", "sym", "r_net"])


def run_mtf_15_to_5(sym, df, mult, max_sp, min_sl, max_sl, atr_m):
    opn, hig, low, cls = df["Open"].to_numpy(), df["High"].to_numpy(), df["Low"].to_numpy(), df["Close"].to_numpy()
    spr, e20, h200 = df["Spread"].to_numpy(), df["EMA20"].to_numpy(), df["HTF_EMA200"].to_numpy()
    atr = df["ATR14"].to_numpy()
    e20_15, e50_15, e20_15p = df["E20_15"].to_numpy(), df["E50_15"].to_numpy(), df["E20_15_prev"].to_numpy()
    tu15, hu15 = df["E20_15_touch_up"].to_numpy(), df["E50_15_hold_up"].to_numpy()
    td15, hd15 = df["E20_15_touch_dn"].to_numpy(), df["E50_15_hold_dn"].to_numpy()
    rng = hig - low
    days, times, idx = df.index.date, df.index.time, df.index

    trades, in_t = [], False
    dr = entry = sl = tp = dist = cur_day = None
    dt = dl = 0

    for i in range(6, len(df)):
        if days[i] != cur_day:
            cur_day, dt, dl = days[i], 0, 0
        if in_t:
            r_mult = None
            if dr == "L":
                if low[i] <= sl: r_mult = -1.0
                elif hig[i] >= tp: r_mult = RR
            else:
                if hig[i] >= sl: r_mult = -1.0
                elif low[i] <= tp: r_mult = RR
            if r_mult is not None:
                if r_mult < 0: dl += 1
                trades.append((idx[i], sym, r_mult - COMM_PER_LOT_RT / (dist * mult)))
                in_t = False
            continue

        if not (time(8, 0) <= times[i] <= time(13, 0)) or dt >= 2 or dl >= 1:
            continue
        sp = spr[i]
        if sp > max_sp or rng[i] < atr[i] * atr_m:
            continue

        up = (cls[i] > h200[i] and e20_15[i] > e50_15[i] and e20_15[i] > e20_15p[i]
              and tu15[i] == 1 and hu15[i] == 1 and cls[i] > opn[i] and cls[i] > e20[i])
        dn = (cls[i] < h200[i] and e20_15[i] < e50_15[i] and e20_15[i] < e20_15p[i]
              and td15[i] == 1 and hd15[i] == 1 and cls[i] < opn[i] and cls[i] < e20[i])

        if up:
            d_sl = cls[i] - (low[i - 3:i].min() - sp)
            if min_sl <= d_sl <= max_sl:
                dr, entry, dist, sl, tp, in_t, dt = "L", cls[i] + sp, d_sl, cls[i] + sp - d_sl, cls[i] + sp + d_sl * RR, True, dt + 1
        elif dn:
            d_sl = (hig[i - 3:i].max() + sp) - cls[i]
            if min_sl <= d_sl <= max_sl:
                dr, entry, dist, sl, tp, in_t, dt = "S", cls[i], d_sl, cls[i] + d_sl, cls[i] - d_sl * RR, True, dt + 1

    return pd.DataFrame(trades, columns=["ts", "sym", "r_net"])


def show(label, df):
    gp = df.loc[df["r_net"] > 0, "r_net"].sum()
    gl = abs(df.loc[df["r_net"] < 0, "r_net"].sum())
    pf = gp / gl if gl > 0 else 0.0
    print(f"{label:<28} | N={len(df):4d} ({len(df)/84:4.1f}/m) | WR={(df['r_net']>0).mean()*100:4.1f}% | Exp={df['r_net'].mean():+.3f}R | PF={pf:.2f} | Sum={df['r_net'].sum():+6.1f}R")


print("Cargando datos 5m...")
u5, x5 = load_5m("US30"), load_5m("XAUUSD")

print("\n=== COMPARATIVA 5m (US30 + XAUUSD | NY 08-13 | RR 2.5) ===")
for atr_m in [1.0, 1.2, 1.5]:
    t_all = pd.concat([
        run_pure_5m("US30", u5, 1.0, 5.0, 60.0, 250.0, atr_m),
        run_pure_5m("XAUUSD", x5, 100.0, 0.40, 4.0, 20.0, atr_m),
    ]).sort_values("ts")
    show(f"5m puro (ATR {atr_m})", t_all)

for atr_m in [1.0, 1.2, 1.5]:
    t_mtf = pd.concat([
        run_mtf_15_to_5("US30", u5, 1.0, 5.0, 60.0, 250.0, atr_m),
        run_mtf_15_to_5("XAUUSD", x5, 100.0, 0.40, 4.0, 20.0, atr_m),
    ]).sort_values("ts")
    show(f"MTF 15m->5m (ATR {atr_m})", t_mtf)

print("\nReferencia validada 15m NY   | N=1143 (13.6/m) | WR=32.8% | Exp=+0.117R | PF=1.17 | Sum=+133.6R")
