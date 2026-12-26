import glob
import os
from datetime import time
import numpy as np
import pandas as pd

BASE_DIR = os.path.expanduser("~/proyectos")
COMM_PER_LOT_RT = 7.0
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
                trades.append((idx[i], idx[i].year, sym, r_mult - comm_r))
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

    return pd.DataFrame(trades, columns=["ts", "year", "sym", "r_net"])


def stats(label, sub):
    gp = sub.loc[sub["r_net"] > 0, "r_net"].sum()
    gl = abs(sub.loc[sub["r_net"] < 0, "r_net"].sum())
    pf = gp / gl if gl > 0 else 0.0
    print(f"  {label:<18} | N={len(sub):4d} | WR={(sub['r_net']>0).mean()*100:4.1f}% | Exp={sub['r_net'].mean():+.3f}R | PF={pf:.2f} | Sum={sub['r_net'].sum():+6.1f}R")


t1 = get_trades("US30", load_15m("US30"), 1.0, 5.0, 80.0, 300.0)
t2 = get_trades("XAUUSD", load_15m("XAUUSD"), 100.0, 0.40, 5.0, 25.0)
tdf = pd.concat([t1, t2]).sort_values("ts").reset_index(drop=True)

print("=== DESGLOSE POR ACTIVO (15m NY | ATR 1.2 | RR 2.5) ===")
stats("US30", t1)
stats("XAUUSD", t2)
stats("TOTAL", tdf)

print("\n=== WALK-FORWARD ===")
stats("IS  (2020-2023)", tdf[tdf["year"] <= 2023])
stats("OOS (2024-2026)", tdf[tdf["year"] >= 2024])

print("\n=== DESGLOSE ANUAL (en unidades R) ===")
piv = tdf.pivot_table(index="year", columns="sym", values="r_net", aggfunc="sum", fill_value=0.0)
piv["TOTAL_R"] = piv.sum(axis=1)
piv["OK"] = np.where(piv["TOTAL_R"] > 0, "OK", "NEG")
print(piv.round(2).to_string())
print(f"Años positivos: {(piv['TOTAL_R']>0).sum()}/{len(piv)}")
