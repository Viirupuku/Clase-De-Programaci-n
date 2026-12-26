import glob
import os
from datetime import time
import numpy as np
import pandas as pd

BASE_DIR = os.path.expanduser("~/proyectos")
INITIAL_USC = 10000.0  # $100 USD = 10,000 USC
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


def get_trades(sym, df, max_sp, min_sl, max_sl, sp_mult=1.0):
    opn = df["Open"].to_numpy()
    hig = df["High"].to_numpy()
    low = df["Low"].to_numpy()
    cls = df["Close"].to_numpy()
    spr = df["Spread"].to_numpy() * sp_mult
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
                # En Standard Cent no hay comisión fija por lote; el costo va en el spread
                trades.append((idx[i], idx[i].year, sym, r_mult))
                in_t = False
            continue

        if not (time(8, 0) <= times[i] <= time(13, 0)):
            continue
        if dt >= 2 or dl >= 1:
            continue
        sp = spr[i]
        if sp > max_sp * sp_mult or bar_rng[i] < atr[i] * ATR_M:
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


def sim_compound(tdf, rk_xau, rk_us30):
    bal = INITIAL_USC
    peak = bal
    max_dd_pct = 0.0
    max_dd_usc = 0.0
    min_bal = bal
    yr_start = bal
    cur_yr = None
    yr_res = {}

    for row in tdf.itertuples(index=False):
        if cur_yr is None:
            cur_yr = row.year
        elif row.year != cur_yr:
            yr_res[cur_yr] = (bal - yr_start) / 100.0
            cur_yr = row.year
            yr_start = bal

        rk = rk_xau if row.sym == "XAUUSD" else rk_us30
        pnl = bal * rk * row.r_net
        bal += pnl
        if bal < min_bal:
            min_bal = bal
        if bal > peak:
            peak = bal
        dd_pct = (peak - bal) / peak * 100.0
        dd_usc = peak - bal
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct
        if dd_usc > max_dd_usc:
            max_dd_usc = dd_usc

    if cur_yr is not None:
        yr_res[cur_yr] = (bal - yr_start) / 100.0

    return bal / 100.0, min_bal / 100.0, max_dd_pct, max_dd_usc / 100.0, yr_res


print("Cargando US30 y XAUUSD en 15m...")
d_u = load_15m("US30")
d_x = load_15m("XAUUSD")

profiles = [
    ("0.50% / 0.25%", 0.0050, 0.0025),
    ("1.00% / 0.50%", 0.0100, 0.0050),
    ("2.50% / 1.25%", 0.0250, 0.0125),
]

for sp_label, sp_m in [("Spread Base CSV (1.0x)", 1.0), ("Spread Cent Est. (1.8x)", 1.8)]:
    t_u = get_trades("US30", d_u, 5.0, 80.0, 300.0, sp_m)
    t_x = get_trades("XAUUSD", d_x, 0.40, 5.0, 25.0, sp_m)
    tdf = pd.concat([t_u, t_x]).sort_values("ts").reset_index(drop=True)

    print("\n" + "=" * 68)
    print(f"CUENTA $100 USD (10,000 USC) | {sp_label} | N={len(tdf)}")
    print("=" * 68)
    print(f"{'Riesgo (XAU/US30)':<18} | {'Final($)':>9} | {'Ret(%)':>8} | {'Min($)':>7} | {'MaxDD%':>7} | {'MaxDD($)':>8}")
    print("-" * 68)

    yr_table = None
    for name, rx, ru in profiles:
        fin, mn, mdd_p, mdd_u, yrs = sim_compound(tdf, rx, ru)
        ret = (fin - 100.0)
        print(f"{name:<18} | ${fin:>8.2f} | {ret:>+7.1f}% | ${mn:>6.2f} | {mdd_p:>6.2f}% | ${mdd_u:>7.2f}")
        if name == "1.00% / 0.50%":
            yr_table = yrs

    print("Desglose anual (1.00% / 0.50%, USD): " + " | ".join([f"{y}: ${v:+.2f}" for y, v in yr_table.items()]))
