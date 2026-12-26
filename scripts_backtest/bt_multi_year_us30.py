import glob
import os
from datetime import time
import numpy as np
import pandas as pd

BASE_DIR = os.path.expanduser("~/proyectos")
INITIAL_USD = 25000.0
RISK_PCT = 0.005          # 0.5% ($125)
COMM_PER_LOT_RT = 7.0     # $3.50 x 2 (Raw Spread)
MAX_SPREAD_NY = 4.0
MAX_TRADES_PER_DAY = 3
MAX_LOSSES_PER_DAY = 2

CONFIGS = [
    ("SinBE | RR 2.5 | MinSL 75 (10:00-13:00)", None, 2.5, 75.0, time(10, 0), time(13, 0)),
    ("+1.0R | RR 2.5 | MinSL 55 (10:00-13:00)", 1.0,  2.5, 55.0, time(10, 0), time(13, 0)),
    ("+1.0R | RR 3.0 | MinSL 75 (10:00-13:00)", 1.0,  3.0, 75.0, time(10, 0), time(13, 0)),
]

files = sorted(glob.glob(os.path.join(BASE_DIR, "US30_*_5m.csv")))
if not files:
    raise FileNotFoundError("No hay archivos US30_*_5m.csv en ~/proyectos")

print("Cargando velas 5m:", [os.path.basename(f) for f in files])
dfs = [pd.read_csv(f, index_col="Timestamp", parse_dates=True) for f in files]
df = pd.concat(dfs).sort_index()
df = df[~df.index.duplicated(keep="first")]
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


def run_config(label, be_r, rr, min_sl, ws, we):
    bal = peak = INITIAL_USD
    mdd = 0.0
    trades = []
    in_t = be = False
    dr = entry = sl = tp = dist = lot = active_sp = cur_day = None
    dt = dl = 0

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
    years = df.index.year

    for i in range(5, len(df)):
        if days[i] != cur_day:
            cur_day, dt, dl = days[i], 0, 0

        if in_t:
            ep = None
            res = None
            if dr == "L":
                if be_r is not None and not be and hig[i] >= entry + dist * be_r:
                    sl, be = entry + active_sp, True
                if low[i] <= sl:
                    ep, res = sl, ("BE" if be else "L")
                elif hig[i] >= tp:
                    ep, res = tp, "W"
                if ep is not None:
                    gross = (ep - entry) * lot
            else:
                if be_r is not None and not be and low[i] <= entry - dist * be_r:
                    sl, be = entry - active_sp, True
                if hig[i] >= sl:
                    ep, res = sl, ("BE" if be else "L")
                elif low[i] <= tp:
                    ep, res = tp, "W"
                if ep is not None:
                    gross = (entry - ep) * lot

            if ep is not None:
                comm = lot * COMM_PER_LOT_RT
                net = gross - comm
                bal += net
                peak = max(peak, bal)
                mdd = max(mdd, (peak - bal) / peak * 100.0)
                if res == "L":
                    dl += 1
                trades.append((years[i], res, net, comm))
                in_t = be = False
            continue

        t = times[i]
        if not (ws <= t <= we):
            continue
        if dt >= MAX_TRADES_PER_DAY or dl >= MAX_LOSSES_PER_DAY or bal <= 1000.0:
            continue
        sp = spr[i]
        if sp > MAX_SPREAD_NY:
            continue

        r_low = low[i - 3:i]
        r_high = hig[i - 3:i]
        r_cls = cls[i - 3:i]
        r_e20 = e20[i - 3:i]
        r_e50 = e50[i - 3:i]
        r_rsi = rsi[i - 3:i]

        up = (
            cls[i] > h200[i] and cls[i] > e200[i] and e20[i] > e50[i]
            and e20[i] > e20[i - 1] and np.any(r_low <= r_e20)
            and np.all(r_cls >= r_e50) and r_rsi.min() > 45
            and cls[i] > opn[i] and cls[i] > e20[i]
        )
        dn = (
            cls[i] < h200[i] and cls[i] < e200[i] and e20[i] < e50[i]
            and e20[i] < e20[i - 1] and np.any(r_high >= r_e20)
            and np.all(r_cls <= r_e50) and r_rsi.max() < 55
            and cls[i] < opn[i] and cls[i] < e20[i]
        )

        if up:
            d_sl = cls[i] - (r_low.min() - sp)
            if d_sl >= min_sl:
                lot = round((bal * RISK_PCT) / d_sl, 2)
                dr, entry, dist, active_sp = "L", cls[i] + sp, d_sl, sp
                sl, tp, in_t, dt = entry - d_sl, entry + d_sl * rr, True, dt + 1
        elif dn:
            d_sl = (r_high.max() + sp) - cls[i]
            if d_sl >= min_sl:
                lot = round((bal * RISK_PCT) / d_sl, 2)
                dr, entry, dist, active_sp = "S", cls[i], d_sl, sp
                sl, tp, in_t, dt = entry + d_sl, entry - d_sl * rr, True, dt + 1

    tdf = pd.DataFrame(trades, columns=["year", "r", "net", "comm"])
    gp = tdf.loc[tdf["net"] > 0, "net"].sum()
    gl = abs(tdf.loc[tdf["net"] < 0, "net"].sum())
    pf = gp / gl if gl > 0 else 0.0

    print("\n" + "=" * 60)
    print(f"{label}")
    print("=" * 60)
    print(f"Total: ${INITIAL_USD:,.2f} -> ${bal:,.2f} ({bal - INITIAL_USD:+,.2f})")
    print(f"Trades: {len(tdf)} | PF: {pf:.2f} | Max DD: {mdd:.2f}% | Comm: ${tdf['comm'].sum():,.2f}")
    rows = []
    for y, g in tdf.groupby("year"):
        gp_y = g.loc[g["net"] > 0, "net"].sum()
        gl_y = abs(g.loc[g["net"] < 0, "net"].sum())
        pf_y = gp_y / gl_y if gl_y > 0 else 0.0
        rows.append({
            "Año": y,
            "N": len(g),
            "W/BE/L": f"{(g['r']=='W').sum()}/{(g['r']=='BE').sum()}/{(g['r']=='L').sum()}",
            "PF": round(pf_y, 2),
            "Neto$": round(g["net"].sum(), 2),
        })
    print(pd.DataFrame(rows).to_string(index=False))


for cfg in CONFIGS:
    run_config(*cfg)
