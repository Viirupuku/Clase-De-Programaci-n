import glob
import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.expanduser("~/proyectos")
INITIAL_USD = 25000.0
RISK_PCT = 0.005
COMM_PER_LOT_RT = 7.0
MAX_SPREAD = 5.0
MAX_TRADES_PER_DAY = 2
MAX_LOSSES_PER_DAY = 2

files = sorted(glob.glob(os.path.join(BASE_DIR, "US30_*_5m.csv")))
print("Cargando velas 5m:", [os.path.basename(f) for f in files])
df5 = pd.concat([pd.read_csv(f, index_col="Timestamp", parse_dates=True) for f in files]).sort_index()
df5 = df5[~df5.index.duplicated(keep="first")]
df5.index = pd.to_datetime(df5.index, utc=True).tz_convert("America/New_York")

# TWAP diario (proxy de VWAP sin volumen) calculado en 5m
tp5 = (df5["High"] + df5["Low"] + df5["Close"]) / 3.0
df5["TWAP_D"] = tp5.groupby(df5.index.date).expanding().mean().reset_index(level=0, drop=True)

df = df5.resample("1h").agg({
    "Open": "first",
    "High": "max",
    "Low": "min",
    "Close": "last",
    "Spread": "mean",
    "TWAP_D": "last",
}).dropna()

df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()
df["EMA200"] = df["Close"].ewm(span=200, adjust=False).mean()

d = df["Close"].diff()
ag = d.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
al = (-d.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
df["RSI14"] = 100 - (100 / (1 + ag / al.replace(0, np.nan)))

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


def run_bt(be_r, rr, min_sl, vwap_mode):
    bal = peak = INITIAL_USD
    mdd = 0.0
    gp = gl = comm_tot = 0.0
    trades = 0
    yr_pnl = {}
    in_t = be = False
    dr = entry = sl = tp = dist = lot = active_sp = cur_day = None
    dt = dl = 0

    opn = df["Open"].to_numpy()
    hig = df["High"].to_numpy()
    low = df["Low"].to_numpy()
    cls = df["Close"].to_numpy()
    spr = df["Spread"].to_numpy()
    twap = df["TWAP_D"].to_numpy()
    e20 = df["EMA20"].to_numpy()
    e50 = df["EMA50"].to_numpy()
    e200 = df["EMA200"].to_numpy()
    h200 = df["HTF_EMA200"].to_numpy()
    rsi = df["RSI14"].to_numpy()
    atr = df["ATR14"].to_numpy()
    bar_rng = hig - low
    days = df.index.date
    years = df.index.year

    for i in range(5, len(df)):
        if days[i] != cur_day:
            cur_day, dt, dl = days[i], 0, 0

        if in_t:
            ep = res = None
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
                comm_tot += comm
                bal += net
                peak = max(peak, bal)
                mdd = max(mdd, (peak - bal) / peak * 100.0)
                if net > 0:
                    gp += net
                elif net < 0:
                    gl += -net
                if res == "L":
                    dl += 1
                yr_pnl[years[i]] = yr_pnl.get(years[i], 0.0) + net
                trades += 1
                in_t = be = False
            continue

        if dt >= MAX_TRADES_PER_DAY or dl >= MAX_LOSSES_PER_DAY or bal <= 1000.0:
            continue
        sp = spr[i]
        if sp > MAX_SPREAD or bar_rng[i] < atr[i] * 0.8:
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
            and np.all(r_cls >= r_e50) and r_rsi.min() > 45.0
            and cls[i] > opn[i] and cls[i] > e20[i]
        )
        dn = (
            cls[i] < h200[i] and cls[i] < e200[i] and e20[i] < e50[i]
            and e20[i] < e20[i - 1] and np.any(r_high >= r_e20)
            and np.all(r_cls <= r_e50) and r_rsi.max() < 55.0
            and cls[i] < opn[i] and cls[i] < e20[i]
        )

        # Filtro VWAP/TWAP
        if vwap_mode in ("dir", "dir+ext"):
            up = up and (cls[i] > twap[i])
            dn = dn and (cls[i] < twap[i])
        if vwap_mode == "dir+ext":
            not_ext = abs(cls[i] - twap[i]) <= 2.5 * atr[i]
            up = up and not_ext
            dn = dn and not_ext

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

    pf = gp / gl if gl > 0 else 0.0
    yp = sum(1 for v in yr_pnl.values() if v > 0)
    return trades, pf, mdd, bal - INITIAL_USD, comm_tot, f"{yp}/{len(yr_pnl)}"


tests = [
    ("SinBE | RR 2.0 | SL>=150 | Sin VWAP",       None, 2.0, 150.0, "none"),
    ("SinBE | RR 2.0 | SL>=150 | TWAP dir",       None, 2.0, 150.0, "dir"),
    ("SinBE | RR 2.0 | SL>=150 | TWAP dir+2.5ATR",None, 2.0, 150.0, "dir+ext"),
    ("+1.5R | RR 3.0 | SL>=180 | Sin VWAP",       1.5,  3.0, 180.0, "none"),
    ("+1.5R | RR 3.0 | SL>=180 | TWAP dir",       1.5,  3.0, 180.0, "dir"),
    ("+1.5R | RR 3.0 | SL>=180 | TWAP dir+2.5ATR",1.5,  3.0, 180.0, "dir+ext"),
]

rows = []
for name, be_r, rr, msl, vm in tests:
    n_t, pf, dd, net, comm, yrs = run_bt(be_r, rr, msl, vm)
    rows.append({
        "Config": name, "N": n_t, "PF": round(pf, 2),
        "DD%": round(dd, 1), "Neto$": round(net, 0),
        "Comm$": round(comm, 0), "Años+": yrs,
    })

print("\n=== TEST FILTRO TWAP/VWAP | US30 1H 24h (2020-2026) ===")
print(pd.DataFrame(rows).to_string(index=False))
