import glob
import os
from datetime import time
import numpy as np
import pandas as pd

BASE_DIR = os.path.expanduser("~/proyectos")
INITIAL_USD = 25000.0
RISK_PCT = 0.005          # 0.5% ($125)
COMM_PER_LOT_RT = 7.0     # $3.50 x 2 (Raw Spread)
MAX_SPREAD = 5.0
MAX_TRADES_PER_DAY = 2
MAX_LOSSES_PER_DAY = 2

files = sorted(glob.glob(os.path.join(BASE_DIR, "US30_*_5m.csv")))
if not files:
    raise FileNotFoundError("No hay archivos US30_*_5m.csv en ~/proyectos")

print("Cargando archivos 5m:", [os.path.basename(f) for f in files])
df5 = pd.concat([pd.read_csv(f, index_col="Timestamp", parse_dates=True) for f in files]).sort_index()
df5 = df5[~df5.index.duplicated(keep="first")]
df5.index = pd.to_datetime(df5.index, utc=True).tz_convert("America/New_York")


def build_tf(src, rule, htf_rule):
    agg = src.resample(rule).agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Spread": "mean",
    }).dropna()

    agg["EMA20"] = agg["Close"].ewm(span=20, adjust=False).mean()
    agg["EMA50"] = agg["Close"].ewm(span=50, adjust=False).mean()
    agg["EMA200"] = agg["Close"].ewm(span=200, adjust=False).mean()

    d = agg["Close"].diff()
    ag = d.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    al = (-d.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    agg["RSI14"] = 100 - (100 / (1 + ag / al.replace(0, np.nan)))

    htf = src["Close"].resample(htf_rule).last().dropna()
    agg["HTF_EMA200"] = (
        htf.ewm(span=200, adjust=False).mean().shift(1).reindex(agg.index, method="ffill")
    )
    return agg.dropna()


def run_bt(df, be_r, rr, min_sl, ws, we):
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
                bal += net
                peak = max(peak, bal)
                mdd = max(mdd, (peak - bal) / peak * 100.0)
                if res == "L":
                    dl += 1
                trades.append((years[i], res, net, comm))
                in_t = be = False
            continue

        t = times[i]
        if ws is not None and not (ws <= t <= we):
            continue
        if dt >= MAX_TRADES_PER_DAY or dl >= MAX_LOSSES_PER_DAY or bal <= 1000.0:
            continue
        sp = spr[i]
        if sp > MAX_SPREAD:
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
    if len(tdf) == 0:
        return None
    gp = tdf.loc[tdf["net"] > 0, "net"].sum()
    gl = abs(tdf.loc[tdf["net"] < 0, "net"].sum())
    pf = gp / gl if gl > 0 else 0.0
    yrs_pos = (tdf.groupby("year")["net"].sum() > 0).sum()
    yrs_tot = tdf["year"].nunique()
    return {
        "N": len(tdf),
        "PF": round(pf, 2),
        "DD%": round(mdd, 1),
        "Neto$": round(bal - INITIAL_USD, 0),
        "Comm$": round(tdf["comm"].sum(), 0),
        "Años+": f"{yrs_pos}/{yrs_tot}",
        "tdf": tdf,
    }


def eval_group(title, df, configs):
    print("\n" + "=" * 66)
    print(title)
    print("=" * 66)
    summary = []
    best = None
    for name, be_r, rr, min_sl, ws, we in configs:
        out = run_bt(df, be_r, rr, min_sl, ws, we)
        if not out:
            continue
        row = {
            "Config": name,
            "N": out["N"],
            "PF": out["PF"],
            "DD%": out["DD%"],
            "Neto$": out["Neto$"],
            "Comm$": out["Comm$"],
            "Años+": out["Años+"],
        }
        summary.append(row)
        if best is None or out["PF"] > best[1]["PF"]:
            best = (name, out)

    res_df = pd.DataFrame(summary).sort_values(["PF", "Neto$"], ascending=False)
    print(res_df.to_string(index=False))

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
                "W/BE/L": f"{(g['r']=='W').sum()}/{(g['r']=='BE').sum()}/{(g['r']=='L').sum()}",
                "PF": round(pf_y, 2),
                "Neto$": round(g["net"].sum(), 2),
            })
        print(pd.DataFrame(rows).to_string(index=False))


print("Construyendo velas 15m y 1H...")
df15 = build_tf(df5, "15min", "1h")
df1h = build_tf(df5, "1h", "4h")

cfg_15m = [
    ("15m NY 09:30-15:00 | SinBE | RR 2.0 | SL>=90",  None, 2.0, 90.0,  time(9, 30), time(15, 0)),
    ("15m NY 09:30-15:00 | SinBE | RR 2.5 | SL>=90",  None, 2.5, 90.0,  time(9, 30), time(15, 0)),
    ("15m NY 09:30-15:00 | +1.0R | RR 2.5 | SL>=90",  1.0,  2.5, 90.0,  time(9, 30), time(15, 0)),
    ("15m NY 10:00-15:00 | SinBE | RR 2.0 | SL>=90",  None, 2.0, 90.0,  time(10, 0), time(15, 0)),
    ("15m NY 10:00-15:00 | SinBE | RR 2.5 | SL>=100", None, 2.5, 100.0, time(10, 0), time(15, 0)),
    ("15m NY 10:00-15:00 | SinBE | RR 3.0 | SL>=100", None, 3.0, 100.0, time(10, 0), time(15, 0)),
]

cfg_1h = [
    ("1H NY 09:00-16:00 | SinBE | RR 2.0 | SL>=120", None, 2.0, 120.0, time(9, 0), time(16, 0)),
    ("1H NY 09:00-16:00 | SinBE | RR 2.5 | SL>=120", None, 2.5, 120.0, time(9, 0), time(16, 0)),
    ("1H NY 09:00-16:00 | +1.0R | RR 2.5 | SL>=120", 1.0,  2.5, 120.0, time(9, 0), time(16, 0)),
    ("1H 24h | SinBE | RR 2.0 | SL>=120",            None, 2.0, 120.0, None,       None),
    ("1H 24h | SinBE | RR 2.5 | SL>=150",            None, 2.5, 150.0, None,       None),
    ("1H 24h | +1.0R | RR 2.5 | SL>=150",            1.0,  2.5, 150.0, None,       None),
]

eval_group("PULLBACK 15m (filtro 1H EMA200) | 2020-2026", df15, cfg_15m)
eval_group("PULLBACK 1H (filtro 4H EMA200) | 2020-2026", df1h, cfg_1h)
