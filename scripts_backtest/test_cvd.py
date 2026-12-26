import glob, os
from datetime import time
import numpy as np
import pandas as pd

BASE = os.path.expanduser("~/proyectos")

def load_sym(sym):
    files = sorted(glob.glob(os.path.join(BASE, f"{sym}_*_5m.csv")))
    df5 = pd.concat([pd.read_csv(f, index_col="Timestamp") for f in files]).sort_index()
    df5 = df5[~df5.index.duplicated(keep="first")]
    df5.index = pd.to_datetime(df5.index, utc=True).tz_convert("America/New_York")

    vcol = "Volume" if "Volume" in df5.columns else ("TickVolume" if "TickVolume" in df5.columns else None)
    vol = df5[vcol].fillna(0.0).to_numpy(dtype=float) if vcol else np.ones(len(df5))
    tp = (df5["High"] + df5["Low"] + df5["Close"]) / 3.0
    day_g = df5.index.date
    df5["VWAP"] = (tp * pd.Series(vol, index=df5.index)).groupby(day_g).cumsum() / pd.Series(np.where(vol > 0, vol, 1.0), index=df5.index).groupby(day_g).cumsum()

    sign5 = np.where(df5["Close"] > df5["Open"], 1.0, np.where(df5["Close"] < df5["Open"], -1.0, 0.0))
    df5["DELTA5"] = sign5 * vol

    d15 = df5.resample("15min").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last",
        "Spread": "mean", "VWAP": "last", "DELTA5": "sum"
    }).dropna()
    d1h = df5.resample("1h").agg({"Close": "last"}).dropna()

    d15["CVD"] = d15["DELTA5"].groupby(d15.index.date).cumsum()
    d15["CVD_SLOPE"] = d15["CVD"] - d15["CVD"].shift(3)

    pc = d15["Close"].shift(1)
    tr = pd.concat([d15["High"] - d15["Low"], (d15["High"] - pc).abs(), (d15["Low"] - pc).abs()], axis=1).max(axis=1)
    d15["ATR"] = tr.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    d15["E20"] = d15["Close"].ewm(span=20, adjust=False).mean()
    d15["E50"] = d15["Close"].ewm(span=50, adjust=False).mean()
    d15["H200"] = d1h["Close"].ewm(span=200, adjust=False).mean().shift(1).reindex(d15.index, method="ffill")
    return d15.dropna()

def run_atr_cvd(df, mode, min_sl, max_sl, rr=2.5, spm=1.0):
    o, h, l, c = df["Open"].to_numpy(), df["High"].to_numpy(), df["Low"].to_numpy(), df["Close"].to_numpy()
    vw, atr, e20, e50, h200 = df["VWAP"].to_numpy(), df["ATR"].to_numpy(), df["E20"].to_numpy(), df["E50"].to_numpy(), df["H200"].to_numpy()
    cvd, slope = df["CVD"].to_numpy(), df["CVD_SLOPE"].to_numpy()
    spr, times, days = df["Spread"].to_numpy() * spm, df.index.time, df.index.date

    tr, in_t, day, dt, dl = [], False, None, 0, 0
    dr = ep = sl = tp = dist = 0.0
    for i in range(3, len(df)):
        if days[i] != day: day, dt, dl = days[i], 0, 0
        if in_t:
            r = (-1.0 if l[i] <= sl else ((tp - ep) / dist if h[i] >= tp else None)) if dr == 1 else (-1.0 if h[i] >= sl else ((ep - tp) / dist if l[i] <= tp else None))
            if r is not None:
                if r < 0: dl += 1
                tr.append(r); in_t = False
            continue
        if not (time(8, 0) <= times[i] <= time(12, 30)) or dt >= 2 or dl >= 1 or (h[i] - l[i]) < atr[i] * 1.2:
            continue
        sp = spr[i]
        ok_b = (cvd[i] > 0) if mode == "CVD_DIR" else ((slope[i] > 0) if mode == "CVD_SLOPE" else True)
        ok_s = (cvd[i] < 0) if mode == "CVD_DIR" else ((slope[i] < 0) if mode == "CVD_SLOPE" else True)
        if c[i] > h200[i] and e20[i] > e50[i] and c[i] > vw[i] and c[i] > o[i] and ok_b:
            e, s = c[i] + sp, l[i] - sp; d = e - s
            if min_sl <= d <= max_sl and sp <= d * 0.20:
                dr, ep, dist, sl, tp, in_t, dt = 1, e, d, s, e + d * rr, True, dt + 1
        elif c[i] < h200[i] and e20[i] < e50[i] and c[i] < vw[i] and c[i] < o[i] and ok_s:
            e, s = c[i], h[i] + sp; d = s - e
            if min_sl <= d <= max_sl and sp <= d * 0.20:
                dr, ep, dist, sl, tp, in_t, dt = -1, e, d, s, e - d * rr, True, dt + 1
    return np.array(tr)

def show(lbl, arr):
    if len(arr) == 0: print(f"{lbl:<22} | Sin trades"); return
    gp, gl = arr[arr > 0].sum(), abs(arr[arr < 0].sum())
    pf = gp / gl if gl > 0 else 0.0
    print(f"{lbl:<22} | N={len(arr):4d} | WR={(arr>0).mean()*100:4.1f}% | Exp={arr.mean():+.3f}R | PF={pf:.2f} | Sum={arr.sum():+6.1f}R")

for sym, msl, xsl in [("XAUUSD", 3.0, 25.0), ("USTEC", 15.0, 150.0)]:
    df = load_sym(sym)
    print(f"\n=== {sym} (Raw 1.0x | NY 08:00-12:30) ===")
    for mode in ["BASE", "CVD_DIR", "CVD_SLOPE"]:
        show(mode, run_atr_cvd(df, mode, msl, xsl, 2.5, 1.0))
