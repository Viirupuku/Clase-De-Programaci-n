import glob, os
from datetime import time
import numpy as np
import pandas as pd

BASE_DIR = os.path.expanduser("~/proyectos")
INIT = 10000.0  # $100 USD = 10,000 USC

def load_ustec():
    files = sorted(glob.glob(os.path.join(BASE_DIR, "USTEC_*_5m.csv")))
    df5 = pd.concat([pd.read_csv(f, index_col="Timestamp") for f in files]).sort_index()
    df5 = df5[~df5.index.duplicated(keep="first")]
    df5.index = pd.to_datetime(df5.index, utc=True).tz_convert("America/New_York")
    d15 = df5.resample("15min").agg({"Open":"first","High":"max","Low":"min","Close":"last","Spread":"mean"}).dropna()
    d1h = df5.resample("1h").agg({"Open":"first","High":"max","Low":"min","Close":"last"}).dropna()

    # ATR 15m y EMA 20/50 15m
    pc = d15["Close"].shift(1)
    tr = pd.concat([d15["High"]-d15["Low"], (d15["High"]-pc).abs(), (d15["Low"]-pc).abs()], axis=1).max(axis=1)
    d15["ATR"] = tr.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    d15["E20"] = d15["Close"].ewm(span=20, adjust=False).mean()
    d15["E50"] = d15["Close"].ewm(span=50, adjust=False).mean()

    # EMA 200 1H (cerrada, sin look-ahead)
    d15["H200"] = d1h["Close"].ewm(span=200, adjust=False).mean().shift(1).reindex(d15.index, method="ffill")

    # Estado FVG 1H vigente (cerrado)
    h1, l1, c1 = d1h["High"].to_numpy(), d1h["Low"].to_numpy(), d1h["Close"].to_numpy()
    f1h = np.zeros(len(d1h), dtype=np.int8)
    bl = bh = sl = sh = np.nan; ba = sa = 999
    for i in range(2, len(d1h)):
        ba += 1; sa += 1
        if not np.isnan(bl) and (c1[i] < bl or ba > 24): bl = bh = np.nan
        if not np.isnan(sh) and (c1[i] > sh or sa > 24): sl = sh = np.nan
        if l1[i] > h1[i-2]: bl, bh, ba = h1[i-2], l1[i], 0
        elif h1[i] < l1[i-2]: sl, sh, sa = h1[i], l1[i-2], 0
        hb, hs = not np.isnan(bl), not np.isnan(sl)
        f1h[i] = (1 if ba < sa else -1) if (hb and hs) else (1 if hb else (-1 if hs else 0))
    d15["FVG1H"] = pd.Series(f1h, index=d1h.index).shift(1).reindex(d15.index, method="ffill").fillna(0).astype(np.int8)
    return d15.dropna()

def run_fvg_ema(df, rr=2.5, spm=1.8):
    o, h, l, c = df["Open"].to_numpy(), df["High"].to_numpy(), df["Low"].to_numpy(), df["Close"].to_numpy()
    spr, f1h, h200 = df["Spread"].to_numpy()*spm, df["FVG1H"].to_numpy(), df["H200"].to_numpy()
    times, days = df.index.time, df.index.date
    trades, in_t, day, dt, dl = [], False, None, 0, 0
    dr = ep = sl = tp = dist = 0.0
    bl = bh = szl = szh = np.nan; ba = sa = 999
    for i in range(3, len(df)):
        if days[i] != day: day, dt, dl = days[i], 0, 0
        ba += 1; sa += 1
        if in_t:
            r = (-1.0 if l[i]<=sl else ((tp-ep)/dist if h[i]>=tp else None)) if dr==1 else (-1.0 if h[i]>=sl else ((ep-tp)/dist if l[i]<=tp else None))
            if r is not None:
                if r < 0: dl += 1
                trades.append(r); in_t = False
            continue
        if l[i-1] > h[i-3] and (l[i-1]-h[i-3]) >= 2.0: bl, bh, ba = h[i-3], l[i-1], 0
        if h[i-1] < l[i-3] and (l[i-3]-h[i-1]) >= 2.0: szl, szh, sa = h[i-1], l[i-3], 0
        if not np.isnan(bl) and (c[i-1] < bl or ba > 16): bl = bh = np.nan
        if not np.isnan(szh) and (c[i-1] > szh or sa > 16): szl = szh = np.nan
        if not (time(8,0) <= times[i] <= time(12,30)) or dt >= 2 or dl >= 1: continue
        sp = spr[i]
        if f1h[i]==1 and c[i]>h200[i] and not np.isnan(bl) and l[i]<=bh and c[i]>bl and c[i]>o[i]:
            e, s = c[i]+sp, min(bl,l[i])-sp; d = e-s
            if 15.0 <= d <= 150.0 and sp <= d*0.20:
                dr, ep, dist, sl, tp, in_t, dt = 1, e, d, s, e+d*rr, True, dt+1; bl = bh = np.nan
        elif f1h[i]==-1 and c[i]<h200[i] and not np.isnan(szh) and h[i]>=szl and c[i]<szh and c[i]<o[i]:
            e, s = c[i], max(szh,h[i])+sp; d = s-e
            if 15.0 <= d <= 150.0 and sp <= d*0.20:
                dr, ep, dist, sl, tp, in_t, dt = -1, e, d, s, e-d*rr, True, dt+1; szl = szh = np.nan
    return np.array(trades)

def run_15m_atr(df, rr=2.5, spm=1.8):
    o, h, l, c = df["Open"].to_numpy(), df["High"].to_numpy(), df["Low"].to_numpy(), df["Close"].to_numpy()
    atr, e20, e50, h200 = df["ATR"].to_numpy(), df["E20"].to_numpy(), df["E50"].to_numpy(), df["H200"].to_numpy()
    spr, times, days = df["Spread"].to_numpy()*spm, df.index.time, df.index.date
    trades, in_t, day, dt, dl = [], False, None, 0, 0
    dr = ep = sl = tp = dist = 0.0
    for i in range(2, len(df)):
        if days[i] != day: day, dt, dl = days[i], 0, 0
        if in_t:
            r = (-1.0 if l[i]<=sl else ((tp-ep)/dist if h[i]>=tp else None)) if dr==1 else (-1.0 if h[i]>=sl else ((ep-tp)/dist if l[i]<=tp else None))
            if r is not None:
                if r < 0: dl += 1
                trades.append(r); in_t = False
            continue
        if not (time(8,0) <= times[i] <= time(12,30)) or dt >= 2 or dl >= 1: continue
        if (h[i]-l[i]) < atr[i]*1.2: continue
        sp = spr[i]
        if c[i]>h200[i] and e20[i]>e50[i] and c[i]>o[i]:
            e, s = c[i]+sp, l[i]-sp; d = e-s
            if 15.0 <= d <= 180.0 and sp <= d*0.20:
                dr, ep, dist, sl, tp, in_t, dt = 1, e, d, s, e+d*rr, True, dt+1
        elif c[i]<h200[i] and e20[i]<e50[i] and c[i]<o[i]:
            e, s = c[i], h[i]+sp; d = s-e
            if 15.0 <= d <= 180.0 and sp <= d*0.20:
                dr, ep, dist, sl, tp, in_t, dt = -1, e, d, s, e-d*rr, True, dt+1
    return np.array(trades)

def show(lbl, arr, rk=0.005):
    if len(arr)==0: print(f"{lbl:<24} | Sin trades"); return
    gp, gl = arr[arr>0].sum(), abs(arr[arr<0].sum())
    pf = gp/gl if gl>0 else 0.0
    bal = peak = INIT; mdd = 0.0
    for r in arr:
        bal += bal*rk*r
        peak = max(peak, bal); mdd = max(mdd, (peak-bal)/peak*100)
    print(f"{lbl:<24} | N={len(arr):4d} ({len(arr)/84:4.1f}/m) | WR={(arr>0).mean()*100:4.1f}% | Exp={arr.mean():+.3f}R | PF={pf:.2f} | Sum={arr.sum():+6.1f}R | Fin=${bal/100:6.2f} (DD {mdd:4.1f}%)")

df = load_ustec()
for lbl, spm in [("Base 1.0x", 1.0), ("Cent 1.8x", 1.8)]:
    print(f"\n=== USTEC NY (08:00-12:30) | Riesgo 0.5% ($100) | {lbl} ===")
    for rr in [2.0, 2.5, 3.0]:
        show(f"FVG 1H+15m+H200 RR {rr:.1f}", run_fvg_ema(df, rr, spm))
    show("15m NY ATR 1.2 RR 2.5", run_15m_atr(df, 2.5, spm))
