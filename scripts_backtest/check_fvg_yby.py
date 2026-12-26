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
    d15 = df5.resample("15min").agg({"Open":"first","High":"max","Low":"min","Close":"last","Spread":"mean"}).dropna()
    d1h = df5.resample("1h").agg({"Open":"first","High":"max","Low":"min","Close":"last"}).dropna()
    d15["H200"] = d1h["Close"].ewm(span=200, adjust=False).mean().shift(1).reindex(d15.index, method="ffill")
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

def run(df, min_gap, min_sl, max_sl, rr=3.0, spm=1.8):
    o, h, l, c = df["Open"].to_numpy(), df["High"].to_numpy(), df["Low"].to_numpy(), df["Close"].to_numpy()
    spr, f1h, h200 = df["Spread"].to_numpy()*spm, df["FVG1H"].to_numpy(), df["H200"].to_numpy()
    times, days, yrs = df.index.time, df.index.date, df.index.year
    tr, in_t, day, dt, dl = [], False, None, 0, 0
    dr = ep = sl = tp = dist = 0.0
    bl = bh = szl = szh = np.nan; ba = sa = 999
    for i in range(3, len(df)):
        if days[i] != day: day, dt, dl = days[i], 0, 0
        ba += 1; sa += 1
        if in_t:
            r = (-1.0 if l[i]<=sl else ((tp-ep)/dist if h[i]>=tp else None)) if dr==1 else (-1.0 if h[i]>=sl else ((ep-tp)/dist if l[i]<=tp else None))
            if r is not None:
                if r < 0: dl += 1
                tr.append((yrs[i], r)); in_t = False
            continue
        if l[i-1] > h[i-3] and (l[i-1]-h[i-3]) >= min_gap: bl, bh, ba = h[i-3], l[i-1], 0
        if h[i-1] < l[i-3] and (l[i-3]-h[i-1]) >= min_gap: szl, szh, sa = h[i-1], l[i-3], 0
        if not np.isnan(bl) and (c[i-1] < bl or ba > 16): bl = bh = np.nan
        if not np.isnan(szh) and (c[i-1] > szh or sa > 16): szl = szh = np.nan
        if not (time(8,0) <= times[i] <= time(12,30)) or dt >= 2 or dl >= 1: continue
        sp = spr[i]
        if f1h[i]==1 and c[i]>h200[i] and not np.isnan(bl) and l[i]<=bh and c[i]>bl and c[i]>o[i]:
            e, s = c[i]+sp, min(bl,l[i])-sp; d = e-s
            if min_sl <= d <= max_sl and sp <= d*0.20:
                dr, ep, dist, sl, tp, in_t, dt = 1, e, d, s, e+d*rr, True, dt+1; bl = bh = np.nan
        elif f1h[i]==-1 and c[i]<h200[i] and not np.isnan(szh) and h[i]>=szl and c[i]<szh and c[i]<o[i]:
            e, s = c[i], max(szh,h[i])+sp; d = s-e
            if min_sl <= d <= max_sl and sp <= d*0.20:
                dr, ep, dist, sl, tp, in_t, dt = -1, e, d, s, e-d*rr, True, dt+1; szl = szh = np.nan
    return pd.DataFrame(tr, columns=["yr", "r"])

def stats(lbl, d):
    if d.empty: print(f"{lbl:<14} | Sin trades"); return
    gp, gl = d.loc[d["r"]>0,"r"].sum(), abs(d.loc[d["r"]<0,"r"].sum())
    pf = gp/gl if gl>0 else 0.0
    print(f"{lbl:<14} | N={len(d):3d} | WR={(d['r']>0).mean()*100:4.1f}% | PF={pf:.2f} | Sum={d['r'].sum():+6.1f}R")

du = load_sym("USTEC")
for name, spm in [("Base 1.0x", 1.0), ("Cent 1.8x", 1.8)]:
    print(f"\n=== USTEC FVG 1H+15m+H200 RR 3.0 | {name} ===")
    tdf = run(du, 2.0, 15.0, 150.0, 3.0, spm)
    for y, g in tdf.groupby("yr"): stats(str(y), g)
    stats("TOTAL", tdf)

print("\n=== GENERALIZACION (Cent 1.8x | RR 3.0) ===")
for sym, mg, msl, xsl in [("US30", 5.0, 40.0, 300.0), ("XAUUSD", 0.3, 3.0, 25.0)]:
    tdf = run(load_sym(sym), mg, msl, xsl, 3.0, 1.8)
    stats(sym, tdf)
